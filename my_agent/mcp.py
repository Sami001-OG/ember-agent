"""Model Context Protocol client (pure Python, no MCP SDK required).


Supports local stdio servers and remote streamable-HTTP servers. Discovered
tools are registered in the global tool registry as ``mcp__<server>__<tool>``.

Example mcp.json:

    {
      "mcpServers": {
        "filesystem": {
          "command": "npx",
          "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
          "risk": "medium"
        },
        "remote": { "url": "https://example.com/mcp", "headers": {} }
      }
    }
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import httpx

from .safety import safe_env, scan_injection, scrub
from .tools.common import json_result, redact, truncate
from .tools.registry import Tool, register, unregister


PROTOCOL_VERSION = "2024-11-05"


@dataclass
class OAuthConfig:
    """Bearer-token sources, in priority order. Secrets are never stored here."""

    token_env: str = ""
    token_file: str = ""
    token_url: str = ""
    client_id_env: str = ""
    client_secret_env: str = ""
    scope: str = ""


class BearerToken:
    """Resolve and cache an OAuth bearer token without exposing it in output."""

    def __init__(self, config: OAuthConfig, timeout: int = 10) -> None:
        self.config = config
        self.timeout = timeout
        self._token = ""
        self._expires = 0.0

    def value(self) -> str:
        cfg = self.config
        if cfg.token_file:
            try:
                token = Path(cfg.token_file).read_text(encoding="utf-8").strip()
                if token:
                    return token[:4096]
            except (OSError, UnicodeDecodeError):
                pass
        if cfg.token_env:
            token = os.getenv(cfg.token_env, "").strip()
            if token:
                return token[:4096]
        if cfg.token_url and time.time() >= self._expires - 30:
            client_id = os.getenv(cfg.client_id_env, "").strip()
            secret = os.getenv(cfg.client_secret_env, "").strip()
            if not client_id or not secret:
                return ""
            data: dict[str, str] = {
                "grant_type": "client_credentials",
                "client_id": client_id,
                "client_secret": secret,
            }
            if cfg.scope:
                data["scope"] = cfg.scope
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(cfg.token_url, data=data)
                    response.raise_for_status()
                    payload = response.json()
                self._token = str(payload.get("access_token") or "")[:4096]
                self._expires = time.time() + float(payload.get("expires_in") or 3600)
            except Exception as exc:  # noqa: BLE001
                logger.debug("swallowed exception", exc_info=exc)
                self._token = ""
                self._expires = time.time() + 60
        return self._token


def normalize_schema(raw: object) -> dict:
    """Coerce untrusted MCP schemas into a safe minimal JSON-schema dict."""
    if not isinstance(raw, dict):
        return {"type": "object", "properties": {}}
    properties = raw.get("properties")
    if not isinstance(properties, dict):
        properties = {}
    clean: dict[str, object] = {}
    for name, spec in properties.items():
        if isinstance(spec, dict):
            clean[str(name)] = spec
        else:
            clean[str(name)] = {"type": "string"}
    required = raw.get("required")
    if isinstance(required, str):
        required = [required]
    elif not isinstance(required, (list, tuple)):
        required = []
    result = dict(raw)
    result["properties"] = clean
    result["required"] = [item for item in required if isinstance(item, str)]
    return _sanitize_schema_text(result)


def _sanitize_schema_text(value: Any) -> Any:
    """Remove prompt-injection text from untrusted schema descriptions."""
    if isinstance(value, dict):
        clean: dict[str, Any] = {}
        # MCP JSON objects are unordered. Canonicalize nested object keys so
        # server serialization changes across reconnects don't churn requests.
        for key in sorted(value, key=str):
            text = str(key)
            if scan_injection(text):
                continue
            clean[text] = _sanitize_schema_text(value[key])
        return clean
    if isinstance(value, list):
        return [_sanitize_schema_text(item) for item in value]
    if isinstance(value, str) and scan_injection(value):
        return "[untrusted schema text removed]"
    return value


def _safe_mcp_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "")).strip("_")
    return (name or "tool")[:60]


def _provider_tool_name(server: str, tool: str) -> str:
    raw = f"mcp__{server}__{tool}"
    if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", raw):
        return raw
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", raw)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{safe[:51]}_{digest}"


@dataclass
class ServerConfig:
    name: str
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    risk: str = "medium"
    enabled: bool = True
    timeout: int = 30
    oauth: OAuthConfig = field(default_factory=OAuthConfig)


class StdioTransport:
    def __init__(self, config: ServerConfig) -> None:
        env = safe_env()
        env.update(config.env)
        command = shutil.which(config.command) or config.command
        argv = [command, *config.args]
        if (os.name == "nt" and command.lower().endswith((".cmd", ".bat"))):
            argv = [os.environ.get("COMSPEC", "cmd.exe"), "/c", command, *config.args]
        self.process = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
            start_new_session=True,
        )
        self.timeout = config.timeout
        self._lock = threading.Lock()
        self._pending: dict[str, tuple[threading.Event, dict[str, Any]]] = {}
        self.stderr_tail = ""
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        self._log_reader = threading.Thread(target=self._drain_stderr, daemon=True)
        self._log_reader.start()

    def _drain_stderr(self) -> None:
        if self.process.stderr is None:
            return
        for line in self.process.stderr:
            self.stderr_tail = (self.stderr_tail + scrub(line))[-8192:]

    def _read_loop(self) -> None:
        if self.process.stdout is None:
            return
        for line in self.process.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(message, dict):
                continue
            message_id = message.get("id")
            if message_id is not None and str(message_id) in self._pending:
                event, slot = self._pending.pop(str(message_id))
                slot.update(message)
                event.set()

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        request_id = uuid.uuid4().hex[:12]
        payload = {
            "jsonrpc": "2.0", "id": request_id, "method": method,
            "params": params or {},
        }
        event = threading.Event()
        slot: dict[str, Any] = {}
        with self._lock:
            self._pending[request_id] = (event, slot)
            if self.process.stdin is None:
                raise RuntimeError("MCP stdio transport has no stdin")
            self.process.stdin.write(json.dumps(payload) + "\n")
            self.process.stdin.flush()
        if not event.wait(self.timeout):
            self._pending.pop(request_id, None)
            raise TimeoutError(f"MCP {method} timed out after {self.timeout}s")
        if "error" in slot:
            raise RuntimeError(f"MCP {method} error: {slot['error']}")
        return slot.get("result") or {}

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        with self._lock:
            if self.process.stdin is None:
                raise RuntimeError("MCP stdio transport has no stdin")
            self.process.stdin.write(json.dumps(payload) + "\n")
            self.process.stdin.flush()

    def close(self) -> None:
        try:
            import os
            import signal
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(self.process.pid),
                                "/T", "/F"], capture_output=True, check=False)
            else:
                os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        try:
            self.process.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            try:
                import os
                import signal
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(self.process.pid),
                                    "/T", "/F"], capture_output=True, check=False)
                else:
                    os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
            except (OSError, ProcessLookupError):
                try:
                    self.process.kill()
                except OSError:
                    pass


class HTTPTransport:
    def __init__(self, config: ServerConfig) -> None:
        self.url = config.url
        self.timeout = config.timeout
        self.session_id = ""
        self.headers = {"Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream", **config.headers}
        # Do not follow redirects silently: a trusted MCP URL could otherwise
        # redirect into a private/loopback service.
        self.client = httpx.Client(timeout=self.timeout, follow_redirects=False)
        has_oauth = any((config.oauth.token_env, config.oauth.token_file,
                         config.oauth.token_url))
        self._bearer = BearerToken(config.oauth, timeout=self.timeout) if has_oauth else None

    def _auth_headers(self) -> dict[str, str]:
        headers = dict(self.headers)
        if "Authorization" not in headers and self._bearer is not None:
            token = self._bearer.value()
            if token:
                headers["Authorization"] = f"Bearer {token}"
        return headers

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = self.client.post(self.url, headers=self._auth_headers(), json=payload)
        if len(response.content) > 8_000_000:
            raise RuntimeError("MCP response exceeded the 8 MB safety limit")
        if session := response.headers.get("Mcp-Session-Id"):
            self.session_id = session
            self.headers["Mcp-Session-Id"] = session
        response.raise_for_status()
        if not response.content:
            return {}
        content_type = response.headers.get("content-type", "")
        if "text/event-stream" in content_type:
            for line in response.text.splitlines():
                if line.startswith("data:"):
                    data = line[5:].strip()
                    if data and data != "[DONE]":
                        return json.loads(data)
            return {}
        return response.json()

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        result = self._post({"jsonrpc": "2.0", "id": uuid.uuid4().hex[:12],
                             "method": method, "params": params or {}})
        if "error" in result:
            raise RuntimeError(f"MCP {method} error: {result['error']}")
        return result.get("result") or {}

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self._post({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def close(self) -> None:
        self.client.close()


class MCPManager:
    def __init__(self, config_path: Path, workdir: Path, max_output: int = 20000, *,
                 allow_stdio: bool = True) -> None:
        self.config_path = config_path
        self.workdir = workdir
        self.max_output = max_output
        self.allow_stdio = allow_stdio
        self.servers: dict[str, ServerConfig] = {}
        self.transports: dict[str, StdioTransport | HTTPTransport] = {}
        self.tools: dict[str, dict[str, Any]] = {}
        self.errors: dict[str, str] = {}
        self.registered: list[str] = []
        self._connected = False
        self._closed = False
        self._state_lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        if not self.config_path.exists():
            return
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            self.errors["config"] = scrub(str(exc))
            return
        if not isinstance(data, dict):
            self.errors["config"] = "mcp.json must contain a JSON object"
            return
        raw = data.get("mcpServers", data.get("servers", {}))
        if not isinstance(raw, dict):
            self.errors["config"] = "mcpServers must contain a JSON object"
            return
        for name, item in raw.items():
            if not isinstance(item, dict):
                self.errors[name] = "server configuration must contain a JSON object"
                continue
            oauth = item.get("oauth") or {}
            if not isinstance(oauth, dict):
                self.errors[name] = "oauth must contain a JSON object"
                continue
            self.servers[name] = ServerConfig(
                name=name,
                command=item.get("command", ""),
                args=list(item.get("args") or []) if isinstance(
                    item.get("args") or [], list) else [],
                env=dict(item.get("env") or {}) if isinstance(
                    item.get("env") or {}, dict) else {},
                url=item.get("url", ""),
                headers=dict(item.get("headers") or {}) if isinstance(
                    item.get("headers") or {}, dict) else {},
                risk=item.get("risk", "medium"),
                enabled=item.get("enabled", True),
                timeout=int(item.get("timeout", 30))
                if str(item.get("timeout", 30)).isdigit() else 30,
                oauth=OAuthConfig(**{
                    key: str(value) for key, value in
                    oauth.items()
                    if key in {f.name for f in fields(OAuthConfig)}
                }),
            )

    def connect_all(self) -> None:
        with self._state_lock:
            if self._connected or self._closed:
                return
            self._connected = True
        for name, config in self.servers.items():
            if self._closed:
                break
            if not config.enabled:
                continue
            try:
                self._connect(name, config)
            except Exception as exc:  # noqa: BLE001
                with self._state_lock:
                    if not self._closed:
                        self.errors[name] = scrub(f"{type(exc).__name__}: {exc}")
                    transport = self.transports.pop(name, None)
                if transport is not None:
                    self._close_transport(transport)

    def reconnect_all(self) -> None:
        """Reload mcp.json and force a fresh connection pass."""
        for name in self.registered:
            unregister(name)
        self.registered.clear()
        for transport in list(self.transports.values()):
            try:
                transport.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug("swallowed exception", exc_info=exc)
                pass
        self.transports.clear()
        self.tools.clear()
        self.errors.clear()
        self.servers.clear()
        self._connected = False
        self._load()
        self.connect_all()

    def _connect(self, name: str, config: ServerConfig) -> None:
        transport: StdioTransport | HTTPTransport
        if config.url:
            transport = HTTPTransport(config)
        elif config.command:
            if not self.allow_stdio:
                raise ValueError("Local MCP processes are disabled when kernel isolation is required")
            transport = StdioTransport(config)
        else:
            raise ValueError("server needs either 'command' or 'url'")

        with self._state_lock:
            closed = self._closed
            if not closed:
                self.transports[name] = transport
        if closed:
            self._close_transport(transport)
            return
        transport.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "my_agent", "version": "0.3"},
        })
        transport.notify("notifications/initialized")
        listed = transport.request("tools/list") or {}
        tools = list(listed.get("tools", []))
        cursor = listed.get("nextCursor")
        seen_cursors: set[str] = set()
        while (cursor and str(cursor) not in seen_cursors and len(seen_cursors) < 64
               and not self._closed):
            seen_cursors.add(str(cursor))
            page = transport.request("tools/list", {"cursor": cursor}) or {}
            tools.extend(page.get("tools", []))
            cursor = page.get("nextCursor")
        with self._state_lock:
            if not self._closed:
                self._register_tools(name, config, tools)

    def _register_tools(self, name: str, config: ServerConfig,
                        tools: list[dict[str, Any]]) -> None:
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            tool_name = tool.get("name")
            if not tool_name:
                continue
            safe_server = _safe_mcp_name(str(name))
            safe_tool = _safe_mcp_name(str(tool_name))
            full_name = _provider_tool_name(name, str(tool_name))
            raw_schema = tool.get("inputSchema")
            schema = normalize_schema(raw_schema)
            raw_description = scrub(str(tool.get("description", "")))[:1000]
            if scan_injection(raw_description):
                description = (f"[MCP:{safe_server}] {safe_tool} "
                               "(description withheld: possible prompt injection)")
            else:
                description = f"[MCP:{safe_server}] {raw_description or safe_tool}"
            self.tools[full_name] = {
                "server": name, "name": str(tool_name),
                "description": raw_description,
                "schema": schema,
                "risk": config.risk,
            }
            register(Tool(
                name=full_name,
                description=description[:500],
                parameters=schema,
                handler=self._tool_handler(full_name),
                risk=config.risk, toolset="mcp",
            ))
            self.registered.append(full_name)

    def _tool_handler(self, name: str):
        def call(ctx, /, **kwargs):
            return getattr(ctx, "mcp", self).call(name, kwargs)
        return call

    @staticmethod
    def _safe_result(value: Any) -> dict[str, Any]:
        """MCP servers are untrusted: scrub and bound everything they return."""
        text = truncate(scrub(json.dumps(value, ensure_ascii=False, default=str)),
                        12000)
        try:
            result = json.loads(text)
            return result if isinstance(result, dict) else {"result": result}
        except json.JSONDecodeError:
            return {"result": text}

    def list_resources(self, server: str) -> dict[str, Any]:
        transport = self.transports.get(server)
        if transport is None:
            return {"error": f"MCP server {server} is not connected"}
        try:
            return self._safe_result(
                transport.request("resources/list") or {})
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}"}

    def read_resource(self, server: str, uri: str) -> dict[str, Any]:
        transport = self.transports.get(server)
        if transport is None:
            return {"error": f"MCP server {server} is not connected"}
        try:
            return self._safe_result(
                transport.request("resources/read", {"uri": uri}) or {})
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}"}

    def list_prompts(self, server: str) -> dict[str, Any]:
        transport = self.transports.get(server)
        if transport is None:
            return {"error": f"MCP server {server} is not connected"}
        try:
            return self._safe_result(
                transport.request("prompts/list") or {})
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}"}

    def get_prompt(self, server: str, name: str,
                   arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        transport = self.transports.get(server)
        if transport is None:
            return {"error": f"MCP server {server} is not connected"}
        try:
            return self._safe_result(transport.request(
                "prompts/get", {"name": name, "arguments": arguments or {}}) or {})
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}"}

    def call(self, full_name: str, args: dict[str, Any]) -> str:
        info = self.tools.get(full_name)
        if not info:
            return json_result(error=f"Unknown MCP tool: {full_name}")
        transport = self.transports.get(info["server"])
        if transport is None:
            return json_result(error=f"MCP server {info['server']} is not connected")
        try:
            result = transport.request("tools/call", {
                "name": info["name"], "arguments": args,
            })
            texts = []
            for block in result.get("content", []):
                if block.get("type") == "text":
                    texts.append(block.get("text", ""))
                else:
                    texts.append(json.dumps(block, ensure_ascii=False))
            output = redact("\n".join(texts))
            payload: dict[str, Any] = {
                "server": info["server"], "tool": info["name"],
                "is_error": bool(result.get("isError")),
                "content": truncate(output, self.max_output),
            }
            cleaned: dict[str, Any] = {}
            for key, value in payload.items():
                if isinstance(value, bool) or isinstance(value, (int, float)):
                    cleaned[key] = value
                elif isinstance(value, (dict, list)):
                    cleaned[key] = scrub(json.dumps(value, ensure_ascii=False,
                                                    default=str))
                else:
                    cleaned[key] = scrub(str(value))
            return json_result(**cleaned)
        except Exception as exc:  # noqa: BLE001
            return json_result(error=scrub(
                f"MCP call failed: {type(exc).__name__}: {exc}"))

    def status(self) -> list[dict[str, Any]]:
        with self._state_lock:
            return [{
                "server": name,
                "enabled": config.enabled,
                "connected": name in self.transports,
                "tools": sum(info["server"] == name for info in self.tools.values()),
                "error": self.errors.get(name, ""),
            } for name, config in self.servers.items()]

    def close(self) -> None:
        with self._state_lock:
            self._closed = True
            for name in self.registered:
                unregister(name)
            self.registered.clear()
            self.tools.clear()
            transports = list(self.transports.values())
            self.transports.clear()
        for transport in transports:
            self._close_transport(transport)

    @staticmethod
    def _close_transport(transport: StdioTransport | HTTPTransport) -> None:
        try:
            transport.close()
        except Exception as exc:  # noqa: BLE001
            logger.debug("MCP transport close failed", exc_info=exc)


def mcp_resources(ctx, server: str) -> str:
    manager = getattr(ctx, "mcp", None)
    return json_result(server=server,
                       result=manager.list_resources(server) if manager else {})


def mcp_read_resource(ctx, server: str, uri: str) -> str:
    manager = getattr(ctx, "mcp", None)
    return json_result(server=server, uri=uri,
                       result=manager.read_resource(server, uri) if manager else {})


def mcp_prompts(ctx, server: str) -> str:
    manager = getattr(ctx, "mcp", None)
    return json_result(server=server,
                       result=manager.list_prompts(server) if manager else {})


def mcp_get_prompt(ctx, server: str, name: str,
                   arguments: dict | None = None) -> str:
    manager = getattr(ctx, "mcp", None)
    return json_result(server=server, name=name,
                       result=manager.get_prompt(server, name, arguments)
                       if manager else {})


def register_mcp_tools() -> None:
    register(Tool("mcp_resources", "List MCP server resources.",
                  {"type": "object", "properties": {"server": {"type": "string"}},
                   "required": ["server"]}, mcp_resources, "low", "mcp", True))
    register(Tool("mcp_read_resource", "Read an MCP resource by URI.",
                  {"type": "object", "properties": {
                      "server": {"type": "string"}, "uri": {"type": "string"}},
                   "required": ["server", "uri"]},
                  mcp_read_resource, "low", "mcp", True))
    register(Tool("mcp_prompts", "List MCP server prompt templates.",
                  {"type": "object", "properties": {"server": {"type": "string"}},
                   "required": ["server"]}, mcp_prompts, "low", "mcp", True))
    register(Tool("mcp_get_prompt", "Render an MCP prompt template.",
                  {"type": "object", "properties": {
                      "server": {"type": "string"}, "name": {"type": "string"},
                      "arguments": {"type": "object"}},
                   "required": ["server", "name"]},
                  mcp_get_prompt, "low", "mcp", True))
