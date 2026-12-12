"""Integration tests for the remote streamable-HTTP MCP transport."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from my_agent.mcp import MCPManager
from my_agent.tools.registry import get

TOOLS = [{
    "name": "echo",
    "description": "Echo text back",
    "inputSchema": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
}]


class _Handler(BaseHTTPRequestHandler):
    server_version = "MockMCP/1.0"

    def log_message(self, *args) -> None:  # silence test output
        pass

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def _json(self, payload: dict, status: int = 200,
              headers: dict | None = None) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802
        body = self._body()
        method = body.get("method")
        state = self.server.state
        state["requests"].append({
            "method": method,
            "headers": {k.lower(): v for k, v in self.headers.items()},
            "body": body,
        })
        if method == "notifications/initialized":
            self.send_response(202)
            self.end_headers()
            return
        if method == "initialize":
            self._json({"jsonrpc": "2.0", "id": body["id"], "result": {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock", "version": "1"},
            }}, headers={"Mcp-Session-Id": "sess-1"})
            return
        if method == "tools/list":
            result = {"tools": TOOLS}
            if state["sse"]:
                data = json.dumps({"jsonrpc": "2.0", "id": body["id"],
                                   "result": result}).encode()
                payload = b"event: message\ndata: " + data + b"\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self._json({"jsonrpc": "2.0", "id": body["id"], "result": result})
            return
        if method == "tools/call":
            if state["fail"]:
                self._json({"jsonrpc": "2.0", "id": body["id"],
                            "error": {"code": -32603, "message": "boom"}})
                return
            args = body.get("params", {}).get("arguments", {})
            self._json({"jsonrpc": "2.0", "id": body["id"], "result": {
                "content": [{"type": "text",
                             "text": f"ECHO:{args.get('text', '')}"}],
                "isError": False,
            }})
            return
        self._json({"jsonrpc": "2.0", "id": body.get("id"),
                    "error": {"code": -32601, "message": "unknown"}})


class MCPHTTPTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.state = {"requests": [], "sse": False, "fail": False}
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.url = f"http://127.0.0.1:{self.server.server_port}/mcp"
        self.manager: MCPManager | None = None

    def tearDown(self) -> None:
        if self.manager is not None:
            self.manager.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.tmp.cleanup()

    def _connect(self, **extra) -> MCPManager:
        config = {"mcpServers": {"remote": {
            "url": self.url,
            "headers": {"Authorization": "Bearer test-token"},
            **extra,
        }}}
        path = self.root / "mcp.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        self.manager = MCPManager(path, self.root)
        self.manager.connect_all()
        return self.manager

    def test_json_transport_registers_and_calls_tool(self) -> None:
        manager = self._connect()
        self.assertIn("mcp__remote__echo", manager.registered)
        self.assertIsNotNone(get("mcp__remote__echo"))

        result = json.loads(manager.call("mcp__remote__echo", {"text": "hello"}))
        self.assertEqual(result["content"], "ECHO:hello")
        self.assertFalse(result["is_error"])

        calls = [r for r in self.server.state["requests"]
                 if r["method"] == "tools/call"]
        self.assertEqual(len(calls), 1)
        # Session id and auth headers must be forwarded on later requests.
        self.assertEqual(calls[0]["headers"].get("mcp-session-id"), "sess-1")
        self.assertEqual(calls[0]["headers"].get("authorization"),
                         "Bearer test-token")

    def test_sse_responses_are_parsed(self) -> None:
        self.server.state["sse"] = True
        manager = self._connect()
        self.assertIn("mcp__remote__echo", manager.registered)
        result = json.loads(manager.call("mcp__remote__echo", {"text": "sse"}))
        self.assertEqual(result["content"], "ECHO:sse")

    def test_rpc_error_is_returned_as_tool_error(self) -> None:
        manager = self._connect()
        self.server.state["fail"] = True
        result = json.loads(manager.call("mcp__remote__echo", {"text": "x"}))
        self.assertIn("error", result)
        self.assertIn("boom", result["error"])

    def test_unreachable_server_is_recorded_not_raised(self) -> None:
        config = {"mcpServers": {"dead": {"url": "http://127.0.0.1:1/mcp",
                                          "timeout": 1}}}
        path = self.root / "mcp.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        self.manager = MCPManager(path, self.root)
        self.manager.connect_all()
        self.assertNotIn("mcp__dead__echo", self.manager.registered)
        self.assertTrue(self.manager.errors.get("dead"))
        self.assertFalse(self.manager.status()[0]["connected"])

    def test_close_unregisters_tools(self) -> None:
        manager = self._connect()
        self.assertIsNotNone(get("mcp__remote__echo"))
        manager.close()
        self.assertIsNone(get("mcp__remote__echo"))
        self.assertEqual(manager.status()[0]["tools"], 0)


if __name__ == "__main__":
    unittest.main()
