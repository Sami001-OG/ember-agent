"""Web tools: search, page extraction, and generic HTTP requests."""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import zlib
from html.parser import HTMLParser
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import httpx

from ..safety import scrub
from .common import json_result, redact, truncate
from .registry import Tool, ToolContext, register

MAX_BODY_BYTES = 5_000_000


class _SearchParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self.current: dict[str, str] = {}
        self.mode: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        classes = dict(attrs).get("class") or ""
        if "result__a" in classes:
            self.mode = "title"
            self.current = {"url": dict(attrs).get("href") or "", "title": ""}
        elif "result__snippet" in classes:
            self.mode = "snippet"
            self.current.setdefault("snippet", "")

    def handle_data(self, data: str) -> None:
        if self.mode:
            self.current[self.mode] = self.current.get(self.mode, "") + data

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self.mode and self.current.get("url"):
            if self.mode == "snippet":
                self.results.append(self.current)
                self.current = {}
            self.mode = None


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript", "svg"}:
            self.skip += 1
        elif tag in {"p", "div", "br", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self.skip:
            self.skip -= 1
        elif tag in {"p", "div", "li", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip and data.strip():
            self.parts.append(data.strip())

    def text(self) -> str:
        text = " ".join(self.parts)
        return re.sub(r"\n\s*\n+", "\n", text).strip()


def _clean_url(url: str) -> str:
    parsed = urlparse(url)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        return unquote(target) or url
    return url


def web_search(ctx: ToolContext, query: str, limit: int = 5) -> str:
    try:
        # This is a fixed, public search endpoint. The generic IP-pinning path
        # is appropriate for model-supplied URLs, but DuckDuckGo answers it
        # with a bot challenge; a direct TLS request keeps the trusted host.
        with httpx.Client(timeout=30, trust_env=False, follow_redirects=False) as client:
            response = client.get(
                "https://html.duckduckgo.com/html/",
                params={"q": str(query)},
                headers={"User-Agent": "Mozilla/5.0 (compatible; my_agent/0.2)"},
            )
            response.raise_for_status()
            html = response.text
        parser = _SearchParser()
        parser.feed(html)
        results = []
        count = max(1, min(10, int(limit)))
        for item in parser.results[:count]:
            results.append({
                "title": item.get("title", "").strip(),
                "url": _clean_url(item.get("url", "")),
                "snippet": re.sub(r"\s+", " ", item.get("snippet", "")).strip()[:400],
            })
        if not results:
            return json_result(query=query, results=[], note="No results parsed from search engine")
        return json_result(query=query, results=results)
    except Exception as exc:  # noqa: BLE001
        return json_result(error=f"Search failed: {exc}")


_BLOCKED_NETWORKS = (
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("198.18.0.0/15"),
)


def _check_address(address: str) -> None:
    """Reject one resolved address; mixed public/private sets are rejected."""
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError as exc:
        raise ValueError(f"could not parse resolved address {address!r}") from exc
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (ip.is_loopback or ip.is_private or ip.is_link_local
            or ip.is_reserved or ip.is_multicast or ip.is_unspecified
            or any(ip in network for network in _BLOCKED_NETWORKS)):
        raise ValueError("private/loopback network destinations are not allowed")


def resolve_url(url: str) -> tuple[str, str]:
    """Validate *url* and return (IP-pinned URL, original hostname).

    The hostname is resolved exactly once. Every returned address is checked
    before one is selected, so a DNS answer cannot change between validation
    and connection (no second lookup exists). TLS verification still targets
    the original hostname through the SNI extension and Host header.
    """
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("only http/https URLs with a host are allowed")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URL credentials are not allowed")
    host = parsed.hostname.lower().encode("idna").decode("ascii")
    if "%" in host:
        raise ValueError("scoped addresses are not allowed")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError("local hostnames are not allowed")
    try:
        port = _origin(url)[2]
    except ValueError as exc:
        raise ValueError("invalid port in URL") from exc
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as exc:
        raise ValueError("host could not be resolved") from exc
    addresses: list[str] = []
    for info in infos:
        address = info[4][0]
        if address not in addresses:
            addresses.append(address)
    if not addresses:
        raise ValueError("host could not be resolved")
    for address in addresses:
        _check_address(address)
    ip = addresses[0]
    if ":" in ip:
        ip = f"[{ip}]"
    netloc = ip if parsed.port is None else f"{ip}:{parsed.port}"
    return parsed._replace(netloc=netloc).geturl(), host


def validate_url(url: str) -> str:
    """Reject non-HTTP and loopback/private/link-local destinations."""
    resolve_url(url)
    return url


def pin_url(url: str) -> tuple[str, str]:
    """Resolve once and return a URL pinned to the validated IP (+ Host header)."""
    return resolve_url(url)


_REDIRECT_CODES = {301, 302, 303, 307, 308}
_BODY_ARGUMENTS = {"content", "data", "json", "files"}
_BODY_HEADERS = {"content-type", "content-length", "content-encoding", "transfer-encoding"}


def _origin(url: str) -> tuple[str, str, int]:
    parsed = urlparse(url)
    default_port = 443 if parsed.scheme == "https" else 80
    port = parsed.port if parsed.port is not None else default_port
    if not port:
        raise ValueError("invalid port in URL")
    host = (parsed.hostname or "").lower().encode("idna").decode("ascii")
    return parsed.scheme, host, port


def _authority(url: str, host: str) -> str:
    scheme, _, port = _origin(url)
    address = f"[{host}]" if ":" in host else host
    default_port = 443 if scheme == "https" else 80
    return address if port == default_port else f"{address}:{port}"


def _request_following_checked_redirects(client, method: str, url: str, **kwargs):
    """Follow validated redirects with credentials scoped to the original origin."""
    request_headers = httpx.Headers(kwargs.pop("headers", {}) or {})
    current = url
    method = method.upper()
    for _ in range(6):
        pinned, host = pin_url(current)
        headers = request_headers.copy()
        headers["Host"] = _authority(current, host)
        # Pool keys contain the pinned IP, not the TLS hostname. Close each
        # connection so another origin at the same IP gets its own handshake.
        headers["Connection"] = "close"
        headers["Accept-Encoding"] = "identity"
        request = httpx.Request(method, pinned, headers=headers,
                                extensions={"sni_hostname": host}, **kwargs)
        response = client.send(request, stream=True, follow_redirects=False, auth=None)
        try:
            location = response.headers.get("location")
            if response.status_code not in _REDIRECT_CODES or not location:
                return _buffered(response)
            target = urljoin(current, location)
            kwargs.pop("params", None)
            cross_origin = _origin(target) != _origin(current)
            drop_body = response.status_code in {301, 302, 303} and method not in {"GET", "HEAD"}
            if cross_origin:
                # Arbitrary caller headers can carry credentials. Do not
                # forward them or copy a redirect query into a different origin.
                if not drop_body and (method not in {"GET", "HEAD"} or request.content):
                    raise ValueError("cross-origin redirect would replay the request")
                request_headers.clear()
                target = urlparse(target)._replace(query="", fragment="").geturl()
                drop_body = True
            if drop_body:
                if method != "HEAD":
                    method = "GET"
                for key in _BODY_ARGUMENTS:
                    kwargs.pop(key, None)
                for key in _BODY_HEADERS:
                    request_headers.pop(key, None)
            current = target
        finally:
            response.close()
    raise ValueError("too many redirects")


def _buffered(response: httpx.Response) -> httpx.Response:
    body = bytearray()
    encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if response.is_stream_consumed or encoding in {"", "identity"}:
        for chunk in response.iter_bytes(chunk_size=65536):
            if len(body) + len(chunk) > MAX_BODY_BYTES:
                raise ValueError(f"response body exceeds {MAX_BODY_BYTES} bytes")
            body.extend(chunk)
    else:
        window = {"gzip": 16 + zlib.MAX_WBITS, "deflate": zlib.MAX_WBITS}.get(encoding)
        if window is None:
            raise ValueError("unsupported response encoding after requesting identity")
        decoder = zlib.decompressobj(window)
        wire_bytes = 0
        for chunk in response.iter_raw(chunk_size=65536):
            wire_bytes += len(chunk)
            if wire_bytes > MAX_BODY_BYTES:
                raise ValueError(f"response body exceeds {MAX_BODY_BYTES} bytes")
            body.extend(decoder.decompress(chunk, MAX_BODY_BYTES - len(body) + 1))
            if len(body) > MAX_BODY_BYTES:
                raise ValueError(f"response body exceeds {MAX_BODY_BYTES} bytes")
        if not decoder.eof or decoder.unused_data:
            raise ValueError("invalid compressed response body")
    headers = response.headers.copy()
    # iter_bytes returns decoded content. The detached response must not
    # decode it a second time.
    headers.pop("content-encoding", None)
    headers.pop("content-length", None)
    return httpx.Response(
        response.status_code, headers=headers, content=bytes(body),
        request=response.request, extensions=response.extensions,
    )


def web_fetch(ctx: ToolContext, url: str, max_chars: int = 12000) -> str:
    try:
        with httpx.Client(timeout=30, trust_env=False) as client:
            response = _request_following_checked_redirects(
                client, "GET", url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; my_agent/0.2)"})
            response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        if "json" in content_type:
            text = json.dumps(response.json(), ensure_ascii=False, indent=2)
        elif "html" in content_type or "<html" in response.text[:500].lower():
            parser = _TextExtractor()
            parser.feed(response.text)
            text = parser.text()
        else:
            text = response.text
        return json_result(url=str(response.url), status=response.status_code,
                           content=truncate(redact(text), min(max_chars, ctx.config.max_output)))
    except Exception as exc:  # noqa: BLE001
        return json_result(error=f"Fetch failed: {exc}")


def http_request(ctx: ToolContext, method: str, url: str, headers: dict | None = None,
                 body: str = "", params: dict | None = None) -> str:
    try:
        with httpx.Client(timeout=45, trust_env=False) as client:
            response = _request_following_checked_redirects(
                client, method.upper(), url, headers=headers or {}, params=params,
                content=body.encode() if body else None)
        clean_headers = {key: scrub(str(value))
                         for key, value in dict(response.headers).items()}
        return json_result(status=response.status_code,
                           headers=clean_headers,
                           body=truncate(redact(response.text), ctx.config.max_output))
    except Exception as exc:  # noqa: BLE001
        return json_result(error=f"HTTP request failed: {exc}")


def register_web() -> None:
    register(Tool(
        "web_search", "Search the web with DuckDuckGo. Returns titles, URLs, snippets.",
        {"type": "object", "properties": {
            "query": {"type": "string"}, "limit": {"type": "integer"}},
         "required": ["query"]}, web_search, "low", "web", True,
    ))
    register(Tool(
        "web_fetch", "Fetch a URL and extract readable text (HTML or JSON).",
        {"type": "object", "properties": {
            "url": {"type": "string"}, "max_chars": {"type": "integer"}},
         "required": ["url"]}, web_fetch, "low", "web", True,
    ))
    register(Tool(
        "http_request", "Make an arbitrary HTTP request (method, url, headers, body).",
        {"type": "object", "properties": {
            "method": {"type": "string"}, "url": {"type": "string"},
            "headers": {"type": "object"}, "body": {"type": "string"},
            "params": {"type": "object"}},
         "required": ["method", "url"]}, http_request, "medium", "web",
    ))
