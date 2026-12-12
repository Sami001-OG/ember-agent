"""Optional whole-request deadlines for Ember's synchronous model clients."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import Future
from typing import Any, TypeVar

import httpx


class RequestDeadlineExceeded(RuntimeError):
    """The provider may have accepted this request. Do not replay it."""

    def __init__(self, seconds: float) -> None:
        super().__init__(f"Provider request exceeded {seconds:g}s.")
        self.seconds = seconds
        self.usage: dict[str, Any] | None = None


_T = TypeVar("_T")
_loop_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None


def _install_resolver(loop: asyncio.AbstractEventLoop) -> None:
    # asyncio's default DNS executor uses non-daemon threads. A stuck system
    # resolver can outlive cancellation and otherwise block CLI shutdown.
    # Bound that residual work; cancelled lookups never start a connection.
    slots = asyncio.Semaphore(4)

    async def resolve(host, port, *, family=0, type=0, proto=0, flags=0):
        await slots.acquire()
        answer = loop.create_future()
        # AnyIO passes IDNA-encoded hostnames. Keep loopback and the native
        # resolver behavior consistent with the standard synchronous path.
        host = host.decode("ascii") if isinstance(host, bytes) else host

        def done(result, error):
            slots.release()
            if not answer.done():
                if error is None:
                    answer.set_result(result)
                else:
                    answer.set_exception(error)

        def lookup():
            try:
                result = socket.getaddrinfo(host, port, family, type, proto, flags)
            except Exception as exc:  # DNS errors must reach the awaiting socket.
                loop.call_soon_threadsafe(done, None, exc)
            else:
                loop.call_soon_threadsafe(done, result, None)

        try:
            threading.Thread(target=lookup, daemon=True, name="ember-provider-dns").start()
        except RuntimeError:
            slots.release()
            raise
        return await answer

    loop.getaddrinfo = resolve


def _io_loop() -> asyncio.AbstractEventLoop:
    """One I/O loop for opt-in clients. Async sockets can actually be cancelled."""
    global _loop
    with _loop_lock:
        if _loop is None:
            loop = asyncio.new_event_loop()
            _install_resolver(loop)
            threading.Thread(target=loop.run_forever, daemon=True,
                             name="ember-provider-io").start()
            _loop = loop
        return _loop


class _Deadline:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.end = time.monotonic() + seconds
        self.loop = _io_loop()

    def run(self, operation: Callable[[], Awaitable[_T]]) -> _T:
        async def invoke() -> _T:
            remaining = self.end - time.monotonic()
            if remaining <= 0:
                raise RequestDeadlineExceeded(self.seconds)
            try:
                async with asyncio.timeout(remaining):
                    return await operation()
            except TimeoutError as exc:
                raise RequestDeadlineExceeded(self.seconds) from exc

        remaining = self.end - time.monotonic()
        if remaining <= 0:
            raise RequestDeadlineExceeded(self.seconds)
        pending = asyncio.run_coroutine_threadsafe(invoke(), self.loop)
        try:
            # Allow async socket cleanup to finish. If the loop itself is
            # starved, cancel without leaving the calling agent blocked.
            return pending.result(timeout=remaining + 0.1)
        except TimeoutError as exc:
            pending.cancel()
            raise RequestDeadlineExceeded(self.seconds) from exc
        except BaseException:
            if not pending.done():
                pending.cancel()
            raise


class _Body(httpx.SyncByteStream):
    def __init__(self, response: httpx.Response, deadline: _Deadline) -> None:
        self.response = response
        self.deadline = deadline
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        chunks = self.response.aiter_raw()
        while True:
            try:
                yield self.deadline.run(chunks.__anext__)
            except StopAsyncIteration:
                return

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        # Close even when the request budget has already expired. Using the
        # expired budget here would skip closing the HTTP connection.
        pending = asyncio.run_coroutine_threadsafe(self.response.aclose(), self.deadline.loop)
        _settle_close(pending)


def _settle_close(pending: Future[None]) -> None:
    try:
        pending.result(timeout=0.1)
    except (TimeoutError, httpx.TransportError):
        # An async close still in flight may finish on the I/O loop. Do not
        # mask the original provider error or hold the agent indefinitely.
        pass


class DeadlineTransport(httpx.BaseTransport):
    """Adapt async HTTP sockets without changing HTTPX request/response hooks."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.transport = httpx.AsyncHTTPTransport(retries=0)
        self.loop: asyncio.AbstractEventLoop | None = None

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        deadline = _Deadline(self.seconds)
        self.loop = deadline.loop
        # Model payloads are finite JSON, not streaming uploads. Keep the
        # timeout dict shared so the existing header/body transition works.
        inner = httpx.Request(request.method, request.url, headers=request.headers,
                              content=request.read(), extensions=request.extensions)
        response = deadline.run(lambda: self.transport.handle_async_request(inner))
        return httpx.Response(response.status_code, headers=response.headers,
                              stream=_Body(response, deadline), extensions=response.extensions)

    def close(self) -> None:
        if self.loop is not None:
            _settle_close(asyncio.run_coroutine_threadsafe(self.transport.aclose(), self.loop))
