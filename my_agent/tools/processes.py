"""Background process manager used by the `terminal` and `process` tools."""


from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import os
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..sandbox import command_shell
from ..security import sandbox_env
from .common import redact, safe_path, truncate



IS_WINDOWS = os.name == "nt"

_CAN_WAIT_WITHOUT_REAPING = all(
    hasattr(os, name) for name in ("waitid", "P_PID", "WEXITED", "WNOHANG", "WNOWAIT")
)


def _leader_exited(process: subprocess.Popen) -> bool:
    """Check for exit while retaining the original PID, where supported."""
    if process.returncode is not None:
        return True
    if _CAN_WAIT_WITHOUT_REAPING:
        try:
            return os.waitid(
                os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT
            ) is not None
        except ChildProcessError:
            # An external waiter may already have reaped the leader.
            pass
    return process.poll() is not None


@dataclass
class ManagedProcess:
    id: str
    command: str
    process: subprocess.Popen
    log_path: Path
    started: float = field(default_factory=time.time)
    rotations: int = 0
    truncated: bool = False
    buffer: bytearray = field(default_factory=bytearray, repr=False)
    reader: threading.Thread | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _lifecycle: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def running(self) -> bool:
        with self._lifecycle:
            if not _leader_exited(self.process):
                return True
            if self.process.returncode is None:
                # The dead leader's PID is still reserved. Stop descendants
                # even when they closed the output pipe, then reap the leader.
                terminate_group(self.process, grace=0)
            return False

    def terminate(self) -> None:
        with self._lifecycle:
            if self.process.returncode is None:
                terminate_group(self.process)
            elif not _CAN_WAIT_WITHOUT_REAPING and self.reader is not None and self.reader.is_alive():
                terminate_group(self.process)

    def output(self, limit: int = 20000) -> str:
        with self._lock:
            if self.buffer:
                data = bytes(self.buffer).decode("utf-8", errors="replace")
                if self.truncated:
                    data = "[... earlier output truncated ...]\n" + data
            else:
                # Fallback for a log written before this process entry existed.
                try:
                    size = self.log_path.stat().st_size
                    with self.log_path.open("rb") as stream:
                        if size > 2_000_000:
                            stream.seek(size - 2_000_000)
                        data = stream.read().decode("utf-8", errors="replace")
                except (FileNotFoundError, OSError):
                    data = ""
        return truncate(redact(data), limit)


def terminate_group(process: subprocess.Popen, grace: float = 0.5) -> None:
    """Stop a process group created with start_new_session, even if its leader exited."""
    if IS_WINDOWS:
        # Windows has no process-group killpg. taskkill /T also stops children
        # created by the shell and avoids leaving an orphaned console tree.
        # It can be absent (stripped images) or fail with a non-zero status
        # (already exited parent); neither means the tree is gone, so fall
        # back to killing the direct child and report nothing as success.
        killed = False
        try:
            completed = subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True, check=False, timeout=max(grace + 5, 6))
            killed = completed.returncode == 0
        except (OSError, subprocess.SubprocessError):
            killed = False
        if not killed:
            try:
                process.kill()
            except (OSError, ProcessLookupError):
                pass
        try:
            process.wait(timeout=max(grace + 2, 3))
        except (OSError, subprocess.TimeoutExpired):
            pass
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait(timeout=max(grace, 0.01))
        return
    if _CAN_WAIT_WITHOUT_REAPING and process.returncode is None:
        deadline = time.monotonic() + grace
        while not _leader_exited(process) and time.monotonic() < deadline:
            time.sleep(min(0.01, max(0, deadline - time.monotonic())))
    else:
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
    # A descendant can survive SIGTERM after the leader exits. Where waitid
    # is available, the leader has not been reaped yet, preventing PID reuse.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=2)


def run_foreground(args: list[str] | str, cwd: Path, timeout: int, *,
                   shell: bool = False, env: dict[str, str] | None = None,
                   cancelled: Callable[[], bool] | None = None,
                   on_output: Callable[[str, str], None] | None = None) -> dict[str, Any]:
    """Run a process that can actually be interrupted by ctx.cancelled."""
    proc = subprocess.Popen(
        args, shell=shell, executable=command_shell() if shell else None,
        cwd=cwd, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        start_new_session=True, env=env,
    )
    stdout: list[str] = []
    stderr: list[str] = []

    def drain(stream, sink: list[str], label: str = "") -> None:
        # read1 on the underlying buffered binary stream returns whatever
        # one raw read yields instead of blocking to fill 16KiB (text-mode
        # read(16384) waits for a full buffer/EOF) -- small incremental
        # output from long-running commands reaches on_output immediately.
        import codecs

        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        raw_stream = getattr(stream, "buffer", stream)
        read_once = getattr(raw_stream, "read1", None) or getattr(stream, "read1", stream.read)
        try:
            size = 0
            while True:
                piece = read_once(16384)
                if not piece:
                    break
                chunk = decoder.decode(piece) if isinstance(piece, (bytes, bytearray)) else piece
                if size < 2_000_000:
                    chunk = chunk[:2_000_000 - size]
                    sink.append(chunk)
                    size += len(chunk)
                    if on_output is not None:
                        try:
                            on_output(label, chunk)
                        except Exception as exc:  # noqa: BLE001
                            logger.debug("shell output callback failed", exc_info=exc)
        except (OSError, ValueError):
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    readers = [threading.Thread(target=drain, args=(proc.stdout, stdout, "stdout"),
                                daemon=True),
               threading.Thread(target=drain, args=(proc.stderr, stderr, "stderr"),
                                daemon=True)]
    for reader in readers:
        reader.start()
    deadline = time.monotonic() + timeout
    interrupted = False
    try:
        while proc.poll() is None:
            if cancelled and cancelled():
                interrupted = True
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        if interrupted or proc.poll() is None:
            terminate_group(proc)
            for reader in readers:
                reader.join(timeout=2)
            if interrupted:
                return {"cancelled": True, "exit_code": -1,
                        "stdout": "".join(stdout), "stderr": "".join(stderr)}
            return {"timed_out": True, "exit_code": -1,
                    "stdout": "".join(stdout), "stderr": "".join(stderr)}
        for reader in readers:
            reader.join(timeout=0.25)
        if any(reader.is_alive() for reader in readers):
            terminate_group(proc)
            for reader in readers:
                reader.join(timeout=0.5)
        return {"exit_code": proc.returncode, "stdout": "".join(stdout),
                "stderr": "".join(stderr)}
    except BaseException:
        # Ctrl-C and unexpected exceptions must not leave the detached child
        # (or its process group) running after the turn has unwound.
        try:
            terminate_group(proc)
        except Exception as cleanup_exc:  # noqa: BLE001
            logger.debug("foreground cleanup failed", exc_info=cleanup_exc)
        finally:
            for reader in readers:
                reader.join(timeout=1)
        raise


class ProcessManager:
    def __init__(self, workdir: Path, max_output: int = 20000,
                 max_log_bytes: int = 4_000_000,
                 log_tail_bytes: int = 1_000_000,
                 max_buffer_bytes: int = 2_000_000,
                 on_event: Callable[[str, dict[str, Any]], None] | None = None) -> None:
        self.on_event = on_event
        self.workdir = workdir
        self.max_output = max_output
        self.max_log_bytes = max(1024, int(max_log_bytes))
        self.log_tail_bytes = max(256, min(int(log_tail_bytes),
                                           self.max_log_bytes))
        self.max_buffer_bytes = max(self.log_tail_bytes,
                                    int(max_buffer_bytes))
        self.processes: dict[str, ManagedProcess] = {}
        self._lock = threading.RLock()

    def start(self, command: str, cwd: str | None = None) -> ManagedProcess:
        with self._lock:
            completed = [p for p in self.processes.values()
                         if not p.running and p.reader is not None and not p.reader.is_alive()]
            if len(self.processes) - len(completed) >= 32:
                raise RuntimeError("too many running managed processes (limit 32)")
            for entry in completed[:-31]:
                self.kill(entry.id)
                entry.log_path.unlink(missing_ok=True)
                del self.processes[entry.id]
            return self._start(command, cwd)

    def _start(self, command: str, cwd: str | None) -> ManagedProcess:
        workdir = safe_path(self.workdir, cwd) if cwd else self.workdir
        pid = uuid.uuid4().hex[:10]
        fd, name = tempfile.mkstemp(prefix=f"ember-proc-{pid}-", suffix=".log")
        log_path = Path(name)
        # The collector, not the child, owns the log file. This removes the
        # truncate-vs-append race that existed when the child wrote directly
        # to a file the manager rotated.
        handle = os.fdopen(fd, "wb", buffering=0)
        try:
            process = subprocess.Popen(
                command,
                shell=True,
                executable=command_shell(),
                cwd=workdir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.PIPE,
                text=False,
                start_new_session=True,
                env=sandbox_env(),
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            handle.close()
            try:
                log_path.unlink()
            except OSError:
                pass
            raise
        entry = ManagedProcess(id=pid, command=command, process=process,
                               log_path=log_path)
        self.processes[pid] = entry
        if self.on_event is not None:
            try:
                self.on_event("shell.started", {
                    "shell_id": pid, "command": command, "pid": process.pid,
                    "background": True})
            except Exception as exc:  # noqa: BLE001
                logger.debug("process event callback failed", exc_info=exc)
        reader = threading.Thread(
            target=self._collect, args=(entry, process.stdout, handle),
            daemon=True, name=f"proc-out-{pid}")
        entry.reader = reader
        reader.start()
        return entry

    def _collect(self, entry: ManagedProcess, stream, handle) -> None:
        """Drain the pipe into a bounded ring buffer and a bounded log.

        Only this thread writes the log, so truncating and rewriting the saved
        tail cannot race with a child append. The newest bytes always survive.
        """
        read = getattr(stream, "read1", stream.read)
        try:
            while True:
                try:
                    chunk = read(65536)
                except (OSError, ValueError):
                    break
                if not chunk:
                    break
                with entry._lock:
                    entry.buffer.extend(chunk)
                    if len(entry.buffer) > self.max_buffer_bytes:
                        del entry.buffer[:len(entry.buffer)
                                         - self.max_buffer_bytes]
                        entry.truncated = True
                    try:
                        # Rotate *before* the write when the chunk would cross
                        # the cap. Checking afterwards left a transient window
                        # where another thread could observe an oversized file
                        # (or a whole 64 KiB chunk above the limit).
                        handle.flush()
                        position = handle.tell()
                        if position + len(chunk) > self.max_log_bytes:
                            tail = bytes(entry.buffer[-self.log_tail_bytes:])
                            os.ftruncate(handle.fileno(), 0)
                            os.lseek(handle.fileno(), 0, os.SEEK_SET)
                            handle.write(tail)
                            handle.flush()
                            entry.rotations += 1
                        else:
                            handle.write(chunk)
                    except OSError:
                        pass
        finally:
            try:
                stream.close()
            finally:
                handle.close()

    def get(self, session_id: str) -> ManagedProcess | None:
        return self.processes.get(session_id)

    def close(self) -> None:
        with self._lock:
            for entry in list(self.processes.values()):
                try:
                    self.kill(entry.id)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    logger.debug("process cleanup failed", exc_info=exc)
                finally:
                    entry.log_path.unlink(missing_ok=True)
            self.processes.clear()

    def list(self) -> list[dict[str, object]]:
        now = time.time()
        return [
            {
                "id": p.id,
                "command": p.command,
                "running": p.running,
                "returncode": p.process.returncode,
                "pid": p.process.pid,
                "started": p.started,
                "elapsed": round(now - p.started, 3),
            }
            for p in tuple(self.processes.values())
        ]

    def poll(self, session_id: str) -> dict[str, object]:
        p = self._require(session_id)
        return {"id": p.id, "running": p.running, "returncode": p.process.returncode}

    def log(self, session_id: str, limit: int | None = None) -> str:
        return self._require(session_id).output(limit or self.max_output)

    def write(self, session_id: str, data: str, *,
              cancelled=None, timeout: float = 2.0) -> str:
        p = self._require(session_id)
        stream = p.process.stdin
        if stream is None:
            raise ValueError("Process has no stdin")
        payload = data.encode()
        if len(payload) > 1_000_000:
            raise ValueError("process write is limited to 1 MB at a time")
        stream.flush()
        if os.name == "nt":
            # No portable non-blocking pipe write on Windows. Keep the common
            # small-input path bounded by the payload cap above.
            if cancelled and cancelled():
                raise TimeoutError("process write cancelled")
            stream.write(payload)
            stream.flush()
            return "written"
        fd = stream.fileno()
        blocking = os.get_blocking(fd)
        os.set_blocking(fd, False)
        try:
            offset = 0
            deadline = time.monotonic() + max(0.05, timeout)
            while offset < len(payload):
                if cancelled and cancelled():
                    raise TimeoutError("process write cancelled")
                try:
                    written = os.write(fd, payload[offset:offset + 65_536])
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            "process write timed out; the child is not reading stdin") from None
                    time.sleep(0.02)
                    continue
                if written <= 0:
                    raise OSError("process stdin closed during write")
                offset += written
            return "written"
        finally:
            try:
                os.set_blocking(fd, blocking)
            except OSError:
                pass

    def kill(self, session_id: str) -> str:
        p = self._require(session_id)
        if self.on_event is not None:
            try:
                self.on_event("shell.finished", {
                    "shell_id": session_id, "command": p.command,
                    "status": "cancelled", "exit_code": p.process.poll(),
                    "elapsed": round(time.time() - p.started, 3)})
            except Exception as exc:  # noqa: BLE001
                logger.debug("process event callback failed", exc_info=exc)
        p.terminate()
        if p.process.stdin is not None:
            try:
                p.process.stdin.close()
            except OSError:
                pass
        if p.reader is not None:
            p.reader.join(timeout=2)
        return f"terminated {session_id}"

    def wait(self, session_id: str, timeout: int = 30,
             cancelled=None) -> dict[str, object]:
        p = self._require(session_id)
        deadline = time.monotonic() + max(0, min(int(timeout or 30), 300))
        while p.running:
            if cancelled and cancelled():
                return {"id": p.id, "running": True, "cancelled": True}
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return {"id": p.id, "running": True, "timed_out": True}
            if _CAN_WAIT_WITHOUT_REAPING:
                # Popen.wait() would release the leader PID before cleanup.
                time.sleep(min(remaining, 0.01))
            else:
                try:
                    p.process.wait(timeout=min(remaining, 0.1) if cancelled else remaining)
                except subprocess.TimeoutExpired:
                    continue
        if p.reader is not None:
            p.reader.join(timeout=2)
        return {"id": p.id, "running": False, "returncode": p.process.returncode}

    def _require(self, session_id: str) -> ManagedProcess:
        p = self.processes.get(session_id)
        if p is None:
            active = ", ".join(sorted(self.processes)[:10]) or "none"
            raise ValueError(
                f"No process with id {session_id!r}; active process ids: {active}. "
                "Use the exact `id` from process start or list.")
        return p
