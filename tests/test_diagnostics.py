"""Diagnostics log isolation: file-only, redacted, rotating, stdio-guarded."""

from __future__ import annotations

import io
import logging
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from my_agent import diagnostics
from my_agent.config import Config


class DiagnosticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self._root_handlers = list(logging.getLogger().handlers)
        self._excepthook = sys.excepthook
        self._thread_hook = threading.excepthook
        self.config = Config(
            workdir=self.root, session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            mcp_config=self.root / "mcp.json",
            custom_models_file=self.root / "custom_models.json",
            log_file=str(self.root / "logs" / "ember.log"))

    def tearDown(self) -> None:
        root = logging.getLogger()
        for handler in list(root.handlers):
            root.removeHandler(handler)
            try:
                handler.close()
            except Exception:  # noqa: BLE001
                pass
        for handler in self._root_handlers:
            root.addHandler(handler)
        for name in diagnostics._HTTP_LOGGERS:
            child = logging.getLogger(name)
            child.handlers = []
            child.propagate = True
        sys.excepthook = self._excepthook
        threading.excepthook = self._thread_hook
        diagnostics._LOG_PATH = None
        diagnostics._HANDLER = None
        self.tmp.cleanup()

    def test_configure_routes_everything_to_redacted_file(self) -> None:
        path = diagnostics.configure_diagnostics(self.config, interactive=True)
        self.assertTrue(path.is_file())
        secret = "sk-1234567890abcdef1234567890"
        with mock.patch.dict(os.environ, {"EMBER_TEST_SECRET": "hunter2hunter2"}):
            logging.getLogger("my_agent.test").info("key=%s other=hunter2hunter2", secret)
            logging.getLogger("httpx").warning("connect failed token=%s", secret)
        for handler in logging.getLogger().handlers:
            handler.flush()
        text = path.read_text(encoding="utf-8")
        self.assertNotIn(secret, text)
        self.assertNotIn("hunter2hunter2", text)
        self.assertIn("REDACTED", text)
        # HTTPX/httpcore loggers write to the file handler, not the terminal.
        httpx_logger = logging.getLogger("httpx")
        self.assertFalse(httpx_logger.propagate)
        self.assertTrue(any(isinstance(h, logging.FileHandler)
                            for h in httpx_logger.handlers))
        root = logging.getLogger()
        self.assertTrue(all(isinstance(h, logging.FileHandler)
                            for h in root.handlers))
        lines = diagnostics.read_recent_logs(path, limit=10)
        self.assertTrue(any("connect failed" in line for line in lines))
        self.assertTrue(all(secret not in line for line in lines))

    def test_log_rotates_instead_of_growing_forever(self) -> None:
        self.config.log_max_bytes = 10_000
        self.config.log_backups = 2
        path = diagnostics.configure_diagnostics(self.config, interactive=True)
        logger = logging.getLogger("my_agent.rotate")
        for index in range(200):
            logger.info("line %03d %s", index, "x" * 120)
        for handler in logging.getLogger().handlers:
            handler.flush()
        self.assertTrue(path.is_file())
        self.assertTrue((path.parent / "ember.log.1").exists())

    def test_stdio_guard_diverts_background_threads_only(self) -> None:
        real_stdout = io.StringIO()
        real_stderr = io.StringIO()
        sink: list[tuple[str, str]] = []
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = real_stdout, real_stderr  # type: ignore[assignment]
        try:
            guard = diagnostics.StdioGuard(
                sink=lambda line, label: sink.append((label, line)),
                app_thread_id=threading.get_ident()).install()
            try:
                print("renderer line")
                sys.stdout.flush()  # type: ignore[union-attr]

                def background():
                    print("background junk")
                    print("more junk", file=sys.stderr)

                thread = threading.Thread(target=background)
                thread.start()
                thread.join(timeout=5)
                sys.stdout.flush()  # type: ignore[union-attr]
                sys.stderr.flush()  # type: ignore[union-attr]
            finally:
                guard.restore()
        finally:
            sys.stdout, sys.stderr = old_out, old_err
        self.assertIn("renderer line", real_stdout.getvalue())
        self.assertNotIn("background junk", real_stdout.getvalue())
        self.assertEqual({label for label, _ in sink}, {"stdout", "stderr"})
        self.assertTrue(any("background junk" in line for _, line in sink))

    def test_log_cursor_survives_rotation_and_truncation(self) -> None:
        log = self.root / "ember.log"
        log.write_text("a\nb\nc\n")
        cursor = diagnostics.log_cursor(log)
        with log.open("a") as stream:
            stream.write("d\ne\n")
        count, _ = diagnostics.count_new_log_lines(log, cursor)
        self.assertEqual(count, 2)
        # Rotation: old file renamed away, fresh file created.
        log.rename(self.root / "ember.log.1")
        log.write_text("x\n")
        with log.open("a") as stream:
            stream.write("y\n")
        count, cursor = diagnostics.count_new_log_lines(log, cursor)
        self.assertEqual(count, 2)
        # Truncation: size shrinks below the recorded offset.
        log.write_text("only\n")
        count, _ = diagnostics.count_new_log_lines(log, cursor)
        self.assertEqual(count, 1)

    def test_read_recent_logs_missing_file_is_empty(self) -> None:
        self.assertEqual(
            diagnostics.read_recent_logs(self.root / "nope.log"), [])

    def test_platform_shell_helpers_are_portable(self) -> None:
        # Windows uses COMSPEC + /c; POSIX uses sh + -c. Callers must never
        # assume one layout (smoke check that the abstraction resolves).
        from my_agent.sandbox import IS_WINDOWS, command_shell, shell_flag

        self.assertIsInstance(command_shell(), str)
        self.assertEqual(shell_flag(), "/c" if IS_WINDOWS else "-c")


if __name__ == "__main__":
    unittest.main()
