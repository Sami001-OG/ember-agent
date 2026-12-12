"""Platform-selection regressions that do not require Windows hosts."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from my_agent.sandbox import Capabilities, command_shell, shell_flag, wrap
from my_agent.safety import limited_shell_command


class CrossPlatformTests(unittest.TestCase):
    def test_windows_shell_and_limit_selection(self) -> None:
        with mock.patch("my_agent.sandbox.IS_WINDOWS", True), \
                mock.patch("my_agent.sandbox.detect",
                           return_value=Capabilities("", "", "", "limits")), \
                mock.patch.dict(os.environ, {"COMSPEC": "C:\\Windows\\cmd.exe"}):
            self.assertEqual(command_shell(), "C:\\Windows\\cmd.exe")
            self.assertEqual(shell_flag(), "/c")
            argv, mode = wrap("echo hi", os.getcwd())
        self.assertEqual(mode, "limits")
        self.assertEqual(argv[1], "/c")
        with mock.patch("my_agent.safety.IS_WINDOWS", True):
            self.assertEqual(limited_shell_command("echo hi"), "echo hi")

    def test_managed_process_round_trip_on_current_platform(self) -> None:
        from my_agent.tools.processes import ProcessManager

        with tempfile.TemporaryDirectory() as tmp:
            manager = ProcessManager(__import__("pathlib").Path(tmp))
            try:
                job = manager.start(f'"{sys.executable}" -c "print(42)"')
                self.assertEqual(manager.wait(job.id, timeout=15)["returncode"], 0)
                self.assertIn("42", manager.log(job.id, 1000))
            finally:
                manager.close()

    def test_windows_process_tree_uses_taskkill(self) -> None:
        from my_agent.tools.processes import terminate_group

        process = SimpleNamespace(pid=4321, wait=lambda timeout=0: 0,
                                  kill=lambda: None)
        with mock.patch("my_agent.tools.processes.IS_WINDOWS", True), \
                mock.patch("my_agent.tools.processes.subprocess.run") as run:
            run.return_value = SimpleNamespace(returncode=0)
            terminate_group(process)
        command = run.call_args.args[0]
        self.assertEqual(command[:2], ["taskkill", "/PID"])
        self.assertIn("/T", command)
        self.assertIn("/F", command)

    def test_windows_taskkill_failure_falls_back_to_kill(self) -> None:
        from my_agent.tools.processes import terminate_group

        for outcome in (FileNotFoundError("taskkill"),
                        SimpleNamespace(returncode=128)):
            killed = []
            process = SimpleNamespace(pid=99, wait=lambda timeout=0: 0,
                                      kill=lambda: killed.append(True))
            with mock.patch("my_agent.tools.processes.IS_WINDOWS", True), \
                    mock.patch("my_agent.tools.processes.subprocess.run",
                               side_effect=(outcome if isinstance(outcome, Exception)
                                            else None),
                               return_value=(None if isinstance(outcome, Exception)
                                             else outcome)):
                terminate_group(process)
            self.assertEqual(killed, [True])

    @unittest.skipUnless(os.name == "nt", "requires native Windows")
    def test_native_windows_process_tree_is_terminated(self) -> None:
        import subprocess
        import time
        from my_agent.tools.processes import terminate_group

        process = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            start_new_session=True)
        try:
            time.sleep(0.5)
            terminate_group(process, grace=0.5)
            self.assertIsNotNone(process.poll())
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)

    @unittest.skipUnless(os.name == "nt", "requires native Windows")
    def test_native_windows_shell_runs_and_captures_output(self) -> None:
        from pathlib import Path
        from my_agent.tools.processes import run_foreground

        result = run_foreground("echo native-windows-ok", Path.cwd(), 15,
                                shell=True)
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("native-windows-ok", result["stdout"])

    def test_windows_taskkill_success_does_not_double_kill(self) -> None:
        from my_agent.tools.processes import terminate_group

        killed = []
        process = SimpleNamespace(pid=99, wait=lambda timeout=0: 0,
                                  kill=lambda: killed.append(True))
        with mock.patch("my_agent.tools.processes.IS_WINDOWS", True), \
                mock.patch("my_agent.tools.processes.subprocess.run",
                           return_value=SimpleNamespace(returncode=0)):
            terminate_group(process)
        self.assertEqual(killed, [])


if __name__ == "__main__":
    unittest.main()
