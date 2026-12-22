"""One-command installer checks: static guarantees + sandboxed stub run (offline)."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STUB = r'''
import os, shutil, sys

name = os.path.basename(sys.argv[0])
args = sys.argv[1:]

if name == "ember":
    print("Ember 0.2.0 (stub)")
    raise SystemExit(0)
if name == "git":
    # git clone --depth 1 <url> <dir>  |  git -C <dir> pull ...
    if args and args[0] == "clone":
        fixture, dest = os.environ["EMBER_FIXTURE"], args[-1]
        shutil.copytree(fixture, dest)
        os.makedirs(os.path.join(dest, ".git"), exist_ok=True)
    raise SystemExit(0)
# python3 / python stub
if args == ["--version"]:
    print("Python 3.11.9")
elif args and args[0] == "-c":
    raise SystemExit(0)  # version_info probe passes
elif args[:2] == ["-m", "venv"]:
    bindir = os.path.join(args[2], "bin")
    os.makedirs(bindir, exist_ok=True)
    src = os.path.abspath(__file__)
    for tool in ("python", "pip", "ember"):
        dst = os.path.join(bindir, tool)
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o755)
elif args[:2] == ["-m", "pip"]:
    raise SystemExit(0)
else:
    raise SystemExit(0)
'''


def _write_stub(directory: Path, name: str) -> Path:
    path = directory / name
    path.write_text(f"#!{sys.executable}\n" + STUB, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class InstallerStaticTests(unittest.TestCase):
    def test_posix_installer_has_required_steps_and_no_sudo(self) -> None:
        text = (ROOT / "install.sh").read_text(encoding="utf-8")
        self.assertIn("set -euo pipefail", text)
        self.assertIn("-m venv", text)
        self.assertRegex(text, r"pip install[^\n]*\$INSTALL_DIR")
        self.assertIn("# ember-agent", text)          # PATH marker
        self.assertIn("--version", text)               # verification step
        self.assertIn(".env.example", text)
        # sudo may appear in advice strings, but the script must never run it.
        self.assertNotRegex(text, r"(?m)^[ \t]*sudo\s")
        self.assertNotRegex(text, r"\$\(\s*sudo\b|`\s*sudo\b|[|&;]\s*sudo\s")

    def test_windows_installer_has_required_steps_and_no_admin(self) -> None:
        text = (ROOT / "install.ps1").read_text(encoding="utf-8")
        self.assertIn("ember.cmd", text)
        self.assertIn('"User"', text)                  # per-user PATH
        self.assertIn("Expand-Archive", text)          # no-git fallback
        self.assertIn("--version", text)
        self.assertNotRegex(text, r"(?i)runas|start-process.*verb|require.*admin")

    def test_posix_installer_syntax(self) -> None:
        if not shutil.which("bash"):
            self.skipTest("bash unavailable")
        result = subprocess.run(["bash", "-n", str(ROOT / "install.sh")],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)


class InstallerSandboxTests(unittest.TestCase):
    def test_install_into_sandbox_home_with_stub_toolchain(self) -> None:
        if not shutil.which("bash"):
            self.skipTest("bash unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            home = base / "home"
            fakebin = base / "fakebin"
            fixture = base / "fixture"
            home.mkdir(); fakebin.mkdir(); fixture.mkdir()
            (fixture / "pyproject.toml").write_text("[project]\nname='ember-agent'\n")
            (fixture / ".env.example").write_text("# stub env\nNIM_API_KEY=\n")
            for tool in ("python3", "git"):
                _write_stub(fakebin, tool)
            install_dir = home / "install"
            bin_dir = home / "bin"
            env = {
                "HOME": str(home),
                "SHELL": "/bin/bash",
                "PATH": f"{fakebin}:{os.environ.get('PATH', '')}",
                "EMBER_INSTALL_DIR": str(install_dir),
                "EMBER_BIN_DIR": str(bin_dir),
                "EMBER_FIXTURE": str(fixture),
            }
            run = subprocess.run(
                ["bash", str(ROOT / "install.sh")], env=env, cwd=base,
                capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

            wrapper = bin_dir / "ember"
            self.assertTrue(wrapper.is_file())
            self.assertTrue(wrapper.stat().st_mode & stat.S_IXUSR)
            self.assertIn(str(install_dir / ".venv" / "bin" / "ember"),
                          wrapper.read_text(encoding="utf-8"))
            self.assertEqual((install_dir / ".env").read_text(encoding="utf-8"),
                             "# stub env\nNIM_API_KEY=\n")
            bashrc = (home / ".bashrc").read_text(encoding="utf-8")
            self.assertEqual(bashrc.count("# ember-agent"), 1)
            self.assertIn(f'export PATH="{bin_dir}:$PATH"', bashrc)

            version = subprocess.run([str(wrapper), "--version"],
                                     capture_output=True, text=True, timeout=30)
            self.assertEqual(version.returncode, 0, version.stderr)
            self.assertIn("Ember 0.2.0 (stub)", version.stdout)

            # Re-running updates in place without duplicating the PATH line.
            again = subprocess.run(
                ["bash", str(ROOT / "install.sh")], env=env, cwd=base,
                capture_output=True, text=True, timeout=60)
            self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
            self.assertEqual((home / ".bashrc").read_text(encoding="utf-8").count("# ember-agent"), 1)


if __name__ == "__main__":
    unittest.main()
