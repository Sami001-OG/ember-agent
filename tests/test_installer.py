"""One-command installer checks: static guarantees + sandboxed stub run (offline)."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STUB = r'''
import os, shutil, sys

name = os.path.basename(sys.argv[0])
args = sys.argv[1:]

if name == "ember":
    if "--root" in args:
        print(os.environ.get("EMBER_INSTALL_DIR", "missing"))
    else:
        print("Ember 0.2.1 (stub)")
    raise SystemExit(0)
if name == "git":
    if args and args[0] == "clone":
        fixture, dest = os.environ["EMBER_FIXTURE"], args[-1]
        if os.getenv("FAIL_CLONE"):
            os.makedirs(dest)
            open(os.path.join(dest, "partial"), "w").close()
            raise SystemExit(128)
        assert args[args.index("--branch")+1] == "v0.2.1"
        shutil.copytree(fixture, dest)
        os.makedirs(os.path.join(dest, ".git"), exist_ok=True)
    raise SystemExit(0)
if name == "curl":
    assert "https://github.com/Sami001-OG/ember-agent/archive/refs/tags/v0.2.1.tar.gz" in args
    open(os.path.join(os.environ["HOME"], "archive-used"), "w").close()
    shutil.copyfile(os.environ["ARCHIVE"], args[args.index("-o")+1])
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
    assert os.path.isfile(os.path.join(args[-1], "my_agent", "main.py"))
    assert not os.path.exists(os.path.join(args[-1], "partial"))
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
        self.assertRegex(text, r"pip install[^\n]*\$SOURCE")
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

    def test_both_installers_and_docs_pin_the_package_release(self):
        version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
        for script in ("install.sh", "install.ps1"):
            url = f"raw.githubusercontent.com/Sami001-OG/ember-agent/v{version}/{script}"
            text = (ROOT / script).read_text()
            self.assertIn(url, text)
            self.assertIn(url, (ROOT / "README.md").read_text(encoding="utf-8"))
            self.assertIn("archive/refs/tags/", text)
            self.assertNotIn("refs/heads/main", text)
            self.assertNotIn("git pull", text)
            self.assertIn("--branch", text)
            self.assertIn("EMBER_INSTALL_DIR=", text)


@unittest.skipIf(os.name == "nt", "POSIX launcher test")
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
            (fixture / "my_agent").mkdir()
            (fixture / "my_agent" / "main.py").touch()
            (fixture / ".env.example").write_text("# stub env\nNIM_API_KEY=\n")
            for tool in ("python3", "git", "curl"):
                _write_stub(fakebin, tool)
            install_dir = home / "install dir"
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
            self.assertIn("Ember 0.2.1 (stub)", version.stdout)
            self.assertEqual(subprocess.check_output(
                [str(wrapper), "--root"], cwd=base, env={"PATH":env["PATH"]},
                text=True, timeout=10).strip(), str(install_dir))
            (install_dir / ".env").write_text("PERSONALITY=user\n")

            # Re-running updates in place without duplicating the PATH line.
            again = subprocess.run(
                ["bash", str(ROOT / "install.sh")], env=env, cwd=base,
                capture_output=True, text=True, timeout=60)
            self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
            self.assertEqual((home / ".bashrc").read_text(encoding="utf-8").count("# ember-agent"), 1)
            self.assertEqual((install_dir / ".env").read_text(), "PERSONALITY=user\n")

            # A partially created clone must not contaminate the archive install.
            archive = base / "fixture.tar.gz"
            with tarfile.open(archive, "w:gz") as out:
                out.add(fixture, arcname="ember-agent-0.2.1")
            env.update(FAIL_CLONE="1", ARCHIVE=str(archive))
            script = (ROOT / "install.sh").read_text()
            fallback = subprocess.run(["bash"], input=script, env=env, cwd=base,
                                      capture_output=True, text=True, timeout=60)
            self.assertEqual(fallback.returncode, 0, fallback.stdout + fallback.stderr)
            self.assertTrue((home / "archive-used").exists())
            self.assertEqual((install_dir / ".env").read_text(), "PERSONALITY=user\n")
            (home / "archive-used").unlink()
            env["EMBER_REPO_URL"] = "https://example.invalid/custom.git"
            custom = subprocess.run(["bash"], input=script, env=env, cwd=base,
                                    capture_output=True, text=True, timeout=60)
            self.assertNotEqual(custom.returncode, 0)
            self.assertFalse((home / "archive-used").exists())
            self.assertEqual((install_dir / ".env").read_text(), "PERSONALITY=user\n")


if __name__ == "__main__":
    unittest.main()
