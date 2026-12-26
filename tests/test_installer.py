"""One-command installer checks: static guarantees + sandboxed stub run (offline)."""

from __future__ import annotations

import os
import re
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
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
TAG = f"v{VERSION}"

STUB = r'''
import os, shutil, sys

name = os.path.basename(sys.argv[0])
args = sys.argv[1:]

if name == "ember":
    if "--root" in args:
        print(os.environ.get("EMBER_INSTALL_DIR", "missing"))
    else:
        print("Ember __VERSION__ (stub)")
    raise SystemExit(0)
if name == "git":
    if args and args[0] == "clone":
        fixture, dest = os.environ["EMBER_FIXTURE"], args[-1]
        if os.getenv("FAIL_CLONE"):
            os.makedirs(dest)
            open(os.path.join(dest, "partial"), "w").close()
            raise SystemExit(128)
        assert args[args.index("--branch")+1] == "__TAG__"
        shutil.copytree(fixture, dest)
        os.makedirs(os.path.join(dest, ".git"), exist_ok=True)
    raise SystemExit(0)
if name == "curl":
    assert "https://github.com/Sami001-OG/ember-agent/archive/refs/tags/__TAG__.tar.gz" in args
    open(os.path.join(os.environ["HOME"], "archive-used"), "w").close()
    shutil.copyfile(os.environ["ARCHIVE"], args[args.index("-o")+1])
    raise SystemExit(0)
# python3 / python stub
in_venv = ".venv" in os.path.abspath(sys.argv[0]).split(os.sep)
if args == ["--version"]:
    print("Python 3.11.9")
elif args and args[0] == "-c":
    raise SystemExit(0)  # version_info probe passes
elif args[:2] == ["-m", "venv"]:
    venv_dir = args[2]
    bindir = os.path.join(venv_dir, "bin")
    if os.getenv("FAIL_VENV"):
        os.makedirs(bindir, exist_ok=True)
        print("The virtual environment was not created successfully because ensurepip is not available.", file=sys.stderr)
        raise SystemExit(1)
    os.makedirs(bindir, exist_ok=True)
    src = os.path.abspath(__file__)
    for tool in ("python", "pip", "ember"):
        dst = os.path.join(bindir, tool)
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o755)
    with open(os.path.join(venv_dir, "pyvenv.cfg"), "w") as fh:
        fh.write("home = stub\n")
elif args[:2] == ["-m", "pip"]:
    if not in_venv:
        open(os.path.join(os.environ["HOME"], "host-pip-used"), "w").close()
        print("host pip must not be used", file=sys.stderr)
        raise SystemExit(1)
    if "--version" in args:
        print("pip 24.0 (stub)")
        raise SystemExit(0)
    if os.getenv("FAIL_PIP"):
        print("simulated pip failure", file=sys.stderr)
        raise SystemExit(1)
    assert os.path.isfile(os.path.join(args[-1], "my_agent", "main.py"))
    assert not os.path.exists(os.path.join(args[-1], "partial"))
    raise SystemExit(0)
else:
    raise SystemExit(0)
'''


def _write_stub(directory: Path, name: str) -> Path:
    path = directory / name
    stub = STUB.replace("__VERSION__", VERSION).replace("__TAG__", TAG)
    path.write_text(f"#!{sys.executable}\n" + stub, encoding="utf-8")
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
        self.assertIn("pyvenv.cfg", text)
        self.assertIn("venv_ok", text)
        self.assertIn("repairing in place", text)
        self.assertLess(text.index('if [ -L "$VENV" ]'), text.index("if ! venv_ok"))
        self.assertNotRegex(text, r"-m\s+venv[^\n]*--clear")
        self.assertNotIn('rm -rf -- "$VENV"', text)
        self.assertIn(".ember-install.partial", text)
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
        self.assertIn("pyvenv.cfg", text)
        self.assertIn("Test-VenvReady", text)
        self.assertIn("repairing in place", text)
        self.assertIn("ReparsePoint", text)
        self.assertLess(text.index("ReparsePoint"), text.index("if (-not (Test-VenvReady))"))
        self.assertNotRegex(text, r'"-m",\s*"venv"[^\n]*--clear')
        self.assertNotIn("Remove-Item -LiteralPath $Venv", text)
        self.assertIn(".ember-install.partial", text)
        self.assertNotRegex(text, r"(?i)runas|start-process.*verb|require.*admin")

    def test_posix_installer_syntax(self) -> None:
        if not shutil.which("bash"):
            self.skipTest("bash unavailable")
        result = subprocess.run(["bash", "-n", str(ROOT / "install.sh")],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_both_installers_and_docs_pin_the_package_release(self):
        version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
        tag = f"v{version}"
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        posix = (ROOT / "install.sh").read_text(encoding="utf-8")
        windows = (ROOT / "install.ps1").read_text(encoding="utf-8")
        for script in ("install.sh", "install.ps1"):
            url = f"raw.githubusercontent.com/Sami001-OG/ember-agent/{tag}/{script}"
            text = (ROOT / script).read_text(encoding="utf-8")
            self.assertIn(url, text)
            self.assertIn(url, readme)
            self.assertIn("archive/refs/tags/", text)
            self.assertNotIn("refs/heads/main", text)
            self.assertNotIn("git pull", text)
            self.assertIn("EMBER_INSTALL_DIR=", text)
        # The tag, archive URL and clone branch must all resolve to v{version},
        # not merely to some valid-looking tag.
        self.assertEqual(re.findall(r"(?m)^TAG=(.+)$", posix), [tag])
        self.assertIn(
            'ARCHIVE_URL="https://github.com/Sami001-OG/ember-agent/archive/refs/tags/$TAG.tar.gz"',
            posix)
        self.assertEqual(re.findall(r"--branch\s+(\S+)", posix), ['"$TAG"'])
        self.assertEqual(re.findall(r"--match\s+(\S+)", posix), ['"$TAG"'])
        self.assertIn("--branch", posix)
        self.assertIn('--branch "$TAG" -- "$REPO_URL" "$SOURCE"', posix)
        self.assertIn('describe --tags --exact-match --match "$TAG" HEAD', posix)
        self.assertEqual(re.findall(r'(?m)^\$Tag\s*=\s*"([^"]+)"$', windows), [tag])
        self.assertIn(
            '$ArchiveUrl = "https://github.com/Sami001-OG/ember-agent/archive/refs/tags/$Tag.zip"',
            windows)
        self.assertIn("--branch $Tag -- $RepoUrl $source", windows)
        self.assertIn("describe --tags --exact-match --match $Tag HEAD", windows)
        self.assertIn("EMBER_INSTALL_DIR=$cmdDir", windows)
        self.assertEqual(
            set(re.findall(r"raw\.githubusercontent\.com/Sami001-OG/ember-agent/(v[^/]+)/", readme)),
            {tag})
        wheels = set(re.findall(r"ember_agent-([0-9][^-]*)-py3-none-any\.whl", readme))
        self.assertLessEqual(wheels, {version})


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
            self.assertIn(f"Ember {VERSION} (stub)", version.stdout)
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
                out.add(fixture, arcname=f"ember-agent-{VERSION}")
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

    def _sandbox(self, base: Path):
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
        return home, install_dir, bin_dir, env

    def _write_incomplete_venv(self, install_dir: Path) -> Path:
        venv = install_dir / ".venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "pyvenv.cfg").write_text("home = /nonexistent\n")
        (venv / "sentinel.txt").write_text("keep-me\n")
        python = venv / "bin" / "python"
        python.write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            "if sys.argv[1:3] == ['-m', 'pip']:\n"
            "    print('No module named pip', file=sys.stderr)\n"
            "    raise SystemExit(1)\n"
            "raise SystemExit(0)\n"
        )
        python.chmod(python.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return venv

    def test_recovers_from_incomplete_venv_and_preserves_config(self) -> None:
        if not shutil.which("bash"):
            self.skipTest("bash unavailable")
        cases = (
            ("legacy-marker", True, False, False),
            ("interrupted-new-install", False, True, False),
            ("legacy-unmarked-checkout", False, False, True),
        )
        for name, final_marker, partial_marker, legacy_main in cases:
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                home, install_dir, bin_dir, env = self._sandbox(base)
                install_dir.mkdir()
                if final_marker:
                    (install_dir / ".ember-install").touch()
                if partial_marker:
                    (install_dir / ".ember-install.partial").touch()
                if legacy_main:
                    (install_dir / "my_agent").mkdir()
                    (install_dir / "my_agent" / "main.py").write_text("# legacy checkout\n")
                (install_dir / ".env").write_text("PERSONALITY=custom\n")
                venv = self._write_incomplete_venv(install_dir)
                run = subprocess.run(
                    ["bash", str(ROOT / "install.sh")], env=env, cwd=base,
                    capture_output=True, text=True, timeout=60)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertIn("incomplete; repairing in place", run.stdout)
                self.assertEqual((venv / "sentinel.txt").read_text(), "keep-me\n")
                self.assertTrue((venv / "bin" / "pip").is_file())
                self.assertTrue((install_dir / ".ember-install").is_file())
                self.assertFalse((install_dir / ".ember-install.partial").exists())
                self.assertEqual((install_dir / ".env").read_text(), "PERSONALITY=custom\n")
                if legacy_main:
                    self.assertEqual((install_dir / "my_agent" / "main.py").read_text(),
                                     "# legacy checkout\n")
                self.assertFalse((home / "host-pip-used").exists())
                self.assertTrue((bin_dir / "ember").is_file())

    def test_failed_repair_preserves_sentinel_and_successful_retry(self) -> None:
        if not shutil.which("bash"):
            self.skipTest("bash unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            home, install_dir, bin_dir, env = self._sandbox(base)
            install_dir.mkdir()
            (install_dir / "my_agent").mkdir()
            (install_dir / "my_agent" / "main.py").write_text("# legacy checkout\n")
            venv = self._write_incomplete_venv(install_dir)
            env["FAIL_VENV"] = "1"
            first = subprocess.run(
                ["bash", str(ROOT / "install.sh")], env=env, cwd=base,
                capture_output=True, text=True, timeout=60)
            self.assertNotEqual(first.returncode, 0)
            self.assertIn("venv/ensurepip", first.stderr)
            self.assertIn("left in place", first.stderr)
            self.assertEqual((venv / "sentinel.txt").read_text(), "keep-me\n")
            self.assertTrue((venv / "bin" / "python").exists())
            self.assertFalse((install_dir / ".ember-install").exists())
            self.assertTrue((install_dir / ".ember-install.partial").exists())
            self.assertFalse((bin_dir / "ember").exists())
            self.assertFalse((home / "host-pip-used").exists())
            env.pop("FAIL_VENV")
            second = subprocess.run(
                ["bash", str(ROOT / "install.sh")], env=env, cwd=base,
                capture_output=True, text=True, timeout=60)
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertIn("incomplete; repairing in place", second.stdout)
            self.assertEqual((venv / "sentinel.txt").read_text(), "keep-me\n")
            self.assertTrue((venv / "bin" / "pip").is_file())
            self.assertTrue((install_dir / ".ember-install").is_file())
            self.assertFalse((install_dir / ".ember-install.partial").exists())
            self.assertTrue((install_dir / "my_agent" / "main.py").is_file())
            self.assertTrue((bin_dir / "ember").is_file())
            self.assertFalse((home / "host-pip-used").exists())

    def test_pip_failure_leaves_recoverable_state_and_marker_only_after_success(self) -> None:
        if not shutil.which("bash"):
            self.skipTest("bash unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            home, install_dir, bin_dir, env = self._sandbox(base)
            env["FAIL_PIP"] = "1"
            first = subprocess.run(
                ["bash", str(ROOT / "install.sh")], env=env, cwd=base,
                capture_output=True, text=True, timeout=60)
            self.assertNotEqual(first.returncode, 0)
            self.assertFalse((install_dir / ".ember-install").exists())
            self.assertTrue((install_dir / ".ember-install.partial").exists())
            self.assertFalse((bin_dir / "ember").exists())
            env.pop("FAIL_PIP")
            second = subprocess.run(
                ["bash", str(ROOT / "install.sh")], env=env, cwd=base,
                capture_output=True, text=True, timeout=60)
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertNotIn("incomplete; repairing in place", second.stdout)
            self.assertTrue((install_dir / ".ember-install").is_file())
            self.assertFalse((install_dir / ".ember-install.partial").exists())
            self.assertTrue((bin_dir / "ember").is_file())
            self.assertTrue((install_dir / ".env").is_file())
            self.assertFalse((home / "host-pip-used").exists())

    def test_unrelated_directory_is_not_modified(self) -> None:
        if not shutil.which("bash"):
            self.skipTest("bash unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            home, install_dir, bin_dir, env = self._sandbox(base)
            install_dir.mkdir()
            (install_dir / "notes.txt").write_text("keep me\n")
            venv = self._write_incomplete_venv(install_dir)
            run = subprocess.run(
                ["bash", str(ROOT / "install.sh")], env=env, cwd=base,
                capture_output=True, text=True, timeout=60)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("not an Ember installation", run.stderr)
            self.assertEqual((install_dir / "notes.txt").read_text(), "keep me\n")
            self.assertEqual((venv / "sentinel.txt").read_text(), "keep-me\n")
            self.assertFalse((install_dir / ".ember-install").exists())
            self.assertFalse((install_dir / ".ember-install.partial").exists())
            self.assertFalse((bin_dir / "ember").exists())
            self.assertFalse((home / "host-pip-used").exists())

    def test_unrecognized_venv_directory_is_preserved(self) -> None:
        if not shutil.which("bash"):
            self.skipTest("bash unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            home, install_dir, bin_dir, env = self._sandbox(base)
            install_dir.mkdir()
            (install_dir / ".ember-install").touch()
            venv = install_dir / ".venv"
            venv.mkdir()
            (venv / "sentinel.txt").write_text("do not touch\n")
            run = subprocess.run(
                ["bash", str(ROOT / "install.sh")], env=env, cwd=base,
                capture_output=True, text=True, timeout=60)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("not a recognizable virtual environment", run.stderr)
            self.assertIn("refusing to modify", run.stderr)
            self.assertEqual((venv / "sentinel.txt").read_text(), "do not touch\n")
            self.assertTrue(venv.is_dir())
            self.assertFalse((bin_dir / "ember").exists())
            self.assertFalse((home / "host-pip-used").exists())

    def test_linked_ready_venv_is_not_invoked(self) -> None:
        if not shutil.which("bash"):
            self.skipTest("bash unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            home, install_dir, bin_dir, env = self._sandbox(base)
            install_dir.mkdir()
            (install_dir / ".ember-install").touch()
            external = base / "external ready venv"
            (external / "bin").mkdir(parents=True)
            (external / "pyvenv.cfg").write_text("home = /nonexistent\n")
            (external / "sentinel.txt").write_text("ready keep\n")
            invoked = base / "linked-python-invoked"
            python = external / "bin" / "python"
            python.write_text(
                f"#!{sys.executable}\n"
                "from pathlib import Path\n"
                f"Path({str(invoked)!r}).write_text('invoked\\n')\n"
                "raise SystemExit(0)\n"
            )
            python.chmod(python.stat().st_mode | stat.S_IXUSR)
            (install_dir / ".venv").symlink_to(external, target_is_directory=True)
            run = subprocess.run(
                ["bash", str(ROOT / "install.sh")], env=env, cwd=base,
                capture_output=True, text=True, timeout=60)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("symlink", run.stderr)
            self.assertIn("refusing to modify or follow", run.stderr)
            self.assertFalse(invoked.exists(), "linked venv python was invoked")
            self.assertTrue((install_dir / ".venv").is_symlink())
            self.assertEqual((external / "sentinel.txt").read_text(), "ready keep\n")
            self.assertFalse((bin_dir / "ember").exists())
            self.assertFalse((home / "host-pip-used").exists())

    def test_linked_venv_is_not_followed_or_modified(self) -> None:
        if not shutil.which("bash"):
            self.skipTest("bash unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            home, install_dir, bin_dir, env = self._sandbox(base)
            install_dir.mkdir()
            (install_dir / ".ember-install").touch()
            external = base / "external venv"
            (external / "bin").mkdir(parents=True)
            (external / "pyvenv.cfg").write_text("home = /nonexistent\n")
            (external / "sentinel.txt").write_text("external keep\n")
            python = external / "bin" / "python"
            python.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "if sys.argv[1:3] == ['-m', 'pip']:\n"
                "    raise SystemExit(1)\n"
                "raise SystemExit(0)\n"
            )
            python.chmod(python.stat().st_mode | stat.S_IXUSR)
            (install_dir / ".venv").symlink_to(external, target_is_directory=True)
            run = subprocess.run(
                ["bash", str(ROOT / "install.sh")], env=env, cwd=base,
                capture_output=True, text=True, timeout=60)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("symlink", run.stderr)
            self.assertIn("refusing to modify or follow", run.stderr)
            self.assertTrue((install_dir / ".venv").is_symlink())
            self.assertEqual((external / "sentinel.txt").read_text(), "external keep\n")
            self.assertTrue((external / "bin" / "python").exists())
            self.assertFalse((bin_dir / "ember").exists())
            self.assertFalse((home / "host-pip-used").exists())


if __name__ == "__main__":
    unittest.main()
