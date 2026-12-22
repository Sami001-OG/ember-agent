"""Installed-package `.env` loading via `EMBER_INSTALL_DIR` (subprocess).

Launcher wrappers export ``EMBER_INSTALL_DIR`` as an absolute path. The
installation `.env` must load through python-dotenv after the project
(workspace) `.env` and before the bundled-package fallback, giving
shell > project > installation > fallback precedence, while the
workspace stays the process cwd. The install path is captured from the
real environment before any `.env` loads, only absolute paths are
honoured, and each resolved file is loaded at most once.

Every case runs a fresh interpreter with a cleaned environment (no
ambient user data), a fake copied package tree (so the package-root
fallback `.env` is a controlled fake, never the real one), and fake
project/installation `.env` files inside a temporary directory.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROBE_KEYS = [
    "EMBER_PROBE_SHARED",
    "EMBER_PROBE_PROJECT_VS_INSTALL",
    "EMBER_PROBE_INSTALL_ONLY",
    "EMBER_PROBE_FALLBACK_ONLY",
    "EMBER_PROBE_REDIRECT_CHECK",
    "EMBER_PROBE_ONLY_EVIL",
    "EMBER_PROBE_RELATIVE",
    "EMBER_PROBE_SHELL_SUBST",
    "EMBER_PROBE_TICK",
]

_SNIPPET = """
import json
import os
import my_agent.config as cfg
from my_agent.config import Config

config = Config()
def _resolved(value):
    return str(value) if value is not None else None

print(json.dumps({
    "config_file": cfg.__file__,
    "install_root": _resolved(cfg.INSTALL_ROOT),
    "package_root": str(cfg.PACKAGE_ROOT),
    "project_root": str(cfg.PROJECT_ROOT),
    "workdir": str(config.workdir),
    "personality": config.personality,
    "env": {key: os.getenv(key) for key in __PROBE_KEYS__},
}))
""".replace("__PROBE_KEYS__", repr(PROBE_KEYS))


class InstalledConfigTests(unittest.TestCase):
    def _run(self, tmp: Path, case: str, *, shell_env=None,
             project_env=None, install_env=None, evil_env=None,
             fallback_env=None, relative_install_env=None):
        """Run one isolated interpreter case and return (data, paths).

        ``{install}``/``{workspace}``/``{evil}``/``{pkgroot}``/``{marker}``/
        ``{marker2}`` placeholders in shell values and `.env` contents are
        replaced with this case's absolute temporary paths.
        """
        root = tmp / case
        workspace = root / "workspace"
        install = root / "install"
        evil = root / "evil"
        pkgroot = root / "pkgroot"
        home = root / "home"
        for directory in (workspace, install, evil, home):
            directory.mkdir(parents=True)
        # Copy the whole package (minus caches) so `Config()` can import
        # its usual collaborators, with this temp dir as PACKAGE_ROOT.
        shutil.copytree(
            ROOT / "my_agent", pkgroot / "my_agent",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

        replacements = {
            "{install}": str(install),
            "{workspace}": str(workspace),
            "{evil}": str(evil),
            "{pkgroot}": str(pkgroot),
            "{marker}": str(root / "pwned"),
            "{marker2}": str(root / "pwned2"),
        }

        def sub(text: str) -> str:
            for placeholder, value in replacements.items():
                text = text.replace(placeholder, value)
            return text

        def write_env(path: Path, content) -> None:
            if content is not None:
                path.write_text(sub(content), encoding="utf-8")

        write_env(workspace / ".env", project_env)
        write_env(install / ".env", install_env)
        write_env(evil / ".env", evil_env)
        write_env(pkgroot / ".env", fallback_env)
        if relative_install_env is not None:
            relative = workspace / "relative-install"
            relative.mkdir(parents=True)
            write_env(relative / ".env", relative_install_env)

        if shell_env is None:
            shell_env = {"EMBER_INSTALL_DIR": "{install}"}
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(home),
            "PYTHONPATH": str(pkgroot),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
        env.update({key: sub(value) for key, value in shell_env.items()})

        result = subprocess.run(
            [sys.executable, "-c", _SNIPPET], env=env, cwd=workspace,
            capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        data = json.loads(result.stdout.strip().splitlines()[-1])
        # The copied fake package must be the one imported, never the
        # real repository package (and never its real `.env` fallback).
        self.assertTrue(
            Path(data["config_file"]).resolve().is_relative_to(pkgroot.resolve()),
            data["config_file"])
        paths = types.SimpleNamespace(
            root=root, workspace=workspace, install=install, evil=evil,
            pkgroot=pkgroot)
        return data, paths

    def test_shell_project_install_precedence_and_workspace_stays_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data, paths = self._run(
                Path(tmp), "precedence",
                shell_env={
                    "EMBER_INSTALL_DIR": "{install}",
                    "EMBER_PROBE_SHARED": "shell",
                },
                project_env=(
                    "EMBER_PROBE_SHARED=project\n"
                    "EMBER_PROBE_PROJECT_VS_INSTALL=project\n"
                ),
                install_env=(
                    "EMBER_PROBE_SHARED=install\n"
                    "EMBER_PROBE_PROJECT_VS_INSTALL=install\n"
                    "EMBER_PROBE_INSTALL_ONLY=install\n"
                    "PERSONALITY=install-personality\n"
                ),
                fallback_env=(
                    "EMBER_PROBE_INSTALL_ONLY=fallback\n"
                    "EMBER_PROBE_FALLBACK_ONLY=fallback\n"
                    "PERSONALITY=fallback-personality\n"
                ),
            )
        env = data["env"]
        self.assertEqual(env["EMBER_PROBE_SHARED"], "shell")
        self.assertEqual(env["EMBER_PROBE_PROJECT_VS_INSTALL"], "project")
        self.assertEqual(env["EMBER_PROBE_INSTALL_ONLY"], "install")
        self.assertEqual(env["EMBER_PROBE_FALLBACK_ONLY"], "fallback")
        self.assertEqual(data["personality"], "install-personality")
        # Exporting an install dir must not move the workspace.
        self.assertEqual(Path(data["project_root"]), paths.workspace.resolve())
        self.assertEqual(Path(data["workdir"]), paths.workspace.resolve())
        self.assertEqual(Path(data["package_root"]), paths.pkgroot.resolve())
        self.assertEqual(Path(data["install_root"]), paths.install.resolve())

    def test_install_before_fallback_and_fallback_still_works(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data, _paths = self._run(
                Path(tmp), "install_beats_fallback",
                project_env=None,
                install_env="EMBER_PROBE_INSTALL_ONLY=install\n",
                fallback_env=(
                    "EMBER_PROBE_INSTALL_ONLY=fallback\n"
                    "EMBER_PROBE_FALLBACK_ONLY=fallback\n"
                ),
            )
            self.assertEqual(data["env"]["EMBER_PROBE_INSTALL_ONLY"], "install")
            self.assertEqual(data["env"]["EMBER_PROBE_FALLBACK_ONLY"], "fallback")

            data, _paths = self._run(
                Path(tmp), "fallback_without_install_file",
                project_env=None,
                install_env=None,
                fallback_env="EMBER_PROBE_FALLBACK_ONLY=fallback\n",
            )
            self.assertEqual(data["env"]["EMBER_PROBE_FALLBACK_ONLY"], "fallback")

    def test_project_env_cannot_redirect_install_dir(self) -> None:
        evil_env = (
            "EMBER_PROBE_REDIRECT_CHECK=evil\n"
            "EMBER_PROBE_ONLY_EVIL=evil\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            # Project `.env` points EMBER_INSTALL_DIR at an evil dir; the
            # real (shell-exported) installation must still win.
            data, paths = self._run(
                Path(tmp), "redirect_with_shell_install",
                project_env="EMBER_INSTALL_DIR={evil}\n",
                install_env="EMBER_PROBE_REDIRECT_CHECK=real-install\n",
                evil_env=evil_env,
            )
            self.assertEqual(Path(data["install_root"]), paths.install.resolve())
            self.assertEqual(
                data["env"]["EMBER_PROBE_REDIRECT_CHECK"], "real-install")
            self.assertIsNone(data["env"]["EMBER_PROBE_ONLY_EVIL"])

            # With no shell-exported install dir, a project `.env` must
            # not be able to nominate an installation directory at all.
            data, _paths = self._run(
                Path(tmp), "redirect_without_shell_install",
                shell_env={},
                project_env="EMBER_INSTALL_DIR={evil}\n",
                evil_env=evil_env,
            )
            self.assertIsNone(data["install_root"])
            self.assertIsNone(data["env"]["EMBER_PROBE_ONLY_EVIL"])
            self.assertIsNone(data["env"]["EMBER_PROBE_REDIRECT_CHECK"])

    def test_relative_or_empty_install_dir_is_ignored(self) -> None:
        for case, value in (("relative", "relative-install"), ("empty", "")):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                data, _paths = self._run(
                    Path(tmp), case,
                    shell_env={"EMBER_INSTALL_DIR": value},
                    install_env="EMBER_PROBE_RELATIVE=install\n",
                    relative_install_env=(
                        "EMBER_PROBE_RELATIVE=relative\n"
                        "PERSONALITY=relative-personality\n"
                    ),
                )
                self.assertIsNone(data["install_root"])
                self.assertIsNone(data["env"]["EMBER_PROBE_RELATIVE"])
                self.assertEqual(data["personality"], "")

    def test_install_dir_matching_workspace_loads_project_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data, paths = self._run(
                Path(tmp), "install_is_workspace",
                shell_env={"EMBER_INSTALL_DIR": "{workspace}"},
                project_env=(
                    "EMBER_PROBE_PROJECT_VS_INSTALL=project\n"
                    "PERSONALITY=project-personality\n"
                ),
                fallback_env="PERSONALITY=fallback-personality\n",
            )
        self.assertEqual(Path(data["install_root"]), paths.workspace.resolve())
        self.assertEqual(
            data["env"]["EMBER_PROBE_PROJECT_VS_INSTALL"], "project")
        self.assertEqual(data["personality"], "project-personality")

    def test_python_dotenv_disabled_honored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data, _paths = self._run(
                Path(tmp), "disabled",
                shell_env={
                    "EMBER_INSTALL_DIR": "{install}",
                    "PYTHON_DOTENV_DISABLED": "1",
                },
                project_env=(
                    "EMBER_PROBE_SHARED=project\n"
                    "PERSONALITY=project-personality\n"
                ),
                install_env="EMBER_PROBE_INSTALL_ONLY=install\n",
                fallback_env="EMBER_PROBE_FALLBACK_ONLY=fallback\n",
            )
        for key in (
            "EMBER_PROBE_SHARED",
            "EMBER_PROBE_INSTALL_ONLY",
            "EMBER_PROBE_FALLBACK_ONLY",
        ):
            self.assertIsNone(data["env"][key], key)
        self.assertEqual(data["personality"], "")

    def test_install_env_is_parsed_never_executed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data, paths = self._run(
                Path(tmp), "never_sourced",
                install_env=(
                    "EMBER_PROBE_INSTALL_ONLY=install\n"
                    "EMBER_PROBE_SHELL_SUBST=$(touch {marker})\n"
                    "EMBER_PROBE_TICK=`touch {marker2}`\n"
                ),
            )
            self.assertEqual(data["env"]["EMBER_PROBE_INSTALL_ONLY"], "install")
            self.assertFalse((paths.root / "pwned").exists())
            self.assertFalse((paths.root / "pwned2").exists())


if __name__ == "__main__":
    unittest.main()
