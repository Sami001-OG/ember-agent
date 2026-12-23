"""Desktop CI: install the checked-out release with real Git, pip and launchers."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib


ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/Sami001-OG/ember-agent.git"


def main():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    tag = f"v{version}"
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        work = root / "workspace"
        work.mkdir()
        origin = root / "origin"
        subprocess.run(["git", "clone", "--quiet", "--no-checkout", str(ROOT), str(origin)],
                       check=True)
        subprocess.run(["git", "-C", str(origin), "tag", "-f", tag, "HEAD"], check=True)
        home = root / "test home"
        home.mkdir()
        install = home / "install"
        bin_dir = home / "bin"
        env = dict(os.environ, HOME=str(home), EMBER_INSTALL_DIR=str(install),
                   EMBER_BIN_DIR=str(bin_dir), GIT_CONFIG_COUNT="1",
                   GIT_CONFIG_KEY_0=f"url.{origin.as_uri()}.insteadOf",
                   GIT_CONFIG_VALUE_0=REPO, COLUMNS="500", NO_COLOR="1",
                   EMBER_OFFLINE="1", MODEL_AUTO_FETCH="0")
        for key in ("MAX_STEPS", "PYTHON_DOTENV_DISABLED", "EMBER_REPO_URL",
                    "EMBER_PROJECT_ROOT", "AGENT_WORKDIR", "PYTHONPATH"):
            env.pop(key, None)
        windows = os.name == "nt"
        base_script = (ROOT / ("install.ps1" if windows else "install.sh")).read_text()
        launcher = bin_dir / ("ember.cmd" if windows else "ember")

        def run_installer(fallback: bool) -> None:
            script = base_script
            if fallback:
                archive = root / ("source.zip" if windows else "source.tar.gz")
                subprocess.run(["git", "archive", "--prefix=release/", "-o", str(archive),
                                "HEAD"], cwd=ROOT, check=True)
                env["TEST_ARCHIVE"] = str(archive)
            if windows:
                prefix = ""
                if fallback:
                    prefix = """
function git { throw "Simulated clone failure" }
function Invoke-WebRequest($Uri, $OutFile, [switch]$UseBasicParsing) {
    if ($Uri -ne "https://github.com/Sami001-OG/ember-agent/archive/refs/tags/$env:TEST_TAG.zip") {
        throw "Unexpected release URL"
    }
    Copy-Item -LiteralPath $env:TEST_ARCHIVE -Destination $OutFile
}
"""
                env["TEST_TAG"] = tag
                cmd = ["pwsh", "-NoProfile", "-Command",
                       "$ErrorActionPreference='Stop'; " + prefix +
                       "Invoke-Expression ([Console]::In.ReadToEnd())"]
            else:
                cmd = ["bash"]
                if fallback:
                    script = f'''
git() {{ return 1; }}
curl() {{
  [[ "$2" == "https://github.com/Sami001-OG/ember-agent/archive/refs/tags/{tag}.tar.gz" ]] || exit 1
  cp "$TEST_ARCHIVE" "$4"
}}
''' + script
            subprocess.run(cmd, cwd=work, env=env, input=script, text=True, check=True)

        for fallback in (False, True):
            run_installer(fallback)
            if not fallback:
                assert (install / ".env").is_file()
                (install / ".env").write_text("MAX_STEPS=137\n")
            runtime = env.copy()
            runtime.pop("EMBER_INSTALL_DIR")
            result = subprocess.check_output([str(launcher), "config"], env=runtime, cwd=work,
                                             text=True)
            config = json.loads(result)
            assert config["max_steps"] == 137
            assert Path(config["workdir"]).resolve() == work
            assert (install / ".env").read_text() == "MAX_STEPS=137\n"
            print(f"Verified {tag} (archive fallback: {fallback})")

        # Simulate an interrupted venv creation: python exists but pip is missing.
        # The installer must detect the incomplete env, recreate only the managed
        # venv, and preserve the existing marker/launcher/config on retry.
        shutil.rmtree(install / ".venv")
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(install / ".venv")],
                       check=True)
        sentinel = install / ".venv" / "sentinel.txt"
        sentinel.write_text("preserve me\n")
        venv_python = install / ".venv" / ("Scripts/python.exe" if windows else "bin/python")
        probe = subprocess.run([str(venv_python), "-m", "pip", "--version"],
                               capture_output=True, text=True)
        assert probe.returncode != 0, "expected a venv without pip"
        run_installer(False)
        assert sentinel.read_text() == "preserve me\n", "in-place repair lost sentinel file"
        runtime = env.copy()
        runtime.pop("EMBER_INSTALL_DIR")
        result = subprocess.check_output([str(launcher), "config"], env=runtime, cwd=work,
                                         text=True)
        config = json.loads(result)
        assert config["max_steps"] == 137
        assert (install / ".env").read_text() == "MAX_STEPS=137\n"
        assert (install / ".ember-install").is_file()
        assert not (install / ".ember-install.partial").exists()
        assert subprocess.run([str(venv_python), "-m", "pip", "--version"],
                              capture_output=True).returncode == 0
        print(f"Recovered incomplete venv {tag} (pip missing)")


if __name__ == "__main__":
    main()
