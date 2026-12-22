#!/usr/bin/env bash
# Ember one-command installer (Linux, macOS, Termux).
#
#   curl -fsSL https://raw.githubusercontent.com/Sami001-OG/ember-agent/v0.2.1/install.sh | bash
#
# Downloads Ember into a per-user folder, creates an isolated virtual
# environment, installs the package, puts `ember` on your PATH, seeds a
# `.env` from `.env.example`, and verifies the result. No sudo, no prompts.
#
# Overrides:
#   EMBER_REPO_URL     git URL to clone (default: the public ember-agent repo)
#   EMBER_INSTALL_DIR  install folder (default: ${XDG_DATA_HOME:-~/.local/share}/ember-agent)
#   EMBER_BIN_DIR      folder for the `ember` launcher (default: ~/.local/bin)
set -euo pipefail

REPO_URL="${EMBER_REPO_URL:-https://github.com/Sami001-OG/ember-agent.git}"
DEFAULT_REPO_URL="https://github.com/Sami001-OG/ember-agent.git"
TAG=v0.2.1
ARCHIVE_URL="https://github.com/Sami001-OG/ember-agent/archive/refs/tags/$TAG.tar.gz"
INSTALL_DIR="${EMBER_INSTALL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/ember-agent}"
BIN_DIR="${EMBER_BIN_DIR:-$HOME/.local/bin}"
VENV="$INSTALL_DIR/.venv"

log() { printf '[ember] %s\n' "$*"; }
die() { printf '[ember] ERROR: %s\n' "$*" >&2; exit 1; }
umask 077
for dir in "$INSTALL_DIR" "$BIN_DIR"; do
  [[ "$dir" = /* && "$dir" != *$'\n'* ]] || die "Choose absolute installation and launcher paths."
done

# ---------------------------------------------------------------- python ---
PY_CMD=()
python_ok() { "$@" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; }
for candidate in python3 python; do
  if command -v "$candidate" >/dev/null 2>&1 && python_ok "$candidate"; then
    PY_CMD=("$candidate")
    break
  fi
done
if [ ${#PY_CMD[@]} -eq 0 ] && command -v py >/dev/null 2>&1 && python_ok py -3; then
  PY_CMD=(py -3)
fi
if [ ${#PY_CMD[@]} -eq 0 ]; then
  die "Python 3.11 or newer was not found. Install it, then re-run this command:
       Termux:         pkg install python
       macOS:          brew install python   (or https://www.python.org/downloads/)
       Debian/Ubuntu:  sudo apt install python3 python3-venv
       Other Linux:    https://www.python.org/downloads/"
fi
log "Using $("${PY_CMD[@]}" --version 2>/dev/null || echo "${PY_CMD[*]}")"

# ----------------------------------------------------------------- source ---
if [[ -e "$INSTALL_DIR" && ! -f "$INSTALL_DIR/.ember-install" &&
      ! -f "$INSTALL_DIR/my_agent/main.py" && -n "$(ls -A "$INSTALL_DIR")" ]]; then
  die "$INSTALL_DIR is not an Ember installation. Choose another EMBER_INSTALL_DIR."
fi
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
SOURCE="$TMP_DIR/clone"

download_tarball() {
  SOURCE="$TMP_DIR/archive"
  local archive="$TMP_DIR/ember.tar.gz"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$ARCHIVE_URL" -o "$archive"
  elif command -v wget >/dev/null 2>&1; then
    wget -q "$ARCHIVE_URL" -O "$archive"
  else
    die "git, curl and wget are all missing. Install git (e.g. pkg install git / brew install git / sudo apt install git), then re-run."
  fi
  mkdir "$SOURCE"
  tar -xzf "$archive" -C "$SOURCE" --strip-components=1
}

export GIT_TERMINAL_PROMPT=0
if [ "$REPO_URL" = "$DEFAULT_REPO_URL" ]; then
  log "Downloading Ember $TAG ..."
  if ! command -v git >/dev/null 2>&1 ||
     ! git clone --depth 1 --quiet --branch "$TAG" -- "$REPO_URL" "$SOURCE" ||
     ! git -C "$SOURCE" describe --tags --exact-match --match "$TAG" HEAD >/dev/null; then
    log "Git unavailable or clone failed; downloading the $TAG archive ..."
    download_tarball
  fi
else
  git clone --depth 1 --quiet -- "$REPO_URL" "$SOURCE" || die "Custom repository clone failed."
fi
[ -f "$SOURCE/pyproject.toml" ] && [ -f "$SOURCE/my_agent/main.py" ] ||
  die "Downloaded source is missing Ember package files."
mkdir -p "$INSTALL_DIR"
touch "$INSTALL_DIR/.ember-install"

# ------------------------------------------------------------------- venv ---
if [ ! -x "$VENV/bin/python" ]; then
  log "Creating virtual environment ..."
  "${PY_CMD[@]}" -m venv "$VENV"
fi
log "Installing Ember (this can take a minute) ..."
"$VENV/bin/python" -m pip install --quiet "$SOURCE"

if [ ! -e "$INSTALL_DIR/.env" ] && [ ! -L "$INSTALL_DIR/.env" ] && [ -f "$SOURCE/.env.example" ]; then
  cp "$SOURCE/.env.example" "$INSTALL_DIR/.env"
  log "Created $INSTALL_DIR/.env from .env.example (add your API key there, or run: ember connect)"
fi

# --------------------------------------------------------------- launcher ---
mkdir -p "$BIN_DIR"
# Escape literal paths for double-quoted shell strings in the launcher and rc.
escape_path() { printf '%s' "$1" | sed 's/[\\$"`]/\\&/g'; }
install_path=$(escape_path "$INSTALL_DIR")
venv_path=$(escape_path "$VENV")
cat > "$TMP_DIR/ember" <<EOF
#!/bin/sh
# Ember launcher, created by install.sh - do not edit by hand.
export EMBER_INSTALL_DIR="$install_path"
if [ -x "$venv_path/bin/ember" ]; then
  exec "$venv_path/bin/ember" "\$@"
fi
exec "$venv_path/bin/python" -I -m my_agent.main "\$@"
EOF
chmod +x "$TMP_DIR/ember"
version=$(sh "$TMP_DIR/ember" --version) || die "Ember verification failed."
if [ "$REPO_URL" = "$DEFAULT_REPO_URL" ]; then
  [[ "$version " == "Ember ${TAG#v} "* ]] || die "Expected Ember $TAG; check the downloaded package."
fi
mv -f "$TMP_DIR/ember" "$BIN_DIR/ember"

# ------------------------------------------------------------------- PATH ---
path_line='export PATH="'"$(escape_path "$BIN_DIR")"':$PATH" # ember-agent'
add_path_line() { # $1 = rc file
  grep -Fqx "$path_line" "$1" 2>/dev/null || printf '\n%s\n' "$path_line" >> "$1"
}
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *)
    case "$(basename "${SHELL:-}")" in
      zsh) add_path_line "$HOME/.zshrc" ;;
      *)   add_path_line "$HOME/.bashrc" ;;
    esac
    [ -f "$HOME/.profile" ] && add_path_line "$HOME/.profile"
    ;;
esac

# ----------------------------------------------------------------- verify ---
"$BIN_DIR/ember" --version >/dev/null || die "Installed launcher failed verification."
log "Installed $version"
log ""
log "Next steps:"
log "  1. Open a new terminal or run: $path_line"
log "  2. ember doctor            # check your setup"
log "  3. ember connect           # add your provider API key"
log "  4. cd <your-project> && ember"
