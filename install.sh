#!/usr/bin/env bash
# Ember one-command installer (Linux, macOS, Termux).
#
#   curl -fsSL https://raw.githubusercontent.com/Sami001-OG/ember-agent/main/install.sh | bash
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
ARCHIVE_URL="https://github.com/Sami001-OG/ember-agent/archive/refs/heads/main.tar.gz"
INSTALL_DIR="${EMBER_INSTALL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/ember-agent}"
BIN_DIR="${EMBER_BIN_DIR:-$HOME/.local/bin}"
VENV="$INSTALL_DIR/.venv"

log() { printf '[ember] %s\n' "$*"; }
die() { printf '[ember] ERROR: %s\n' "$*" >&2; exit 1; }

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
TMP_DIR=""
cleanup() { if [ -n "$TMP_DIR" ]; then rm -rf "$TMP_DIR"; fi; }
trap cleanup EXIT

download_tarball() { # $1 = destination dir (contents replaced, .env preserved)
  local dest="$1"
  TMP_DIR="$(mktemp -d)"
  local archive="$TMP_DIR/ember.tar.gz"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$ARCHIVE_URL" -o "$archive"
  elif command -v wget >/dev/null 2>&1; then
    wget -q "$ARCHIVE_URL" -O "$archive"
  else
    die "git, curl and wget are all missing. Install git (e.g. pkg install git / brew install git / sudo apt install git), then re-run."
  fi
  mkdir -p "$dest" "$TMP_DIR/src"
  tar -xzf "$archive" -C "$TMP_DIR/src" --strip-components=1
  (cd "$TMP_DIR/src" && tar cf - --exclude='./.env' .) | (cd "$dest" && tar xf -)
  rm -rf "$TMP_DIR"; TMP_DIR=""
}

mkdir -p "$(dirname "$INSTALL_DIR")"
if [ -d "$INSTALL_DIR/.git" ]; then
  command -v git >/dev/null 2>&1 || die "git is required to update an existing installation. Install git, then re-run."
  log "Updating existing Ember installation in $INSTALL_DIR ..."
  git -C "$INSTALL_DIR" pull --ff-only --quiet
elif [ -f "$INSTALL_DIR/pyproject.toml" ]; then
  log "Refreshing existing Ember installation in $INSTALL_DIR ..."
  [ "$REPO_URL" = "$DEFAULT_REPO_URL" ] || die "A custom EMBER_REPO_URL needs git to update. Install git, then re-run."
  download_tarball "$INSTALL_DIR"
elif [ -e "$INSTALL_DIR" ] && [ -n "$(ls -A "$INSTALL_DIR" 2>/dev/null)" ]; then
  die "$INSTALL_DIR already exists and is not an Ember installation. Choose another folder with EMBER_INSTALL_DIR=<path>."
elif command -v git >/dev/null 2>&1; then
  log "Downloading Ember from $REPO_URL ..."
  git clone --depth 1 --quiet "$REPO_URL" "$INSTALL_DIR"
elif [ "$REPO_URL" = "$DEFAULT_REPO_URL" ]; then
  log "Downloading Ember archive ..."
  mkdir -p "$INSTALL_DIR"
  download_tarball "$INSTALL_DIR"
else
  die "git is required for a custom EMBER_REPO_URL. Install git, then re-run."
fi

# ------------------------------------------------------------------- venv ---
if [ ! -x "$VENV/bin/python" ]; then
  log "Creating virtual environment ..."
  "${PY_CMD[@]}" -m venv "$VENV"
fi
log "Installing Ember (this can take a minute) ..."
"$VENV/bin/python" -m pip install --quiet --upgrade pip
"$VENV/bin/python" -m pip install --quiet "$INSTALL_DIR"

if [ ! -f "$INSTALL_DIR/.env" ] && [ -f "$INSTALL_DIR/.env.example" ]; then
  cp "$INSTALL_DIR/.env.example" "$INSTALL_DIR/.env"
  log "Created $INSTALL_DIR/.env from .env.example (add your API key there, or run: ember connect)"
fi

# --------------------------------------------------------------- launcher ---
mkdir -p "$BIN_DIR"
cat > "$BIN_DIR/ember" <<EOF
#!/bin/sh
# Ember launcher, created by install.sh - do not edit by hand.
if [ -x "$VENV/bin/ember" ]; then
  exec "$VENV/bin/ember" "\$@"
fi
exec "$VENV/bin/python" -m my_agent.main "\$@"
EOF
chmod +x "$BIN_DIR/ember"

# ------------------------------------------------------------------- PATH ---
path_line='export PATH="'"$BIN_DIR"':$PATH" # ember-agent'
add_path_line() { # $1 = rc file
  grep -q '# ember-agent' "$1" 2>/dev/null || printf '%s\n' "$path_line" >> "$1"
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
"$BIN_DIR/ember" --version >/dev/null 2>&1 \
  || die "Installation finished but '$BIN_DIR/ember --version' failed. Check the output above and pip install logs."
log "Installed Ember $($BIN_DIR/ember --version 2>/dev/null | head -n1)"
log ""
log "Next steps:"
log "  1. Open a new terminal (or run: export PATH=\"$BIN_DIR:\$PATH\")"
log "  2. ember doctor            # check your setup"
log "  3. ember connect           # add your provider API key"
log "  4. cd <your-project> && ember"
