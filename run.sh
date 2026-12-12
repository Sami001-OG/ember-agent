#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

# A normal POSIX venv and a normal Windows venv use different layouts. Git
# Bash on Windows can run the Windows interpreter, so check both.
if [ -x .venv/bin/python ]; then
  exec .venv/bin/python -m my_agent.main "$@"
fi
if [ -x .venv/Scripts/python.exe ]; then
  exec .venv/Scripts/python.exe -m my_agent.main "$@"
fi

if [ "${OS:-}" = "Windows_NT" ] && command -v py >/dev/null 2>&1; then
  exec py -3 -m my_agent.main "$@"
fi
if command -v python3 >/dev/null 2>&1; then
  exec python3 -m my_agent.main "$@"
fi
if command -v python >/dev/null 2>&1; then
  exec python -m my_agent.main "$@"
fi
if command -v py >/dev/null 2>&1; then
  exec py -3 -m my_agent.main "$@"
fi

echo "Ember requires Python 3.11 or newer." >&2
echo "Install it from https://www.python.org/downloads/ and reopen this terminal." >&2
exit 1
