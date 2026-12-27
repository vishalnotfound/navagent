#!/bin/sh
# Starts NavAgent. The first run creates a private Python environment in .venv and installs what the app needs.
# Anything after the script name is passed on, for example: sh run.sh --port 9000
root=$(cd "$(dirname "$0")" && pwd) || exit 1
venv="$root/.venv"

find_env() {
  for env in "$venv/bin/python" "$venv/Scripts/python.exe"; do
    "$env" -c "" 2>/dev/null && return 0
  done
  return 1
}

if ! find_env; then
  base=
  for name in python3 python py; do
    if "$name" -c "import sys; sys.exit(sys.version_info < (3, 10))" >/dev/null 2>&1; then base=$name; break; fi
  done
  if [ -z "$base" ]; then
    echo "NavAgent needs Python 3.10 or newer: https://www.python.org/downloads/" >&2
    exit 1
  fi
  echo "Setting up NavAgent. This happens only once."
  "$base" -m venv "$venv" && find_env || { echo "Could not create $venv (on Debian or Ubuntu, install python3-venv)." >&2; exit 1; }
fi

# install again only when the list of dependencies changed
if ! cmp -s "$root/pyproject.toml" "$venv/installed-2.toml"; then
  echo "Installing what NavAgent needs."
  "$env" -m pip install --quiet --disable-pip-version-check -e "${root}[openai]" || { echo "The installation failed. Check your internet connection and try again." >&2; exit 1; }
  cp "$root/pyproject.toml" "$venv/installed-2.toml"
fi

exec "$env" -m navagent "$@"
