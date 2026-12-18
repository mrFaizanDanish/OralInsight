#!/usr/bin/env bash
# Oral Insight - starts the server and opens the page in the browser.
# Uses the Python environment .venv of the app (or of the folder around it). If there is none it creates one
# (needs Python 3.12 or newer and the internet, once). Missing packages are installed the same way.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
stop() { echo "$1"; [ -t 0 ] && read -r -p "Press Enter to close."; exit 1; }

PY=
for place in ../.venv ../../.venv; do
  if [ -x "$place/bin/python" ]; then PY="$place/bin/python"; break; fi
done
if [ -z "$PY" ]; then
  BASE=
  for name in python3 python3.14 python3.13 python3.12; do
    if command -v "$name" >/dev/null && "$name" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then BASE="$name"; break; fi
  done
  [ -n "$BASE" ] || stop "Python 3.12 or newer was not found. Please install it, then run this file again."
  echo "Creating the Python environment ..."
  "$BASE" -m venv ../.venv || stop "Could not create the Python environment. On Debian, Ubuntu and Kali: sudo apt install python3-venv"
  PY=../.venv/bin/python
fi
if ! "$PY" check_dependencies.py --check >/dev/null 2>&1; then
  echo "Installing the missing packages. This is needed only once and can take several minutes ..."
  "$PY" check_dependencies.py || stop "Some packages could not be installed. Check the internet connection, then run this file again."
fi
echo "Starting Oral Insight. Your browser opens at http://localhost:8000 when the models are loaded."
echo "Press Ctrl+C or close this window to stop the app."
"$PY" server.py --open || stop "Oral Insight has stopped."
