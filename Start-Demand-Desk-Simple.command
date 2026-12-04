#!/bin/bash
# Double-click to start. Installs everything into a private .venv folder (no global pip needed).
cd "$(dirname "$0")"
ok() { "$1" -c 'import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)' >/dev/null 2>&1; }
PY=""
for p in python3.13 python3.12 python3.11 python3.10 python3; do command -v "$p" >/dev/null 2>&1 && ok "$p" && { PY="$p"; break; }; done
if [ -z "$PY" ]; then
  echo "Demand Desk needs Python 3.10 or newer. Found: $(python3 --version 2>&1)"
  echo "Install the latest Python from https://www.python.org/downloads/ and double-click this file again."
  read -p "Press Enter to close"; exit 1
fi
# An environment made with an older Python cannot install LangChain; keep it aside and make a new one.
if [ -d .venv ] && ! ok .venv/bin/python; then mv .venv ".venv-old-$(date +%s)"; fi
[ -d .venv ] || "$PY" -m venv .venv
echo "Checking packages (first run takes a few minutes)..."
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt || { echo; echo "Package install failed. Copy the message above and send it to Claude."; read -p "Press Enter to close"; exit 1; }
[ -f .env ] || echo "Note: no .env file yet, so no AI model or LangSmith tracing. Copy .env.example to .env and add your keys."
.venv/bin/python dashboard.py
