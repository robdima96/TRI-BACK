#!/bin/bash
# TRI-BACK Session Lab on macOS. Double-click, or run from the top-level starter.
cd "$(dirname "$0")" || exit 1

hold() {
  echo
  read -r -p "Press Return to close this window. "
}

fail() {
  echo
  echo "Setup failed. Take a screenshot of this window and send it to the project maintainer."
  hold
  exit 1
}

python_score() {
  "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1 || return 1
  "$1" -c 'import sys; print(sys.version_info[0] * 100 + sys.version_info[1])'
}

best_python() {
  local candidate score best best_score path name
  local -a found=()
  best=""
  best_score=0
  shopt -s nullglob
  found+=(/Library/Frameworks/Python.framework/Versions/3.*/bin/python3)
  shopt -u nullglob
  found+=(/usr/local/bin/python3 /opt/homebrew/bin/python3)
  for name in python3.14 python3.13 python3.12 python3.11 python3; do
    path="$(command -v "$name" 2>/dev/null || true)"
    if [[ -n "$path" ]]; then
      found+=("$path")
    fi
  done
  for candidate in "${found[@]}"; do
    [[ -x "$candidate" ]] || continue
    # /usr/bin/python3 is Apple's stub. Running it opens an Xcode installer popup.
    case "$candidate" in
      /usr/bin/*) continue ;;
    esac
    score="$(python_score "$candidate" || true)"
    [[ -n "$score" ]] || continue
    if (( score > best_score )); then
      best_score=$score
      best=$candidate
    fi
  done
  [[ -n "$best" ]] || return 1
  printf '%s\n' "$best"
}

if ! PY="$(best_python)"; then
  echo
  echo "Python 3.11 or newer was not found."
  echo
  echo "1. A browser window will open the Python download page."
  echo "2. Under the latest Python 3 release, download the"
  echo "   macOS 64-bit universal2 installer. Do not download the source code."
  echo "3. Open the downloaded .pkg. Click through and keep the default options."
  echo "   Type your Mac password if it asks."
  echo "4. When the installer finishes, open Finder, click Applications, and open"
  echo "   the folder named Python 3.x (the one you just installed)."
  echo "5. Double-click Install Certificates.command. A window runs and then"
  echo "   says the certificates were installed. Close that window."
  echo "6. If a window offers to install Xcode or Command Line Tools, click Cancel."
  echo "   This app does not use that."
  echo "7. Double-click start.command again."
  echo
  open "https://www.python.org/downloads/macos/" || true
  hold
  exit 1
fi

echo "Using $PY"
"$PY" -V

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo
  echo "A settings file was created: .env"
  echo "TextEdit will open it."
  echo "Before you type: TextEdit menu, Settings, New Document, and turn OFF"
  echo "Smart quotes and Smart dashes. Then close Settings."
  echo "Type the values provided by the project maintainer after each = sign. No spaces, no quote marks."
  echo "Save (Command-S), quit TextEdit, then run the starter again."
  echo
  open -e .env || true
  hold
  exit 1
fi

if ! "$PY" -c 'import pathlib,sys; t=pathlib.Path(".env").read_text(encoding="utf-8", errors="replace"); bad=("\u201c","\u201d","\u2018","\u2019","{\\rtf"); sys.exit(1 if any(b in t for b in bad) else 0)'; then
  echo
  echo "The settings file .env was saved with curly quote marks or as a rich-text document."
  echo "Quit TextEdit. Then TextEdit menu, Settings, New Document, turn OFF Smart quotes"
  echo "and Smart dashes. Open .env again, retype the values with plain characters,"
  echo "save, and run the starter again."
  echo
  open -e .env || true
  hold
  exit 1
fi

if lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1; then
  echo
  echo "The Session Lab is already running in another window."
  echo "Use the browser tab that is already open, or close that other window and start once."
  open "http://127.0.0.1:8765/runs" || true
  hold
  exit 0
fi

if [[ ! -x .venv/bin/python ]]; then
  echo "Setting up for the first time. This takes a few minutes..."
  "$PY" -m venv .venv || fail
fi

if ! cmp -s requirements.txt .venv/installed_requirements.txt; then
  echo "Installing packages..."
  .venv/bin/python -m pip install --disable-pip-version-check -q -r requirements.txt || fail
  cp requirements.txt .venv/installed_requirements.txt || fail
fi

echo
echo "TRI-BACK Session Lab is starting at http://127.0.0.1:8765"
echo "Keep this window open while you work. Close it to stop the app."
echo
( sleep 4 && open "http://127.0.0.1:8765/runs" ) >/dev/null 2>&1 &
.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8765
echo
echo "The app stopped."
hold
