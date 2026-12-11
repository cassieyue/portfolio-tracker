#!/usr/bin/env bash
# Launch the Portfolio Tracker locally (binds to 127.0.0.1 only).
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8000}"
URL="http://127.0.0.1:${PORT}"

if ! command -v python3 >/dev/null 2>&1; then
  echo "error: python3 not found. Install Python 3.11 or newer." >&2
  exit 1
fi
if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
  echo "error: Python 3.11+ required (found $(python3 -V 2>&1))." >&2
  exit 1
fi

if [ ! -d .venv ]; then
  echo "Creating .venv ..."
  python3 -m venv .venv
  rm -f .venv/.installed
fi
if [ ! -f .venv/.installed ] || [ requirements.txt -nt .venv/.installed ]; then
  echo "Installing requirements ..."
  .venv/bin/python -m pip install --quiet -r requirements.txt
  touch .venv/.installed
fi

mkdir -p data

if curl -s -o /dev/null --max-time 2 "$URL/"; then
  echo "error: port ${PORT} is already in use. Set PORT=<other> to use a different port." >&2
  exit 1
fi

.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT" &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' INT TERM EXIT

for _ in $(seq 1 30); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "error: server exited before becoming ready (is port ${PORT} taken?)." >&2
    exit 1
  fi
  if curl -s -o /dev/null --max-time 1 "$URL/"; then
    break
  fi
  sleep 1
done

if ! curl -s -o /dev/null --max-time 1 "$URL/"; then
  echo "error: server did not respond within 30 s." >&2
  exit 1
fi

echo "Portfolio Tracker running at $URL (Ctrl-C to stop)"
if [ "${PT_NO_OPEN:-0}" != "1" ]; then
  open "$URL" || true
fi

wait "$SERVER_PID"
