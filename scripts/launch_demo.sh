#!/usr/bin/env bash
# Launch the TraceSFT English interactive demo workbench offline (zero GPU required).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
STATE_DIR="${STATE_DIR:-$REPO_ROOT/demo_workspace}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PORT="${PORT:-8501}"

if [[ ! -f "$STATE_DIR/state.sqlite3" ]]; then
  echo "Initializing verified offline TraceSFT demo workspace in $STATE_DIR ..."
  "$PYTHON_BIN" "$REPO_ROOT/scripts/build_demo_workspace.py" --state-dir "$STATE_DIR"
fi

echo "Starting TraceSFT English Workbench at http://127.0.0.1:${PORT}/?page=sft&lang=en"
cd "$REPO_ROOT"
exec env PYTHONPATH="$REPO_ROOT" THESIS_UI_LANG=en \
  "$PYTHON_BIN" -m streamlit run thesis_system/web.py \
  --server.address 127.0.0.1 --server.port "$PORT" \
  -- --state-dir "$STATE_DIR" --lang en
