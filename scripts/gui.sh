#!/usr/bin/env bash
set -euo pipefail

export PDK_ROOT="${PDK_ROOT:-$(pwd)/pdks}"
PORT="${PORT:-8501}"
HOST="${HOST:-127.0.0.1}"

mkdir -p logs

echo "[gui] starting streamlit on http://${HOST}:${PORT}"
# Affiche ET loggue
uv run streamlit run app.py \
  --server.address "$HOST" \
  --server.port "$PORT" \
  --browser.gatherUsageStats false \
  2>&1 | tee logs/gui_console.log
