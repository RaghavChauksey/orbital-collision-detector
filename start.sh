#!/usr/bin/env bash
set -euo pipefail

export DATA_DIR="${DATA_DIR:-/app/app_data}"
export API_BASE_URL="${API_BASE_URL:-http://127.0.0.1:8000}"
PUBLIC_PORT="${PORT:-7860}"

# Start FastAPI backend on localhost
uvicorn api.main:app --host 127.0.0.1 --port 8000 &
API_PID=$!

# Wait until /health succeeds (fails container fast if bundle is broken/empty)
for i in $(seq 1 30); do
  if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" >/dev/null 2>&1; then
    echo "FastAPI healthy on 127.0.0.1:8000"
    break
  fi
  if ! kill -0 "$API_PID" 2>/dev/null; then
    echo "FastAPI exited unexpectedly" >&2
    exit 1
  fi
  sleep 1
done

# Start Streamlit on public port
exec streamlit run dashboard/app.py \
  --server.port "$PUBLIC_PORT" \
  --server.address 0.0.0.0 \
  --server.headless true \
  --server.enableCORS false \
  --server.enableXsrfProtection false
