#!/usr/bin/env bash
# Start N FastAPI GA workers on consecutive ports. Usage: scripts/start_workers.sh [COUNT=4] [BASE_PORT=8001] [HOST=127.0.0.1]
# Stop them with: kill $(cat .worker_pids) && rm .worker_pids
set -euo pipefail
COUNT=${1:-4}; BASE_PORT=${2:-8001}; HOST=${3:-127.0.0.1}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT/.venv/bin/python"; [ -x "$PY" ] || PY="$ROOT/.venv/Scripts/python.exe"; [ -x "$PY" ] || PY=python3
mkdir -p "$ROOT/worker_logs"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ROOT"
for ((i = 0; i < COUNT; i++)); do
  PORT=$((BASE_PORT + i))
  PGA_WORKER_ID="$(hostname):$PORT" nohup "$PY" -m uvicorn pga.worker.app:app --host "$HOST" --port "$PORT" \
    --log-level warning > "worker_logs/worker_$PORT.log" 2>&1 &
  echo $! >> .worker_pids
  echo "worker on http://$HOST:$PORT (pid $!)"
done
