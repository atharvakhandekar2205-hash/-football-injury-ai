#!/bin/bash

PROJECT="$HOME/football-injury-ai"

echo "===================================="
echo "       FOOTBALLAI STARTUP"
echo "===================================="

# Start backend
cd "$PROJECT/backend" || exit 1

source venv/bin/activate

echo "[1/4] Starting FastAPI..."

uvicorn main:app --reload --port 8000 \
    > /tmp/footballai_backend.log 2>&1 &

BACKEND_PID=$!

# Wait for backend
for i in {1..30}; do
    if curl -sf http://127.0.0.1:8000/api/health >/dev/null; then
        break
    fi
    sleep 1
done

echo "[2/4] Checking Capstone & Module APIs..."

for endpoint in \
    "/api/capstone/summary" \
    "/api/capstone/players" \
    "/api/capstone/performance" \
    "/api/capstone/workload/analytics" \
    "/api/capstone/risk" \
    "/api/capstone/quality" \
    "/api/capstone/models/performance" \
    "/api/capstone/reports" \
    "/api/video/status" \
    "/api/explainability/status"; do
    echo "Testing $endpoint"
    curl -s -o /dev/null -w "HTTP %{http_code}\n" "http://127.0.0.1:8000$endpoint"
done

# Build frontend
cd "$PROJECT/frontend" || exit 1

echo "[3/4] Building React frontend..."

npm run build || exit 1

echo "[4/4] Starting frontend..."

npm run dev -- --host 127.0.0.1

