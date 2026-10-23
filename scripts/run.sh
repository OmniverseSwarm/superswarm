#!/usr/bin/env bash
# Run the backend API and the frontend dev server in parallel.
# Ctrl+C, or either server exiting, stops both.
# Ports default to 8000 (backend) and 3000 (frontend); override with BACKEND_PORT / FRONTEND_PORT.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
backend_port="${BACKEND_PORT:-8000}"
frontend_port="${FRONTEND_PORT:-3000}"

trap 'trap - EXIT INT TERM; kill 0 2>/dev/null' EXIT INT TERM

# VIRTUAL_ENV is unset so uv uses backend/.venv even if another venv is active.
(cd "$root/backend" && exec env -u VIRTUAL_ENV uv run uvicorn superswarm.api:app --port "$backend_port") &
(cd "$root/frontend" && BACKEND_URL="http://127.0.0.1:$backend_port" exec npx next dev --port "$frontend_port") &

wait -n
