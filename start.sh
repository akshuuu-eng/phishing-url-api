#!/usr/bin/env bash
set -euo pipefail

if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

PORT="${PORT:-10000}"
exec uvicorn main:app --host 0.0.0.0 --port "$PORT"
