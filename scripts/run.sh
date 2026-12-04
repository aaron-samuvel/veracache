#!/usr/bin/env bash
# Start the VeraCache proxy (foreground).  bash scripts/run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
[ -f .env ] || cp .env.example .env
exec python -m veracache.app
