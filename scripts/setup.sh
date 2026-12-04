#!/usr/bin/env bash
# One-command Linux setup:  bash scripts/setup.sh [--with-postgres] [--dev]
#  - creates .venv and installs pinned requirements
#  - copies .env.example -> .env (if missing)
#  - checks Ollama and pulls the default model + (optional) nomic-embed-text
#  - --with-postgres: installs PostgreSQL + pgvector via apt (Debian/Ubuntu) and creates the DB
set -euo pipefail
cd "$(dirname "$0")/.."
WITH_PG=0; DEV=0
for a in "$@"; do case "$a" in --with-postgres) WITH_PG=1;; --dev) DEV=1;; esac; done

PY=${PYTHON:-python3}
$PY -c 'import sys; assert sys.version_info >= (3, 12), "Python 3.12+ required"'
[ -d .venv ] || $PY -m venv .venv
. .venv/bin/activate
python -m pip install -q --upgrade pip
if [ "$DEV" = 1 ]; then pip install -q -r requirements-dev.txt; else pip install -q -r requirements-eval.txt; fi
[ -f .env ] || cp .env.example .env
set -a; . ./.env; set +a

if [ "$WITH_PG" = 1 ]; then
  sudo apt-get update -qq
  PGV=$(apt-cache search --names-only '^postgresql-[0-9]+-pgvector$' | sort -V | tail -1 | sed -E 's/postgresql-([0-9]+)-pgvector.*/\1/')
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "postgresql-$PGV" "postgresql-$PGV-pgvector"
  sudo pg_ctlcluster "$PGV" main start 2>/dev/null || sudo service postgresql start || true
  sudo -u postgres psql -qtc "SELECT 1 FROM pg_roles WHERE rolname='veracache'" | grep -q 1 || \
    sudo -u postgres psql -qc "CREATE USER veracache WITH PASSWORD 'veracache'"
  sudo -u postgres psql -qtc "SELECT 1 FROM pg_database WHERE datname='veracache'" | grep -q 1 || \
    sudo -u postgres psql -qc "CREATE DATABASE veracache OWNER veracache"
  sudo -u postgres psql -d veracache -qc "CREATE EXTENSION IF NOT EXISTS vector"
fi

if command -v ollama >/dev/null; then
  curl -fs "${OLLAMA_URL:-http://127.0.0.1:11434}/api/version" >/dev/null || \
    { echo "starting ollama serve (127.0.0.1:11434)"; OLLAMA_HOST=127.0.0.1:11434 nohup ollama serve >/tmp/ollama.log 2>&1 & sleep 3; }
  ollama pull "${LLM_MODEL:-llama3.2:1b}" || { m=${LLM_MODEL:-llama3.2:1b}; bash scripts/ollama_manual_pull.sh "${m%%:*}" "${m#*:}"; }
  [ "${EMBED_BACKEND:-fastembed}" = ollama ] && ollama pull "${EMBED_MODEL:-nomic-embed-text}"
else
  echo "!! Ollama not found. Install it with:  curl -fsSL https://ollama.com/install.sh | sh"
fi
python -c "from veracache.embeddings import make_embedder as m; import os; \
e=m(os.getenv('EMBED_BACKEND','fastembed'), os.getenv('EMBED_MODEL','sentence-transformers/all-MiniLM-L6-v2'), \
os.getenv('OLLAMA_URL','http://127.0.0.1:11434')); print('embedder ready, dim', e.dim)"
echo "Setup done.  Start the proxy with:  bash scripts/run.sh"
