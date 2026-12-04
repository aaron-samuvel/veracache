# One-command Windows setup (PowerShell):   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
# Needs: Python 3.11+ (python.org or `winget install Python.Python.3.12`) and Ollama for Windows.
# PostgreSQL+pgvector is optional: without it set DATABASE_URL=sqlite:///veracache.db in .env
param([switch]$Dev)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

if (Get-Command py -ErrorAction SilentlyContinue) { $py = "py" } else { $py = "python" }  # works on Windows PowerShell 5.1
& $py -c "import sys; assert sys.version_info >= (3, 11), 'Python 3.11+ required'"
if (-not (Test-Path .venv)) { & $py -m venv .venv }
$vpy = ".\.venv\Scripts\python.exe"
& $vpy -m pip install -q --upgrade pip
if ($Dev) { & $vpy -m pip install -q -r requirements-dev.txt } else { & $vpy -m pip install -q -r requirements-eval.txt }
if (-not (Test-Path .env)) { Copy-Item .env.example .env; Write-Host "Created .env - edit DATABASE_URL (e.g. port 15432) if needed" }

# read .env into a hashtable
$envs = @{}
Get-Content .env | Where-Object { $_ -match '^\s*[A-Z_]+=' } | ForEach-Object { $k, $v = $_ -split '=', 2; $envs[$k.Trim()] = $v.Trim() }
$model = $envs["LLM_MODEL"]; if (-not $model) { $model = "llama3.2:1b" }

if (Get-Command ollama -ErrorAction SilentlyContinue) {
  ollama pull $model
  if ($envs["EMBED_BACKEND"] -eq "ollama") { ollama pull $envs["EMBED_MODEL"] }
} else {
  Write-Warning "Ollama not found. Install from https://ollama.com/download/windows then re-run."
}
$db = $envs["DATABASE_URL"]
if ($db -like "postgresql*") {
  Write-Host "Checking PostgreSQL ($db) ..."
  & $vpy -c "import psycopg,sys; c=psycopg.connect(sys.argv[1]); c.execute('CREATE EXTENSION IF NOT EXISTS vector'); c.commit(); print('pgvector OK')" $db
  if ($LASTEXITCODE -ne 0) { Write-Warning "Postgres/pgvector not reachable. Fix DATABASE_URL or use DATABASE_URL=sqlite:///veracache.db" }
}
& $vpy -c "from veracache.config import get_settings as g; from veracache.embeddings import make_embedder as m; s=g(); e=m(s.embed_backend, s.embed_model, s.ollama_url); print('embedder ready, dim', e.dim)"
Write-Host "Setup done. Start with:  powershell -ExecutionPolicy Bypass -File scripts\run.ps1"
