# Linux convenience targets (Windows: use scripts\setup.ps1 / scripts\run.ps1 and the python commands below)
PY := .venv/bin/python
.PHONY: setup setup-pg run test lint data eval eval-verifier simulate bench verify all-results db-docker site

setup:      ; bash scripts/setup.sh --dev
setup-pg:   ; bash scripts/setup.sh --dev --with-postgres
run:        ; bash scripts/run.sh
db-docker:  ; docker compose up -d db
test:       ; $(PY) -m pytest -q
lint:       ; .venv/bin/ruff check veracache scripts tests && .venv/bin/ruff format --check veracache scripts tests
data:       ; $(PY) scripts/prepare_data.py
eval:       ; $(PY) scripts/eval_pairs.py
simulate:   ; $(PY) scripts/simulate_workload.py
eval-verifier: ; $(PY) scripts/eval_verifier.py
verify:     ; $(PY) scripts/live_feature_check.py   # real processes + Ollama; exercises every feature
bench:      ; $(PY) scripts/bench_proxy.py            # needs the proxy running (make run)
bench-quick:; $(PY) scripts/bench_proxy.py --limit 60 --max-tokens 64
site:       ; $(PY) scripts/build_site_data.py
all-results: data eval simulate
