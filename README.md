# VeraCache

**Error-bounded semantic caching for OpenAI-compatible LLM APIs**

[![CI](https://github.com/aaron-samuvel/veracache/actions/workflows/ci.yml/badge.svg)](https://github.com/aaron-samuvel/veracache/actions/workflows/ci.yml)
· Project site: https://aaron-samuvel.github.io/veracache/ · [Changelog](CHANGELOG.md) · [Architecture](docs/architecture.md) · [Research notes](docs/research.md)

VeraCache is a drop-in, **OpenAI-compatible proxy** (`POST /v1/chat/completions`) that sits in front of a local LLM (Ollama) or any
OpenAI-compatible server. It reuses answers for prompts that mean the same thing. Instead of guessing a similarity threshold, it picks one
**statistically**: you choose an error budget ε (for example 2 % wrong cached answers), and the calibrator picks the most permissive
threshold whose 95 % Clopper-Pearson upper bound on the wrong-hit rate stays ≤ ε. Lexical safety guards veto risky hits
(numbers, entities, negation, antonyms, entity order), and time-sensitive prompts are never cached. Since v0.2, a small
**cross-encoder verifier** re-scores the retrieved candidates, which serves more hits at the same error budget.

## Features

| Area | What you get |
|---|---|
| Caching | Exact layer (sha256), then vector retrieval (pgvector HNSW / SQLite / memory), then guards, then optional cross-encoder verifier, all under a calibrated threshold |
| Error budget | `ERROR_BUDGET` default, per-request `X-VeraCache-Error-Budget`, per-category thresholds, `veracache calibrate` for your own labelled pairs |
| Streaming | `stream: true` SSE. A miss is streamed through and cached only after a complete `[DONE]`. A hit is replayed as chunks |
| Multi-tenancy | `API_KEYS=key:tenant`. Each tenant has an isolated namespace (model + system prompt + history are also part of the key) |
| Rate limiting | Per-tenant token bucket (`RATE_LIMIT_RPM`, `RATE_LIMIT_BURST`), `429` + `Retry-After` |
| Invalidation | By tenant and/or tag (`X-VeraCache-Tag`): `DELETE /admin/cache`, self-service `DELETE /v1/cache`, TTL + `POST /admin/purge` |
| Warming | `POST /admin/import` (JSONL / JSON array), `GET /admin/export` (NDJSON) |
| Size cap | `MAX_ENTRIES` LRU eviction (expired entries first) |
| Observability | JSON logs, `/metrics` (JSON), `/metrics/prometheus` (counters + latency histogram), `/dashboard`, admin `/admin/recent` |
| Operations | `/live`, `/ready`, `/health` probes. Config validation (refuses to start on bad settings), graceful shutdown, numbered schema migrations, body-size limit, fail-open on cache errors, Dockerfile |
| Tooling | Python client `VeraCacheClient`, CLI `python -m veracache.cli` (stats, health, ask, entries, clear, import, export, purge, calibrate) |

## Why

LLM calls on a laptop CPU take seconds (we measured a 2.8 s median for llama3.2:1b), while a cache hit takes milliseconds
(17.6 ms median, measured). Semantic caches usually use a fixed threshold (0.8 or 0.9), which is a guess. If it is too low,
users get the wrong answer (*"Convert 5 km to miles"* answered with the 50 km result). If it is too high, the cache saves nothing.
VeraCache makes that trade-off explicit and measurable.

## Architecture

```mermaid
flowchart LR
  C[Client / app<br/>OpenAI SDK] -->|POST /v1/chat/completions| P[VeraCache proxy<br/>FastAPI]
  P --> G1{Time-sensitive?<br/>bypass header?}
  G1 -- yes --> L
  G1 -- no --> X[Exact match<br/>sha256 of normalised prompt]
  X -- hit --> R[Cached answer<br/>+ X-VeraCache headers]
  X -- miss --> E[Embed prompt<br/>all-MiniLM-L6-v2 ONNX / nomic-embed-text]
  E --> V[(pgvector HNSW cosine<br/>or SQLite + numpy)]
  V --> T{"guards pass?<br/>v0.1: sim ≥ τ(ε)<br/>v0.2: sim ≥ 0.70 floor"}
  T -- "v0.1 yes" --> R
  T -- "v0.2" --> CE{"cross-encoder<br/>P(same) ≥ τ(ε)?"}
  CE -- yes --> R
  CE -- no --> L
  T -- no --> L[Upstream LLM<br/>Ollama llama3.2:1b]
  L --> S[Store answer, tokens, TTL] --> V
  K[Calibrator<br/>Clopper-Pearson UCB +<br/>fixed-sequence test] -. "τ per budget ε" .-> T
  K -. "τ per budget ε" .-> CE
```

The full system design (request flow, sequence diagram, data model, failure modes, security, scaling) is in
[docs/architecture.md](docs/architecture.md).

| Component | File | Notes |
|---|---|---|
| Proxy API | `veracache/app.py` | OpenAI-compatible (incl. SSE), auth, rate limit, probes, metrics, dashboard, admin API, JSON logs, fail-open on cache errors |
| Cache logic | `veracache/cache.py` | exact layer, then top-k vector search, threshold, guards. Scope = model + system prompt + history |
| Calibration | `veracache/calibration.py` | Clopper-Pearson / Wilson bounds, fixed-sequence threshold search, per-budget and per-category tables |
| Guards | `veracache/guards.py` | number / entity / negation (v1). Antonym / entity-order (v2). Time-sensitive bypass |
| Stores | `veracache/store.py` | `postgresql://` uses pgvector HNSW, `sqlite:///file.db` is the zero-setup fallback, `memory://` |
| Embeddings | `veracache/embeddings.py` | `fastembed` (ONNX, no PyTorch) or `ollama` (`nomic-embed-text`) |
| Verifier | `veracache/verifier.py` | cross-encoder `quora-distilroberta-base`, int8 ONNX through onnxruntime + tokenizers (no PyTorch) |
| Metrics / limits | `veracache/metrics.py`, `veracache/ratelimit.py` | Prometheus exposition, latency histogram, per-tenant token bucket |
| Client / CLI | `veracache/client.py`, `veracache/cli.py` | typed HTTP client and command-line tool |
| Dashboard | `veracache/static/dashboard.html` | single static page with no build step, polling `/metrics` and the admin API |

## Quick start: Windows 11 laptop (8 GB RAM)

1. Install **Python 3.12** (`winget install Python.Python.3.12`) and **Ollama for Windows** (https://ollama.com/download/windows).
2. ```powershell
   git clone https://github.com/aaron-samuvel/veracache
   cd veracache
   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
   ```
   This creates `.venv`, installs pinned packages, copies `.env.example` to `.env` and pulls `llama3.2:1b`.
3. Edit `.env` to choose a store:
   - Your local PostgreSQL+pgvector on port 15432:
     `DATABASE_URL=postgresql://USER:PASS@127.0.0.1:15432/veracache` (run `CREATE DATABASE veracache;` first. The extension is created automatically.)
   - No Postgres: `DATABASE_URL=sqlite:///veracache.db`
   - To reuse your `nomic-embed-text`, set `EMBED_BACKEND=ollama` and `EMBED_MODEL=nomic-embed-text`, then **recalibrate** with
     `.venv\Scripts\python scripts\eval_pairs.py`, because thresholds are specific to the embedding model.
     The proxy ignores a calibration file made for another model and uses `DEFAULT_THRESHOLD` instead.
4. `powershell -ExecutionPolicy Bypass -File scripts\run.ps1`, then open http://127.0.0.1:8000/docs

RAM use is small. The llama3.2:1b model file is 1.3 GB. The proxy process, including the MiniLM embedder, used 313 MB RSS in v0.1,
and about 420 MB with the v0.2 verifier loaded (both measured on Linux). Set `VERIFIER=` (empty) to turn the verifier off on very tight machines. On first start with the verifier on, the int8 ONNX model (~80 MB) is downloaded from Hugging Face and cached. `qwen2.5:1.5b` or `llama3.2:3b` also work (`LLM_MODEL=`).

## Quick start: Linux (Debian/Ubuntu)

```bash
curl -fsSL https://ollama.com/install.sh | sh          # Ollama listens on 127.0.0.1:11434
git clone https://github.com/aaron-samuvel/veracache && cd veracache
bash scripts/setup.sh --with-postgres                  # apt postgresql + pgvector, DB 'veracache'. Omit to use SQLite
bash scripts/run.sh                                    # proxy on 127.0.0.1:8000
```
Optional Docker path: `docker compose up -d db` starts Postgres only, and `docker compose --profile app up -d` starts Postgres and the proxy.
`make test | lint | data | eval | simulate | bench | site` wrap the scripts.

> If `ollama pull` fails with *"redirect target not allowed … non-public"* (some proxied networks), use
> `bash scripts/ollama_manual_pull.sh llama3.2 1b`, which downloads the same registry blobs with curl and verifies their sha256.

## Usage

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"How do I reset my password?"}]}' -D - | grep -i x-veracache
```
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
r = client.chat.completions.create(model="llama3.2:1b", messages=[{"role": "user", "content": "What is a primary key in SQL?"}])
print(r.model_extra["veracache"])   # {'status': 'HIT_SEMANTIC', 'similarity': 0.95, 'threshold': 0.93, ...}
```

| Request header | Effect |
|---|---|
| `X-VeraCache-Bypass: 1` or `Cache-Control: no-cache` | skip the cache (still calls the LLM) |
| `X-VeraCache-Error-Budget: 0.01` | use the threshold calibrated for this budget (default `ERROR_BUDGET`) |
| `X-VeraCache-Category: support` | use the per-category threshold if one was calibrated |
| `X-VeraCache-Threshold: 0.9` | force a threshold (experiments) |
| `X-VeraCache-Tag: billing` | tag the stored entry so it can be invalidated by tag (alias of category) |
| `Authorization: Bearer <key>` | required when `API_KEYS` is set. The key selects the tenant |
| `X-VeraCache-Tenant: team-a` | tenant name when `API_KEYS` is not set (trusted networks only) |

Response headers: `X-VeraCache` (`HIT_EXACT` / `HIT_SEMANTIC` / `MISS` / `BYPASS`), `X-VeraCache-Similarity`, `X-VeraCache-Threshold`,
`X-VeraCache-Latency-Ms`, `X-VeraCache-Reason`, `X-VeraCache-Tenant` and `X-VeraCache-Verifier-Score`. The same information appears in the body
under `veracache` (for streams, it is in the final chunk).
`GET /metrics` returns hit rate, p50/p95 latencies, guard reasons, tokens saved and the estimated cost saved, which uses the configurable example price.

**Streaming**

```python
for chunk in client.chat.completions.create(model="llama3.2:1b", stream=True,
                                            messages=[{"role": "user", "content": "Explain DNS in one line."}]):
    print(chunk.choices[0].delta.content or "", end="")
```

**Python client and CLI**

```python
from veracache.client import VeraCacheClient
vc = VeraCacheClient("http://127.0.0.1:8000", api_key="team-a-key", admin_token="...")
r = vc.chat("What is a primary key?", tag="docs")
print(r.cache_status, r.similarity, r.text)
vc.import_file("faq.jsonl")        # warm the cache: one {"prompt": ..., "response": ..., "tenant"?, "tag"?, "ttl"?} per line
vc.clear(tenant="team-a", tag="billing")
```

```bash
python -m veracache.cli stats                       # JSON metrics
python -m veracache.cli ask "What is DNS?" --stream
python -m veracache.cli import faq.jsonl            # cache warming
python -m veracache.cli export backup.jsonl
python -m veracache.cli clear --tenant team-a --category billing
python -m veracache.cli calibrate my_pairs.csv --out results/calibration.json [--verifier cross-encoder]
```
The CLI reads `VERACACHE_URL`, `VERACACHE_API_KEY` and `VERACACHE_ADMIN_TOKEN`.

**Endpoints**

| Method + path | Auth | Purpose |
|---|---|---|
| `POST /v1/chat/completions` | API key (if set) | cached chat completions, JSON or SSE |
| `GET /v1/models` | – | pass-through to upstream |
| `DELETE /v1/cache` | API key | clear the caller's own tenant (optionally `?category=`) |
| `GET /live`, `/ready`, `/health` | – | liveness, readiness (503 while starting or draining), deep health |
| `GET /metrics`, `/metrics/prometheus` | – | JSON metrics, Prometheus exposition |
| `GET /dashboard` | – (admin data needs a token) | live dashboard |
| `GET /admin/entries`, `/admin/recent` | admin | browse entries, recent requests |
| `DELETE /admin/cache?tenant=&category=` | admin | invalidate |
| `POST /admin/purge` | admin | delete expired entries |
| `POST /admin/import`, `GET /admin/export` | admin | warm or back up the cache |

Admin endpoints need `X-Admin-Token: $ADMIN_TOKEN`. If no token is configured, they only accept requests from localhost.

## Reproducing the experiments

```bash
python scripts/prepare_data.py       # QQP / PAWS / MRPC from Hugging Face + synthetic workload   (~10 s)
python scripts/eval_pairs.py         # sweeps, 50-split calibration study, writes results/calibration.json (~1.5 min first run)
python scripts/simulate_workload.py  # strategies on held-out workload                              (~5 s)
python scripts/eval_verifier.py      # v0.2 cross-encoder: pair study, workload v0.1 vs v0.2, latency  (~25 min CPU, cached after)
python scripts/live_feature_check.py # starts real instances and exercises every feature end to end
python scripts/bench_proxy.py        # live proxy + Ollama end-to-end (needs run.sh). ~16 min on 8-core CPU
python scripts/bench_proxy.py --limit 60 --max-tokens 64   # quick laptop run
python scripts/bench_proxy.py --out bench_v02              # write results/bench_v02_* (used for the v0.2 live run)
python scripts/build_site_data.py    # copies results into site/ for GitHub Pages
```

## Results (measured on an 8-core CPU VM, no GPU, all-MiniLM-L6-v2, llama3.2:1b)

The full write-up is in [RESULTS.md](RESULTS.md). All numbers come from the files in `results/`.

### v0.1 → v0.2 (same held-out 211-request workload, thresholds calibrated on QQP)

| Version | ε | Hit rate | Wrong answers | LLM calls |
|---|---|---|---|---|
| v0.1 cosine + guards | 1 % | 42.7 % | 0 | 121 |
| v0.1 cosine + guards | 2 % | 46.9 % | 0 | 112 |
| **v0.2 + cross-encoder verifier** | **1 %** | **48.3 %** | **0** | 109 |
| v0.2 + cross-encoder verifier | 2 % | 53.6 % | 1 (0.47 %) | 98 |

**Live v0.2 run through the proxy** (pgvector, Ollama llama3.2:1b, ε = 2 %): 53.1 % hits (69 exact + 43 semantic), 1 wrong answer
(*"end"* vs *"temporarily suspend"* a subscription), median hit 28.3 ms, total time −67.8 % and LLM tokens −53.3 % compared with no cache.
The verifier was fine-tuned on Quora pairs, so its QQP calibration is optimistic. Use ε = 1 % when wrong answers are costly. Details are in
[RESULTS.md](RESULTS.md#v02-cross-encoder-verifier).

### v0.1 baseline

**Held-out LLM-style workload (211 requests, 18 intent families not used for calibration):**

| Strategy | τ | Hit rate | Wrong answers / request | LLM calls |
|---|---|---|---|---|
| No cache | – | 0 % | 0 % | 211 |
| Exact match | – | 44.6 % | 0 % | 117 |
| Fixed semantic 0.80 | 0.80 | 73.9 % | **13.3 %** | 55 |
| Fixed semantic 0.90 | 0.90 | 56.9 % | **3.3 %** | 91 |
| VeraCache ε=1 % | 0.955 | 42.7 % | 0 % | 121 |
| VeraCache ε=2 % | 0.930 | 46.9 % | 0 % | 112 |
| VeraCache ε=5 % | 0.875 | 53.6 % | 0 % | 98 |
| Ablation: ε=2 %, no guards | 0.940 | 51.2 % | 2.8 % (over budget) | 103 |

**Live end-to-end run through the proxy** (pgvector, Ollama llama3.2:1b, ε = 2 %, same 211 requests, max_tokens 128):

| | No cache | VeraCache |
|---|---|---|
| Hit rate | 0 % | 46.9 % (79 exact + 20 semantic) |
| Wrong cached answers | – | 0 |
| Median latency, hits | – | 17.6 ms (p95 39.6 ms) |
| Median latency, misses | 2.80 s | 2.91 s |
| Total time | 612 s | 319 s (−47.9 %) |
| LLM tokens | 29,263 | 15,666 (−46.5 %) |

**Calibration study on QQP** (10,000 pairs, 50 random 50/50 splits, guards on): ε = 1 / 2 / 5 % gave τ ≈ 0.954 / 0.929 / 0.876,
with mean held-out error 0.73 / 1.64 / 4.45 %. On **PAWS** (adversarial word swaps), the embeddings cannot separate paraphrases from
non-paraphrases (mean cosine 0.973 vs 0.961). Calibration then correctly reports the budget as infeasible and serves almost no semantic hits.

Charts are in `results/charts/`: `threshold_qqp.png`, `threshold_workload_stream.png`, `strategies_workload.png`,
`latency_distribution.png`, `threshold_paws.png`, `threshold_mrpc.png`.

## Configuration (`.env`)

See [.env.example](.env.example). Every setting is validated at startup, and the process exits with a clear message if a value is invalid.

| Setting | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | local `postgresql://` (see `.env.example`) | `postgresql://…` (pgvector), `sqlite:///file.db` or `memory://` |
| `UPSTREAM_BASE_URL`, `LLM_MODEL` | Ollama `/v1`, `llama3.2:1b` | any OpenAI-compatible server (Ollama, vLLM, LiteLLM, Routelligence) |
| `EMBED_BACKEND`, `EMBED_MODEL` | `fastembed`, MiniLM-L6-v2 | or `ollama` + `nomic-embed-text` (recalibrate afterwards) |
| `ERROR_BUDGET`, `CALIBRATION_FILE` | `0.02`, `results/calibration.json` | default budget, cosine calibration |
| `VERIFIER`, `VERIFIER_CALIBRATION_FILE`, `VERIFIER_MIN_SIMILARITY` | off in code, `cross-encoder` in `.env.example` and Docker; `results/calibration_verifier.json`; `0.70` | v0.2 verifier. Empty means off |
| `API_KEYS`, `ADMIN_TOKEN` | empty | `key:tenant,key2:tenant2` (keys ≥ 8 chars), admin token |
| `RATE_LIMIT_RPM`, `RATE_LIMIT_BURST` | `0` (off), `0` (= rpm) | per-tenant token bucket |
| `MAX_ENTRIES`, `CACHE_TTL_SECONDS` | `0` (unbounded), `86400` (1 day) | LRU cap, entry TTL |
| `MAX_BODY_BYTES` | `1000000` | larger requests get 413 |
| `LOG_FORMAT`, `LOG_LEVEL` | `json`, `INFO` | structured logs |
| `PRICE_*_PER_MTOK` | example values | **assumption**, used only for the cost-saved estimate |

## Tests and CI

`pytest -q` collects 51 tests: 48 run anywhere, 1 needs `VERACACHE_TEST_PG` (a PostgreSQL+pgvector URL) and 2 need a running proxy. They cover calibration maths, guards,
stores and migrations (memory, SQLite including an in-place v0.1 upgrade, pgvector), the proxy with a fake upstream (streaming, tenants,
auth, rate limits, LRU, import/export, invalidation, Prometheus, probes, config validation, verifier path), and the client and CLI.
End-to-end tests run against a live proxy and are skipped when none is running. GitHub Actions runs ruff and pytest on Python 3.12 and 3.13
with a pgvector service container, and builds the Docker image.

`scripts/live_feature_check.py` starts real VeraCache processes (real embedder, verifier, SQLite and Ollama) and exercises every documented
feature. The latest run is in [`results/live_feature_check.json`](results/live_feature_check.json) and summarised in [RESULTS.md](RESULTS.md#v02-cross-encoder-verifier).

## Limitations

- The guarantee assumes live traffic resembles the calibration data. Under domain shift (QQP to the workload), the v0.1 error stayed within the budget only with the v2 guards.
- The v2 guards were designed after error analysis of the workload, so their gains there are optimistic. PAWS gives an independent check.
- The verifier (`quora-distilroberta-base`) was fine-tuned on Quora Question Pairs, the same family used for calibration. Its QQP-calibrated
  thresholds are therefore probably optimistic: in the pair study, the ε = 2 % threshold exceeded the budget on 12 % of splits, above the nominal 5 %.
  ε = 1 % stayed at the nominal rate (2 %). For strict deployments, use ε = 1 % or recalibrate on your own pairs (`veracache calibrate --verifier cross-encoder`).
- The workload is synthetic and small. Correctness is judged by intent labels, not by grading the answers.
- Rate limits and the in-memory metrics are per process. Run one process per tenant set, or put a shared limiter in front, when you scale out.

## Related project: Routelligence

[Routelligence](https://github.com/aaron-samuvel/routelligence) is a calibrated cascade router (small model first, escalate when confidence is low).
It exposes the same OpenAI-compatible API, so it can sit behind VeraCache: `UPSTREAM_BASE_URL=http://127.0.0.1:8100/v1`, `LLM_MODEL=auto`.

## Licence

MIT
