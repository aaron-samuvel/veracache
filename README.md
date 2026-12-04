# VeraCache

**An Error-Bounded Semantic Caching Framework for Local LLM APIs**

[![CI](https://github.com/aaron-samuvel/veracache/actions/workflows/ci.yml/badge.svg)](https://github.com/aaron-samuvel/veracache/actions/workflows/ci.yml)
· Project site: https://aaron-samuvel.github.io/veracache/

VeraCache is a drop-in, **OpenAI-compatible proxy** (`POST /v1/chat/completions`) in front of a local LLM (Ollama).
It reuses answers for prompts that mean the same thing, and it picks the similarity threshold **statistically**:
you choose an error budget ε (for example 2 % wrong cached answers), and the calibrator picks the lowest threshold whose
95 % Clopper-Pearson upper bound on the error stays ≤ ε. Lexical safety guards veto risky hits
(numbers, entities, negation, antonyms, entity order), and time-sensitive prompts are never cached.

*MCA Sem III research project (MCARP31), SIES College of Management Studies. Author: Aaron Samuvel. Mentor: Dr. L. S. Swasthimathi.*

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
  V --> T{"sim ≥ τ(ε) and guards pass?"}
  T -- yes --> R
  T -- no --> L[Ollama LLM<br/>llama3.2:1b]
  L --> S[Store answer, tokens, TTL] --> V
  K[Calibrator<br/>Clopper-Pearson UCB +<br/>fixed-sequence test] -. "τ per budget ε" .-> T
```

| Component | File | Notes |
|---|---|---|
| Proxy API | `veracache/app.py` | OpenAI-compatible, `/health`, `/metrics`, `DELETE /admin/cache`, JSON logs, fail-open on cache errors |
| Cache logic | `veracache/cache.py` | exact layer, then top-k vector search, threshold, guards. Scope = model + system prompt + history |
| Calibration | `veracache/calibration.py` | Clopper-Pearson / Wilson bounds, fixed-sequence threshold search, per-budget and per-category tables |
| Guards | `veracache/guards.py` | number / entity / negation (v1). Antonym / entity-order (v2). Time-sensitive bypass |
| Stores | `veracache/store.py` | `postgresql://` uses pgvector HNSW, `sqlite:///file.db` is the zero-setup fallback, `memory://` |
| Embeddings | `veracache/embeddings.py` | `fastembed` (ONNX, no PyTorch) or `ollama` (`nomic-embed-text`) |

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

RAM use is small. The llama3.2:1b model file is 1.3 GB, and the proxy process, including the MiniLM embedder, used 313 MB RSS (measured on Linux). `qwen2.5:1.5b` or `llama3.2:3b` also work (`LLM_MODEL=`).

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

Response headers: `X-VeraCache` (`HIT_EXACT` / `HIT_SEMANTIC` / `MISS` / `BYPASS`), `X-VeraCache-Similarity`, `X-VeraCache-Threshold`,
`X-VeraCache-Latency-Ms` and `X-VeraCache-Reason`. The same information appears in the body under `veracache`.
`GET /metrics` returns hit rate, p50/p95 latencies, guard reasons, tokens saved and the estimated cost saved, which uses the configurable example price.

## Reproducing the experiments

```bash
python scripts/prepare_data.py       # QQP / PAWS / MRPC from Hugging Face + synthetic workload   (~10 s)
python scripts/eval_pairs.py         # sweeps, 50-split calibration study, writes results/calibration.json (~1.5 min first run)
python scripts/simulate_workload.py  # strategies on held-out workload                              (~5 s)
python scripts/bench_proxy.py        # live proxy + Ollama end-to-end (needs run.sh). ~16 min on 8-core CPU
python scripts/bench_proxy.py --limit 60 --max-tokens 64   # quick laptop run
python scripts/build_site_data.py    # copies results into site/ for GitHub Pages
```

## Results (measured on an 8-core CPU VM, no GPU, all-MiniLM-L6-v2, llama3.2:1b)

The full write-up is in [RESULTS.md](RESULTS.md). All numbers come from the files in `results/`.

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

See [.env.example](.env.example). Key settings: `DATABASE_URL`, `UPSTREAM_BASE_URL` (any OpenAI-compatible server, such as Ollama `/v1`,
LiteLLM or vLLM), `LLM_MODEL`, `EMBED_BACKEND`, `EMBED_MODEL`, `CALIBRATION_FILE`, `ERROR_BUDGET`, `CACHE_TTL_SECONDS`,
`ENABLE_GUARDS`, `LOG_FORMAT=json`, `ADMIN_TOKEN` and `PRICE_*_PER_MTOK` (an assumption, used only for the cost estimate).

## Tests and CI

`pytest -q` runs 34 tests: calibration maths, guards, stores (memory, SQLite and pgvector when `VERACACHE_TEST_PG` is set),
proxy integration with a fake LLM, and end-to-end tests against a running proxy, which are skipped when none is running.
GitHub Actions runs ruff and pytest on Python 3.11, 3.12 and 3.13 with a pgvector service container.

## Limitations

- The guarantee assumes live traffic resembles the calibration data. Under domain shift (QQP to the workload) the error stayed within the budget only with the v2 guards.
- The v2 guards were designed after error analysis of the workload, so their gains there are optimistic. PAWS gives an independent check.
- The workload is synthetic and small. Correctness is judged by intent labels, not by grading the answers.
- Streaming (`stream=true`) is not supported yet.

## Roadmap: Routelligence (cascade routing) on the same proxy

Routelligence would sit on the miss path. After a cache miss, send the prompt to the cheapest model (for example `qwen2.5:0.5b`),
score the answer's confidence (token log-probs from Ollama, self-consistency, or a small verifier), and escalate to `llama3.2:3b`
only when the score is below a threshold. That threshold can be calibrated with the **same** `calibration.py` code:
pick the lowest escalation rate whose upper bound on the "wrong cheap answer" rate is ≤ ε.
Cache hits, cheap answers and escalations would all report through the same headers and `/metrics`.

## Licence

MIT
