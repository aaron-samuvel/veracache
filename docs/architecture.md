# VeraCache architecture

VeraCache is an OpenAI-compatible HTTP proxy that sits between an application and any
OpenAI-compatible LLM server (Ollama, LiteLLM, vLLM, or a router such as Routelligence).
It answers repeated and paraphrased prompts from a cache, keeps the wrong-answer rate under a
configured error budget, and passes everything else through unchanged.

## 1. Components

```mermaid
flowchart LR
  subgraph Client side
    A[App / OpenAI SDK / curl]:::c
    CLI[veracache CLI / Python client]:::c
    DASH[Browser: /dashboard]:::c
  end
  subgraph VeraCache process
    API[FastAPI app<br/>auth · rate limit · validation]
    EMB[Embedder<br/>fastembed MiniLM ONNX<br/>or Ollama embeddings]
    DEC[Decision engine<br/>exact → guards → ANN → verifier?]
    VER[Cross-encoder verifier<br/>ONNX, optional]
    CAL[(Calibration table<br/>budget → threshold)]
    MET[Metrics<br/>JSON + Prometheus]
  end
  subgraph Storage
    PG[(PostgreSQL + pgvector<br/>HNSW cosine)]
    SQ[(SQLite file<br/>numpy search)]
  end
  UP[Upstream LLM<br/>Ollama /v1 or Routelligence]
  A --> API
  CLI --> API
  DASH --> API
  API --> EMB --> DEC
  DEC <--> PG
  DEC <--> SQ
  DEC --> VER
  CAL -.-> DEC
  API --> UP
  API --> MET
```

| Component | File | Responsibility |
|---|---|---|
| HTTP API | `veracache/app.py` | Routing, auth, rate limits, streaming, admin endpoints, probes |
| Config | `veracache/config.py` | Environment / `.env` settings, validated at start-up (bad config = process refuses to start) |
| Embedder | `veracache/embeddings.py` | Normalised sentence embeddings (CPU) |
| Decision engine | `veracache/cache.py` | Exact match, guards, nearest-neighbour search, optional verifier |
| Guards | `veracache/guards.py` | Lexical vetoes: time-sensitive prompts, number/entity/negation mismatch, antonyms, direction |
| Verifier | `veracache/verifier.py` | Optional cross-encoder that scores (new prompt, cached prompt) jointly |
| Calibration | `veracache/calibration.py` | Clopper-Pearson upper bound + fixed-sequence scan → threshold per error budget |
| Stores | `veracache/store.py` | pgvector / SQLite / in-memory, numbered schema migrations, LRU eviction |
| Metrics | `veracache/metrics.py` | Counters, latency windows, Prometheus histogram |
| Rate limiter | `veracache/ratelimit.py` | Token bucket per tenant |
| Client + CLI | `veracache/client.py`, `veracache/cli.py` | Programmatic and shell access, offline calibration |

## 2. Request workflow (step by step)

```mermaid
sequenceDiagram
  participant C as Client
  participant V as VeraCache
  participant S as Store
  participant L as Upstream LLM
  C->>V: POST /v1/chat/completions
  V->>V: 1. authenticate (API key → tenant) · 2. rate limit · 3. validate body
  V->>V: 4. scope = tenant + model + system prompt + history
  alt bypass header / non-text / time-sensitive prompt
    V->>L: forward
    L-->>V: answer
    V-->>C: answer (X-VeraCache: BYPASS)
  else cacheable
    V->>V: 5. embed last user message
    V->>S: 6. exact lookup (SHA-256 of normalised prompt)
    alt exact hit
      S-->>V: entry
    else
      V->>S: 7. top-k nearest neighbours (cosine)
      V->>V: 8. guards veto unsafe candidates
      V->>V: 9. score = cosine (or verifier P(same)) ≥ τ(ε)?
    end
    alt hit
      V->>S: touch (hits+1, last_used=now)
      V-->>C: cached answer (JSON or SSE replay), X-VeraCache: HIT_*
    else miss
      V->>L: forward (JSON or SSE stream passthrough)
      L-->>V: answer
      V->>S: 10. store answer (+TTL), evict LRU if over MAX_ENTRIES
      V-->>C: answer, X-VeraCache: MISS
    end
  end
```

1. **Authenticate.** If `API_KEYS` is set, the bearer token (or `X-API-Key`) must match; the key determines the tenant. Otherwise the tenant comes from `X-VeraCache-Tenant` (default `default`).
2. **Rate limit.** A token bucket per tenant (`RATE_LIMIT_RPM`, `RATE_LIMIT_BURST`). Over the limit → HTTP 429 with `Retry-After`.
3. **Validate.** Body size limit, JSON object, non-empty `messages` list.
4. **Scope.** The namespace is `tenant:` + SHA-256(model, all messages except the last). Different tenants, models, system prompts or conversation histories never share entries.
5. **Embed** the final user message.
6. **Exact match** on the normalised prompt hash (whitespace/case-insensitive).
7. **Nearest neighbours**: top-k (default 3) by cosine within the namespace (pgvector HNSW, or numpy for SQLite).
8. **Guards** veto candidates whose numbers, named entities, negation, antonyms or argument order differ.
9. **Decide**: the best surviving candidate is served if its score is at least the calibrated threshold τ(ε) for the request's error budget ε (header `X-VeraCache-Error-Budget`, default `ERROR_BUDGET`). With the verifier enabled the score is the cross-encoder probability and cosine is only a retrieval floor (`VERIFIER_MIN_SIMILARITY`).
10. **Store** on a miss: only complete answers are stored (non-empty content; for streams, only after `[DONE]` with a finish reason). If `MAX_ENTRIES` is exceeded, expired entries and then least-recently-used entries are evicted.

Streaming (`"stream": true`): a hit is replayed as an OpenAI-style SSE stream (role+content chunk, finish chunk, `[DONE]`); a miss is proxied chunk by chunk without buffering and assembled in the background for caching.

## 3. Data model

| Column | Type (pgvector) | Notes |
|---|---|---|
| `id` | BIGSERIAL | |
| `namespace` | TEXT | `tenant:hash(model, context)`; v0.1 rows without a tenant prefix belong to `default` |
| `prompt`, `prompt_hash` | TEXT | index on `(namespace, prompt_hash)` |
| `category` | TEXT | tag used for invalidation (header `X-VeraCache-Tag`) |
| `embedding` | `vector(d)` | HNSW index, `vector_cosine_ops`; one table per dimension (`vc_cache_384`) |
| `response` | JSONB | full OpenAI `chat.completion` object |
| `prompt_tokens`, `completion_tokens` | INT | measured usage, used for savings metrics |
| `created_at`, `expires_at`, `last_used` | TIMESTAMPTZ | TTL and LRU |
| `hits` | INT | |

Migrations are numbered and idempotent: PostgreSQL records them in `vc_schema_migrations`, SQLite in `PRAGMA user_version`. They run automatically at start-up; a v0.1 database is upgraded in place.

## 4. Calibration

Offline, from labelled pairs `(prompt_a, prompt_b, same_answer?)`:

1. Score each pair as the proxy would (guards applied; vetoed pairs get −1).
2. Scan τ from high to low. At each τ, count served pairs n and wrong ones k among all N pairs.
3. Compute the one-sided 95 % Clopper-Pearson upper bound U(k, N). Stop at the first τ with U > ε (fixed-sequence testing, as in Learn-then-Test). Return the last passing τ. If none passes, τ = 1 (exact-only), which fails safe.

`python -m veracache.cli calibrate pairs.csv --out results/calibration.json` does this for any domain. The table records the embedding model (and verifier); the proxy ignores a table made for a different model.

## 5. Failure modes and how they are handled

| Failure | Behaviour |
|---|---|
| Embedder or store error during lookup | Fail open: log, mark `BYPASS reason=cache_error`, call the LLM |
| Store error while saving | Logged; the client still gets the answer |
| Upstream unreachable | HTTP 502 `upstream_error`; counted in `veracache_upstream_errors_total` |
| Upstream returns an error | Status and body passed through unchanged; nothing cached |
| Stream breaks mid-way | Client sees the partial stream; the partial answer is **not** cached |
| Invalid configuration | Start-up fails with a clear validation message |
| Calibration file for a different model | Ignored with a warning; `DEFAULT_THRESHOLD` used |
| Stale answers | TTL (`CACHE_TTL_SECONDS`), time-sensitive prompts never cached, invalidation by tenant/tag |
| Shutdown (SIGTERM) | `/ready` turns 503, in-flight requests finish (20 s grace), pools closed |

## 6. Security

- Binds to `127.0.0.1` by default. Put it behind a reverse proxy with TLS for remote access.
- Client auth with per-tenant API keys (`API_KEYS=key:tenant,...`, minimum 8 characters). Tenants cannot read each other's entries.
- Admin endpoints (`/admin/*`) need `X-Admin-Token` when `ADMIN_TOKEN` is set, otherwise localhost only. `/admin/recent` (prompt text) is admin-only; `/metrics` contains aggregates only.
- No secrets are logged; `.env` is git-ignored; the upstream key is server-side only.
- Request size limit (`MAX_BODY_BYTES`), per-tenant rate limit.

## 7. Scaling

- One process handles CPU embedding (~5–15 ms per prompt for MiniLM) plus I/O; run several Uvicorn workers or replicas behind a load balancer. With pgvector all replicas share one cache. SQLite and memory stores are single-process.
- Rate-limit buckets and metrics are per process; with several replicas, scrape each replica and set the per-replica limit accordingly.
- pgvector HNSW keeps lookups sub-linear; `MAX_ENTRIES` bounds table size.
- The verifier adds one cross-encoder pass over ≤ k candidates per non-exact lookup (measured numbers in RESULTS.md).

## 8. Configuration reference

See `.env.example`; every variable is documented there. The most important ones:

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | `postgresql://…` | `postgresql://`, `sqlite:///file.db` or `memory://` |
| `UPSTREAM_BASE_URL` | `http://127.0.0.1:11434/v1` | any OpenAI-compatible server |
| `ERROR_BUDGET` | `0.02` | default ε |
| `VERIFIER` | empty | `cross-encoder` to enable the verifier |
| `API_KEYS` | empty | `key:tenant,...` |
| `RATE_LIMIT_RPM` / `RATE_LIMIT_BURST` | `0` | per-tenant limit |
| `MAX_ENTRIES` | `0` | LRU size cap |
| `CACHE_TTL_SECONDS` | `86400` | entry lifetime |
| `ADMIN_TOKEN` | empty | protects `/admin/*` |
