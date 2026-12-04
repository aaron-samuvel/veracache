# Changelog

All notable changes to VeraCache. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [0.2.1] - 2026-12-04

### Fixed
- Docker image starts fully offline (`HF_HUB_OFFLINE=1`; the embedder and verifier are baked in at build time).
- CI Docker smoke test read container logs from stdout only. It now checks the offline start, probes, that the verifier loaded and graceful shutdown.
- CI actions bumped to Node 24 versions (`actions/checkout@v5`, `actions/setup-python@v6`).

## [0.2.0] - 2026-12-04

### Added
- **Cross-encoder verifier** (`VERIFIER=cross-encoder`, `cross-encoder/quora-distilroberta-base`, int8 ONNX via
  onnxruntime, no PyTorch). Retrieval candidates above a cosine floor (`VERIFIER_MIN_SIMILARITY`, default 0.70)
  that pass the lexical guards are re-scored, and the verifier probability is calibrated with the same
  Clopper-Pearson procedure (`results/calibration_verifier.json`). If the model cannot load, the proxy falls back to
  cosine-only. On the held-out workload: 48.3 % hits at 0 wrong answers (ε = 1 %), compared with 46.9 % for v0.1 at ε = 2 %.
- **SSE streaming** (`stream: true`). Misses are streamed through and stored only after a complete `[DONE]`.
  Hits are replayed as OpenAI-style chunks.
- **Multi-tenancy and auth**: `API_KEYS=key:tenant,...`. Each tenant gets its own namespace and cannot see other tenants' entries.
- **Per-tenant rate limiting** (token bucket, `RATE_LIMIT_RPM`, `RATE_LIMIT_BURST`). Over the limit the proxy returns
  `429` with `Retry-After`.
- **Invalidation** by tenant and/or tag (`X-VeraCache-Tag` / category): `DELETE /admin/cache`, plus self-service
  `DELETE /v1/cache` for a tenant's own entries. `POST /admin/purge` removes expired rows.
- **Cache warming**: `POST /admin/import` (JSONL or a JSON array) and `GET /admin/export` (NDJSON). The importer skips
  duplicates and time-sensitive prompts.
- **LRU / size cap** (`MAX_ENTRIES`). Expired entries are evicted first, then the least recently used.
- **Prometheus metrics** at `/metrics/prometheus` (counters plus a latency histogram) and **dashboard** at `/dashboard`.
- **Python client** (`veracache.client.VeraCacheClient`) and **CLI** (`python -m veracache.cli` with stats, health, ask,
  entries, clear, import, export, purge and calibrate).
- **Probes**: `/live` (process), `/ready` (models loaded and store reachable; 503 while starting or draining), `/health` (deep, including upstream).
- **Schema migrations**: numbered and idempotent. PostgreSQL uses the `vc_schema_migrations` table and SQLite uses `PRAGMA user_version`.
  v0.1 databases upgrade in place.
- Request body limit (`MAX_BODY_BYTES` → 413), stricter config validation (the process refuses to start on invalid
  settings), and graceful shutdown that drains in-flight requests.
- `docs/research.md` (related work with citations), `docs/architecture.md` (system design, mermaid diagrams),
  `scripts/eval_verifier.py`, `scripts/live_feature_check.py` (every feature exercised against real processes).

### Changed
- `/metrics` no longer includes prompt text. Recent requests moved to the admin-only `/admin/recent`.
- Namespaces are tenant-prefixed (`tenant:hash`). Existing rows belong to the `default` tenant.
- Neutral, project-only wording in docs, site and licence (`VeraCache contributors`).

## [0.1.0] - 2026-12-04

### Added
- OpenAI-compatible caching proxy for local LLMs (Ollama). Exact layer, then embedding retrieval (pgvector HNSW,
  SQLite or memory), then lexical guards (numbers, entities, negation, antonyms, entity order). Time-sensitive bypass.
- Error-budget calibration: the lowest threshold whose 95 % Clopper-Pearson upper bound on the wrong-hit rate is ≤ ε
  (fixed-sequence scan). Per-budget and per-category tables.
- Experiments on QQP, PAWS and MRPC plus a held-out synthetic LLM workload, a live benchmark, and a GitHub Pages site with a replay demo.

[0.2.1]: https://github.com/aaron-samuvel/veracache/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/aaron-samuvel/veracache/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/aaron-samuvel/veracache/releases/tag/v0.1.0
