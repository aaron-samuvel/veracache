# Contributing to VeraCache

Thanks for your interest. VeraCache is an error-bounded semantic caching
proxy for OpenAI-compatible LLM APIs; contributions that keep the
calibration story honest are especially welcome.

## Before you start

- Open an issue first for anything larger than a small fix, so the
  approach can be agreed before code is written.
- Read `docs/architecture.md` and `docs/research.md` for the design and
  the error-budget method (Clopper-Pearson bound, fixed-sequence testing).

## Development

```bash
bash scripts/setup.sh --dev   # or: make setup (add --with-postgres for pgvector)
make test                     # pytest -q
make lint                     # ruff check + ruff format --check
```

- Keep changes small and focused; one concern per pull request.
- Add or update tests for behaviour you change, and make sure CI passes
  (ruff and pytest on Python 3.12 and 3.13, plus the Docker build).
- Do not commit secrets, `.env` files, or model weights.
- If you change caching, guard or calibration logic, update `RESULTS.md`
  or the relevant docs with how the numbers were produced — no
  unverified claims. A cache hit that serves the wrong answer is the
  failure mode this project exists to bound, so say how your change
  affects the wrong-hit rate.

## Pull requests

Describe what changed, why, and how you verified it. Link the issue it
closes where one exists.
