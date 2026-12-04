"""VeraCache command-line tool.

    python -m veracache.cli stats                      # hit rate, latency, savings
    python -m veracache.cli ask "What is a mutex?"     # one request through the cache
    python -m veracache.cli entries --tenant shop
    python -m veracache.cli clear [--tenant T] [--category C]
    python -m veracache.cli import warm.jsonl          # cache warming
    python -m veracache.cli export backup.jsonl
    python -m veracache.cli purge
    python -m veracache.cli calibrate pairs.csv --out results/calibration.json [--budgets 0.01,0.02,0.05]

Connection settings: --url (default $VERACACHE_URL or http://127.0.0.1:8000), --api-key ($VERACACHE_API_KEY),
--admin-token ($VERACACHE_ADMIN_TOKEN or $ADMIN_TOKEN).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .client import VeraCacheClient, VeraCacheError


def _print(obj):
    print(json.dumps(obj, indent=2, default=str))


def calibrate_pairs(
    path: str,
    out: str,
    budgets: list[float],
    use_guards: bool = True,
    embedder=None,
    verifier=None,
    min_similarity: float = 0.70,
    confidence: float = 0.95,
) -> dict:
    """Build a calibration file from labelled prompt pairs (CSV columns: text_a, text_b, label[1=same answer])."""
    import csv

    import numpy as np

    from . import guards
    from .calibration import build_table
    from .config import get_settings
    from .embeddings import make_embedder

    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"text_a", "text_b", "label"} <= set(rows[0]):
        raise SystemExit("CSV needs columns text_a, text_b, label")
    a, b = [r["text_a"] for r in rows], [r["text_b"] for r in rows]
    y = np.array([str(r["label"]).strip() in ("1", "true", "True", "yes") for r in rows])
    s = get_settings()
    emb = embedder or make_embedder(s.embed_backend, s.embed_model, s.ollama_url)
    sim = (np.asarray(emb.embed(a)) * np.asarray(emb.embed(b))).sum(1)
    veto = np.array([use_guards and not guards.check_hit(x, z).ok for x, z in zip(a, b)])
    key = emb.model_name
    if verifier is not None:
        score = np.where(veto | (sim < min_similarity), -1.0, verifier.score(list(zip(a, b))))
        key = f"{emb.model_name}|verifier={verifier.model_name}"
    else:
        score = np.where(veto, -1.0, sim)
    table = build_table(score, y, budgets, key, confidence=confidence)
    table.save(out)
    return {
        "pairs": len(rows),
        "positives": int(y.sum()),
        "calibration_key": key,
        "thresholds": {k: v["global"]["threshold"] for k, v in table.budgets.items()},
        "feasible": {k: v["global"]["feasible"] for k, v in table.budgets.items()},
        "written": out,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog="veracache", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--url", default=os.getenv("VERACACHE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--api-key", default=os.getenv("VERACACHE_API_KEY", ""))
    ap.add_argument("--admin-token", default=os.getenv("VERACACHE_ADMIN_TOKEN", os.getenv("ADMIN_TOKEN", "")))
    ap.add_argument("--tenant-header", default="", help="X-VeraCache-Tenant when the proxy has no API keys")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats")
    sub.add_parser("health")
    p = sub.add_parser("ask")
    p.add_argument("prompt")
    p.add_argument("--model")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--max-tokens", type=int, default=256)
    p = sub.add_parser("entries")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--tenant")
    p.add_argument("--category")
    p = sub.add_parser("clear")
    p.add_argument("--tenant")
    p.add_argument("--category")
    p.add_argument("--yes", action="store_true", help="required to clear everything (no filter)")
    p = sub.add_parser("import")
    p.add_argument("file")
    p = sub.add_parser("export")
    p.add_argument("file")
    p.add_argument("--tenant")
    sub.add_parser("purge")
    p = sub.add_parser("calibrate")
    p.add_argument("pairs_csv")
    p.add_argument("--out", default="results/calibration.json")
    p.add_argument("--budgets", default="0.01,0.02,0.05")
    p.add_argument("--no-guards", action="store_true")
    p.add_argument("--verifier", default="", help="e.g. cross-encoder (calibrates the verifier score instead)")
    a = ap.parse_args(argv)

    if a.cmd == "calibrate":
        from .verifier import make_verifier

        _print(
            calibrate_pairs(
                a.pairs_csv,
                a.out,
                [float(x) for x in a.budgets.split(",")],
                not a.no_guards,
                verifier=make_verifier(a.verifier),
            )
        )
        return 0
    c = VeraCacheClient(a.url, a.api_key, a.admin_token, a.tenant_header)
    try:
        if a.cmd == "stats":
            _print(c.stats())
        elif a.cmd == "health":
            _print(c.health())
        elif a.cmd == "ask":
            if a.stream:
                for d in c.stream(a.prompt, max_tokens=a.max_tokens, **({"model": a.model} if a.model else {})):
                    print(d, end="", flush=True)
                print()
            else:
                r = c.chat(a.prompt, model=a.model, max_tokens=a.max_tokens)
                print(r.text)
                print(f"[{r.cache_status} similarity={r.similarity} latency={r.latency_ms} ms]", file=sys.stderr)
        elif a.cmd == "entries":
            _print(c.entries(a.limit, a.tenant, a.category))
        elif a.cmd == "clear":
            if not (a.tenant or a.category or a.yes):
                print("refusing to clear the whole cache without --yes", file=sys.stderr)
                return 2
            _print(c.clear(a.tenant, a.category))
        elif a.cmd == "import":
            _print(c.import_file(a.file))
        elif a.cmd == "export":
            print(f"exported {c.export_file(a.file, a.tenant)} entries to {a.file}")
        elif a.cmd == "purge":
            _print(c.purge())
    except VeraCacheError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # connection errors etc.
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    finally:
        c.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
