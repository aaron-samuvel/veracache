"""End-to-end benchmark against the RUNNING proxy (real embeddings, real pgvector/SQLite, real Ollama).

Phase A  baseline : every request sent with X-VeraCache-Bypass (= no cache), measures LLM latency/tokens
Phase B  veracache: same stream, cache cleared first, calibrated threshold for --budget
Writes results/bench_*.csv/json, results/llm_tokens.json and a latency chart.
"""

from __future__ import annotations

import argparse
import json
import time

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import DATA, RESULTS, save_json  # noqa: E402


def send(c, prompt, headers, max_tokens):
    t = time.perf_counter()
    r = c.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0},
        headers=headers,
    )
    wall = (time.perf_counter() - t) * 1000
    r.raise_for_status()
    j = r.json()
    u = j.get("usage") or {}
    return {
        "status": j["veracache"]["status"],
        "similarity": j["veracache"]["similarity"],
        "threshold": j["veracache"]["threshold"],
        "reason": j["veracache"]["reason"],
        "matched": j["veracache"]["matched_prompt"],
        "server_ms": j["veracache"]["latency_ms"],
        "verifier_score": j["veracache"].get("verifier_score"),
        "client_ms": wall,
        "prompt_tokens": u.get("prompt_tokens", 0),
        "completion_tokens": u.get("completion_tokens", 0),
    }


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--budget", type=float, default=0.02)
    ap.add_argument("--limit", type=int, default=0, help="only the first N requests (laptop quick run)")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--out", default="bench", help="output prefix in results/ (v0.1 used 'bench')")
    a = ap.parse_args()
    wl = pd.read_csv(DATA / "workload_stream.csv")
    test = wl[~((wl.family >= 0) & (wl.family % 2 == 0))].reset_index(drop=True)  # held-out families
    if a.limit:
        test = test.head(a.limit)
    intent_of = dict(zip(wl.prompt, wl.intent))
    c = httpx.Client(base_url=a.url, timeout=600)
    health = c.get("/health").json()
    print("health", health)
    rows = []
    phases = [] if a.skip_baseline else [("baseline_no_cache", {"X-VeraCache-Bypass": "1"})]
    phases.append(("veracache", {"X-VeraCache-Error-Budget": str(a.budget)}))
    for phase, hdr in phases:
        c.delete("/admin/cache")
        t0 = time.perf_counter()
        for i, r in enumerate(test.itertuples()):
            x = send(c, r.prompt, hdr, a.max_tokens)
            x.update(phase=phase, i=i, prompt=r.prompt, intent=r.intent, category=r.category)
            x["correct"] = (intent_of.get(x["matched"]) == r.intent) if x["status"].startswith("HIT") else None
            rows.append(x)
            if i % 25 == 0:
                print(phase, i, x["status"], round(x["client_ms"]), flush=True)
        print(phase, "wall s", round(time.perf_counter() - t0, 1))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"{a.out}_requests.csv", index=False)
    tok = {}
    for r in df[(df.prompt_tokens > 0) & ~df.status.str.startswith("HIT")].itertuples():
        tok.setdefault(r.prompt, (int(r.prompt_tokens), int(r.completion_tokens)))
    if tok and a.out == "bench":
        (RESULTS / "llm_tokens.json").write_text(json.dumps(tok, indent=1))
    metrics = c.get("/metrics").json()

    summary = {
        "health": health,
        "budget": a.budget,
        "requests_per_phase": len(test),
        "max_tokens": a.max_tokens,
        "proxy_metrics_after_run": metrics,
        "phases": {},
    }
    for phase, g in df.groupby("phase"):
        hit = g.status.str.startswith("HIT")
        wrong = hit & (g.correct == False)  # noqa: E712
        s = {
            "requests": len(g),
            "hit_rate": float(hit.mean()),
            "exact_hits": int((g.status == "HIT_EXACT").sum()),
            "semantic_hits": int((g.status == "HIT_SEMANTIC").sum()),
            "bypass": int((g.status == "BYPASS").sum()),
            "false_hits": int(wrong.sum()),
            "wrong_per_request": float(wrong.mean()),
            "total_client_s": float(g.client_ms.sum() / 1000),
            "latency_all_ms": {
                "p50": pct(g.client_ms, 50),
                "p95": pct(g.client_ms, 95),
                "mean": float(g.client_ms.mean()),
            },
            "latency_hit_ms": {"p50": pct(g.client_ms[hit], 50), "p95": pct(g.client_ms[hit], 95), "n": int(hit.sum())},
            "latency_miss_ms": {
                "p50": pct(g.client_ms[~hit], 50),
                "p95": pct(g.client_ms[~hit], 95),
                "n": int((~hit).sum()),
            },
            "llm_tokens_used": int(g.prompt_tokens[~hit].sum() + g.completion_tokens[~hit].sum()),
        }
        summary["phases"][phase] = s
    if "baseline_no_cache" in summary["phases"]:
        b, v = summary["phases"]["baseline_no_cache"], summary["phases"]["veracache"]
        summary["time_saved_pct"] = 100 * (1 - v["total_client_s"] / b["total_client_s"])
        summary["tokens_saved_pct"] = 100 * (1 - v["llm_tokens_used"] / max(b["llm_tokens_used"], 1))
    save_json(summary, RESULTS / f"{a.out}_summary.json")
    print(json.dumps({k: v for k, v in summary.items() if k != "proxy_metrics_after_run"}, indent=1, default=float))

    fig, ax = plt.subplots(figsize=(7, 4))
    groups, labels = [], []
    for phase, g in df.groupby("phase"):
        hit = g.status.str.startswith("HIT")
        if phase == "baseline_no_cache":
            groups.append(g.client_ms)
            labels.append(f"no cache (n={len(g)})")
        else:
            groups.append(g.client_ms[hit])
            labels.append(f"VeraCache hit (n={int(hit.sum())})")
            groups.append(g.client_ms[~hit])
            labels.append(f"VeraCache miss (n={int((~hit).sum())})")
    ax.boxplot(groups, tick_labels=labels, showfliers=True)
    ax.set_yscale("log")
    ax.set_ylabel("end-to-end latency (ms, log scale)")
    ax.set_title(f"Measured latency, {health.get('llm_model')} on CPU, store={health.get('store')}", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        RESULTS / "charts" / ("latency_distribution.png" if a.out == "bench" else f"latency_{a.out}.png"), dpi=130
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
