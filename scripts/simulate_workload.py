"""Replay the labelled LLM-style workload against several caching strategies.

Uses the real embedding model and the real cache/guard code (veracache.cache)
with an in-memory store; the LLM is not needed because correctness is judged
from intent labels.  Families are split: even ids = calibration stream, odd ids =
held-out test stream (+ time-sensitive prompts).  Token savings use real token
counts measured by scripts/bench_proxy.py if results/llm_tokens.json exists.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import DATA, RESULTS, embed_cached, embedder, save_json  # noqa: E402

from veracache.cache import SemanticCache, prompt_hash  # noqa: E402
from veracache.calibration import CalibrationTable, _bkey, calibrate, stream_samples  # noqa: E402
from veracache.store import MemoryStore  # noqa: E402

BUDGETS = [0.01, 0.02, 0.05]
PRICE_IN, PRICE_OUT = 0.15, 0.60  # USD per 1M tokens, ASSUMED example (GPT-4o-mini-class list price)


def replay(df, emb, threshold, mode="semantic", use_guards=True, thresholds_by_cat=None, directional=True):
    store = MemoryStore(emb.shape[1])
    cache = SemanticCache(store, mode, use_guards, top_k=3, directional=directional)
    out = []
    for i, r in enumerate(df.itertuples()):
        t = (thresholds_by_cat or {}).get(r.category, threshold)
        d = cache.lookup("ns", r.prompt, emb[i], t)
        if d.hit:
            ok = d.entry.response["intent"] == r.intent
            out.append((d.status, ok, d.similarity, d.entry.prompt))
        else:
            if d.status == "MISS" and mode != "none":
                store.add("ns", r.prompt, prompt_hash(r.prompt), emb[i], {"intent": r.intent})
            out.append((d.status, None, d.similarity, None))
    return pd.DataFrame(out, columns=["status", "correct", "similarity", "matched"])


def summarise(name, df, res, tokens):
    n = len(df)
    hit = res.status.str.startswith("HIT")
    wrong = hit & (res.correct == False)  # noqa: E712
    saved_in = saved_out = 0
    if tokens:
        for p in df.prompt[hit.values]:
            t = tokens.get(p)
            if t:
                saved_in += t[0]
                saved_out += t[1]
    return {
        "strategy": name,
        "requests": n,
        "hits": int(hit.sum()),
        "exact_hits": int((res.status == "HIT_EXACT").sum()),
        "semantic_hits": int((res.status == "HIT_SEMANTIC").sum()),
        "bypassed": int((res.status == "BYPASS").sum()),
        "llm_calls": int((~hit).sum()),
        "hit_rate": hit.mean(),
        "false_hits": int(wrong.sum()),
        "wrong_per_request": wrong.sum() / n,
        "fhr_among_hits": wrong.sum() / hit.sum() if hit.sum() else 0.0,
        "precision": 1 - (wrong.sum() / hit.sum() if hit.sum() else 0.0),
        "tokens_saved_in": saved_in,
        "tokens_saved_out": saved_out,
        "est_cost_saved_usd": saved_in / 1e6 * PRICE_IN + saved_out / 1e6 * PRICE_OUT,
    }


def main():
    wl = pd.read_csv(DATA / "workload_stream.csv")
    emb_all = embed_cached(wl.prompt.tolist(), "workload_stream")
    is_cal = (wl.family >= 0) & (wl.family % 2 == 0)
    cal, test = wl[is_cal].reset_index(drop=True), wl[~is_cal].reset_index(drop=True)
    ecal, etest = emb_all[is_cal.values], emb_all[~is_cal.values]
    tokens = {}
    tf = RESULTS / "llm_tokens.json"
    if tf.exists():
        tokens = {k: tuple(v) for k, v in json.loads(tf.read_text()).items()}

    # calibration on the held-in workload stream (global + per category)
    s_cal, y_cal = stream_samples(ecal, cal.intent.tolist(), prompts=cal.prompt.tolist(), use_guards=True)
    wl_table = CalibrationTable(embed_model=embedder().model_name, confidence=0.95, method="clopper_pearson")
    cat_samples = {}
    for c, g in cal.groupby("category"):
        idx = g.index.to_numpy()
        cat_samples[c] = stream_samples(ecal[idx], g.intent.tolist(), prompts=g.prompt.tolist(), use_guards=True)
    for b in BUDGETS:
        entry = {
            "global": calibrate(s_cal, y_cal, b, min_hits=10).to_dict(),
            "categories": {},
            "source": f"workload calibration stream ({len(s_cal)} samples)",
        }
        for c, (sc, yc) in cat_samples.items():
            r = calibrate(sc, yc, b, min_hits=5)
            entry["categories"][c] = r.to_dict()
        wl_table.budgets[_bkey(b)] = entry
    wl_table.save(RESULTS / "calibration_workload.json")

    qqp_table = CalibrationTable.load(RESULTS / "calibration.json")
    qqp = pd.read_csv(RESULTS / "pairs_sweep_qqp.csv")  # unguarded sweep for the no-guard ablation
    qd = pd.read_csv(DATA / "qqp.csv")
    from common import embed_cached as ec

    qs = (ec(qd.text_a.astype(str).tolist(), "qqp_a") * ec(qd.text_b.astype(str).tolist(), "qqp_b")).sum(1)
    del qqp

    rows, details = [], {}
    strategies = [
        ("no_cache", dict(threshold=1.1, mode="none", use_guards=False)),
        ("exact_match", dict(threshold=1.1, mode="exact", use_guards=False)),
        ("semantic_fixed_0.80", dict(threshold=0.80, use_guards=False)),
        ("semantic_fixed_0.90", dict(threshold=0.90, use_guards=False)),
    ]
    for b in BUDGETS:
        strategies.append((f"veracache_qqp_eps{b:g}", dict(threshold=qqp_table.threshold(b), use_guards=True)))
    ql = qd.label.astype(bool).to_numpy()
    from veracache import guards as G

    v1 = np.array(
        [not G.check_hit(a, b, directional=False).ok for a, b in zip(qd.text_a.astype(str), qd.text_b.astype(str))]
    )
    for b in BUDGETS:
        t_plain = calibrate(qs, ql, b).threshold
        strategies.append((f"ablation_qqp_noguards_eps{b:g}", dict(threshold=t_plain, use_guards=False)))
        t_v1 = calibrate(np.where(v1, -1.0, qs), ql, b).threshold
        strategies.append((f"ablation_qqp_guardsv1_eps{b:g}", dict(threshold=t_v1, use_guards=True, directional=False)))
    for b in BUDGETS:
        strategies.append((f"veracache_wl_eps{b:g}", dict(threshold=wl_table.threshold(b), use_guards=True)))
        per_cat = {c: v["threshold"] for c, v in wl_table.budgets[_bkey(b)]["categories"].items()}
        strategies.append(
            (
                f"veracache_wl_percat_eps{b:g}",
                dict(threshold=wl_table.threshold(b), use_guards=True, thresholds_by_cat=per_cat),
            )
        )
    for name, kw in strategies:
        res = replay(test, etest, **kw)
        row = summarise(name, test, res, tokens)
        row["threshold"] = kw["threshold"] if kw["threshold"] <= 1 else None
        rows.append(row)
        details[name] = res
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "workload_strategies.csv", index=False)
    print(
        out[
            [
                "strategy",
                "threshold",
                "hit_rate",
                "wrong_per_request",
                "fhr_among_hits",
                "llm_calls",
                "est_cost_saved_usd",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    # threshold sweep on the test stream, with and without guards
    sw = []
    for t in np.round(np.arange(0.70, 0.981, 0.01), 2):
        for g in (False, True):
            r = summarise(f"t{t}", test, replay(test, etest, t, use_guards=g), tokens)
            sw.append(
                {"threshold": t, "guards": g, **{k: r[k] for k in ("hit_rate", "wrong_per_request", "fhr_among_hits")}}
            )
    sw = pd.DataFrame(sw)
    sw.to_csv(RESULTS / "workload_threshold_sweep.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for g, ls in ((False, "-"), (True, "--")):
        d = sw[sw.guards == g]
        lab = " + guards" if g else ""
        ax.plot(d.threshold, d.hit_rate, ls, marker="o", ms=3, label=f"hit rate{lab}")
        ax.plot(d.threshold, d.wrong_per_request, ls, marker="s", ms=3, label=f"wrong answers / request{lab}")
    for b in BUDGETS:
        ax.axhline(b, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("cosine similarity threshold")
    ax.set_ylabel("rate")
    ax.set_title(f"Workload test stream ({len(test)} requests): threshold vs hit / error", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "charts" / "threshold_workload_stream.png", dpi=130)
    plt.close(fig)

    # strategy comparison chart
    sel = out[
        out.strategy.isin(
            [
                "exact_match",
                "semantic_fixed_0.80",
                "semantic_fixed_0.90",
                "veracache_qqp_eps0.01",
                "veracache_qqp_eps0.02",
                "veracache_qqp_eps0.05",
                "veracache_wl_eps0.02",
                "veracache_wl_eps0.05",
            ]
        )
    ]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(sel))
    ax.bar(x - 0.2, sel.hit_rate, 0.4, label="hit rate")
    ax.bar(x + 0.2, sel.wrong_per_request, 0.4, label="wrong answers / request")
    ax.set_xticks(x, sel.strategy, rotation=30, ha="right", fontsize=8)
    ax.set_title(f"Strategies on held-out workload ({len(test)} requests)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "charts" / "strategies_workload.png", dpi=130)
    plt.close(fig)
    save_json(
        {
            "calibration_stream_samples": len(s_cal),
            "test_requests": len(test),
            "calibration_requests": len(cal),
            "price_assumption_usd_per_mtok": {"input": PRICE_IN, "output": PRICE_OUT},
            "tokens_source": "results/llm_tokens.json (measured)" if tokens else "not available",
            "workload_calibration": {
                k: {
                    "global": v["global"]["threshold"],
                    "categories": {c: x["threshold"] for c, x in v["categories"].items()},
                }
                for k, v in wl_table.budgets.items()
            },
        },
        RESULTS / "workload_summary.json",
    )


if __name__ == "__main__":
    main()
