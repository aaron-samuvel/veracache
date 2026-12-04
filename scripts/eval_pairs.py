"""Offline pair-level evaluation + calibration (no LLM needed, fast on a laptop CPU).

For each labelled dataset we compute cosine similarity of every pair, then:
  1. sweep thresholds 0.70-0.98: hit rate, false-hit rate (FHR), precision, recall
     with and without the lexical guards;
  2. calibrate on a random 50% split for error budgets 1/2/5% (Clopper-Pearson 95%)
     and measure the realised FHR on the held-out 50%, repeated over many splits
     to estimate how often the budget is violated.
Writes results/pairs_*.csv, results/calibration.json (used by the proxy) and charts.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import DATA, RESULTS, embed_cached, embedder, save_json  # noqa: E402

from veracache import guards  # noqa: E402
from veracache.calibration import CalibrationTable, _bkey, calibrate, sweep  # noqa: E402

BUDGETS = [0.01, 0.02, 0.05]
THRESHOLDS = np.round(np.arange(0.70, 0.981, 0.01), 2)


def load(name):
    d = pd.read_csv(DATA / f"{name}.csv")
    ea = embed_cached(d.text_a.astype(str).tolist(), f"{name}_a")
    eb = embed_cached(d.text_b.astype(str).tolist(), f"{name}_b")
    d["sim"] = (ea * eb).sum(1)
    ta, tb = d.text_a.astype(str), d.text_b.astype(str)
    veto1 = np.array([not guards.check_hit(a, b, directional=False).ok for a, b in zip(ta, tb)])
    veto2 = np.array([not guards.check_hit(a, b).ok for a, b in zip(ta, tb)])
    d["sim_guarded_v1"] = np.where(veto1, -1.0, d.sim)  # a vetoed pair can never hit
    d["sim_guarded"] = np.where(veto2, -1.0, d.sim)
    return d


def split_eval(d, col, budgets, reps, seed):
    rng = np.random.default_rng(seed)
    rows = []
    s, y = d[col].to_numpy(), d.label.to_numpy().astype(bool)
    for r in range(reps):
        idx = rng.permutation(len(d))
        cal, test = idx[: len(d) // 2], idx[len(d) // 2 :]
        for b in budgets:
            res = calibrate(s[cal], y[cal], b, 0.95, "clopper_pearson", target="per_request")
            hit = s[test] >= res.threshold
            n, fp = int(hit.sum()), int((hit & ~y[test]).sum())
            rows.append(
                {
                    "rep": r,
                    "budget": b,
                    "threshold": res.threshold,
                    "feasible": res.feasible,
                    "cal_ucb": res.upper_bound_error,
                    "test_hit_rate": n / len(test),
                    "test_error_per_request": fp / len(test),
                    "test_fhr_among_hits": fp / n if n else 0.0,
                    "test_recall": int((hit & y[test]).sum()) / max(int(y[test].sum()), 1),
                    "violated": fp / len(test) > b,
                }
            )
    return pd.DataFrame(rows)


def chart(name, sw, swg, path, n):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(sw.threshold, sw.hit_rate, "-o", ms=3, label="hit rate")
    ax.plot(sw.threshold, sw.false_hit_rate, "-s", ms=3, label="false-hit rate (among hits)")
    ax.plot(sw.threshold, sw.wrong_per_request, "-^", ms=3, label="wrong answers per request")
    ax.plot(swg.threshold, swg.wrong_per_request, "--", label="wrong per request + guards")
    ax.plot(swg.threshold, swg.hit_rate, ":", label="hit rate + guards")
    for b in BUDGETS:
        ax.axhline(b, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("cosine similarity threshold")
    ax.set_ylabel("rate")
    ax.set_title(
        f"{name}: threshold vs hit / error rates (n={n} pairs, {embedder().model_name.split('/')[-1]})", fontsize=10
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="qqp,paws,mrpc,workload_pairs")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--calibrate-on", default="qqp", help="dataset used to write results/calibration.json")
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "charts").mkdir(exist_ok=True)
    summary, all_splits = {}, []
    data = {}
    for name in a.datasets.split(","):
        if not (DATA / f"{name}.csv").exists():
            print("skip", name)
            continue
        d = data[name] = load(name)
        sw = pd.DataFrame(sweep(d.sim, d.label.astype(bool), THRESHOLDS))
        swg = pd.DataFrame(sweep(d.sim_guarded, d.label.astype(bool), THRESHOLDS))
        sw.to_csv(RESULTS / f"pairs_sweep_{name}.csv", index=False)
        swg.to_csv(RESULTS / f"pairs_sweep_{name}_guarded.csv", index=False)
        chart(name, sw, swg, RESULTS / "charts" / f"threshold_{name}.png", len(d))
        for col, tag in (("sim", "plain"), ("sim_guarded_v1", "guards_v1"), ("sim_guarded", "guards_v2")):
            sp = split_eval(d, col, BUDGETS, a.reps, a.seed)
            sp["dataset"], sp["variant"] = name, tag
            all_splits.append(sp)
        summary[name] = {
            "pairs": len(d),
            "positives": int(d.label.sum()),
            "mean_sim_pos": float(d.sim[d.label == 1].mean()),
            "mean_sim_neg": float(d.sim[d.label == 0].mean()),
            "guard_v1_veto_rate_pos": float((d.sim_guarded_v1[d.label == 1] < 0).mean()),
            "guard_v1_veto_rate_neg": float((d.sim_guarded_v1[d.label == 0] < 0).mean()),
            "guard_v2_veto_rate_pos": float((d.sim_guarded[d.label == 1] < 0).mean()),
            "guard_v2_veto_rate_neg": float((d.sim_guarded[d.label == 0] < 0).mean()),
        }
        print(name, summary[name])
    sp = pd.concat(all_splits)
    sp.to_csv(RESULTS / "pairs_calibration_splits.csv", index=False)
    agg = (
        sp.groupby(["dataset", "variant", "budget"])
        .agg(
            threshold_mean=("threshold", "mean"),
            threshold_std=("threshold", "std"),
            feasible_rate=("feasible", "mean"),
            test_hit_rate=("test_hit_rate", "mean"),
            test_err_mean=("test_error_per_request", "mean"),
            test_err_p95=("test_error_per_request", lambda x: np.percentile(x, 95)),
            test_fhr_among_hits=("test_fhr_among_hits", "mean"),
            test_recall=("test_recall", "mean"),
            violation_rate=("violated", "mean"),
        )
        .reset_index()
    )
    agg.to_csv(RESULTS / "pairs_calibration_summary.csv", index=False)
    print(agg.round(4).to_string())

    # --- calibration table for the proxy: global from --calibrate-on (guarded scores,
    #     because the proxy applies guards), per-category from the workload calibration families
    d = data[a.calibrate_on]
    table = CalibrationTable(
        embed_model=embedder().model_name, confidence=0.95, method="clopper_pearson", target="per_request"
    )
    for b in BUDGETS:
        table.budgets[_bkey(b)] = {
            "global": calibrate(d.sim_guarded, d.label.astype(bool), b).to_dict(),
            "categories": {},
            "source": f"{a.calibrate_on} ({len(d)} pairs, guarded)",
        }
    table.save(RESULTS / "calibration.json")
    summary["calibration"] = {
        k: {"global": v["global"]["threshold"], "categories": {c: x["threshold"] for c, x in v["categories"].items()}}
        for k, v in table.budgets.items()
    }
    summary["embed_model"] = embedder().model_name
    save_json(summary, RESULTS / "pairs_summary.json")
    print(summary["calibration"])


if __name__ == "__main__":
    main()
