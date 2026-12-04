"""v0.2 experiment: bi-encoder retrieval + cross-encoder verification, calibrated with Clopper-Pearson.

Compares against the v0.1 decision rule (cosine threshold + guards) on exactly the same held-out
workload test stream (odd families, 211 requests) and the same QQP calibration data.
Writes results/verifier_*.csv|json. Verifier scores are cached in data/ so reruns are fast.
"""

from __future__ import annotations

import argparse
import hashlib
import time

import numpy as np
import pandas as pd
from common import DATA, RESULTS, embed_cached, save_json
from simulate_workload import summarise

from veracache import guards
from veracache.cache import SemanticCache, prompt_hash
from veracache.calibration import calibrate
from veracache.store import MemoryStore
from veracache.verifier import CrossEncoderVerifier

BUDGETS = [0.01, 0.02, 0.05]


class CachedVerifier:
    """Wraps a verifier with a dict cache and counts real model calls + time (for latency reporting)."""

    def __init__(self, v):
        self.v, self.memo, self.calls, self.seconds = v, {}, 0, 0.0
        self.model_name = v.model_name

    def score(self, pairs):
        todo = [p for p in pairs if p not in self.memo]
        if todo:
            t = time.perf_counter()
            for p, s in zip(todo, self.v.score(todo)):
                self.memo[p] = float(s)
            self.seconds += time.perf_counter() - t
            self.calls += len(todo)
        return np.array([self.memo[p] for p in pairs])


def pair_scores(v, name, floor):
    d = pd.read_csv(DATA / f"{name}.csv")
    a, b = d.text_a.astype(str).tolist(), d.text_b.astype(str).tolist()
    sim = (embed_cached(a, f"{name}_a") * embed_cached(b, f"{name}_b")).sum(1)
    key = hashlib.sha1((v.model_name + name).encode()).hexdigest()[:8]
    f = DATA / f"verifier_{name}_{key}.npy"
    if f.exists():
        ce = np.load(f)
    else:
        t = time.perf_counter()
        ce = v.score(list(zip(a, b)))
        print(f"{name}: scored {len(a)} pairs in {time.perf_counter() - t:.1f}s", flush=True)
        np.save(f, ce)
    veto = np.array([not guards.check_hit(x, y).ok for x, y in zip(a, b)])
    d["sim"], d["ce"] = sim, ce
    d["sim_guarded"] = np.where(veto, -1.0, sim)
    d["ce_guarded"] = np.where(veto | (sim < floor), -1.0, ce)
    return d


def replay(df, emb, threshold, verifier=None, floor=0.70):
    store = MemoryStore(emb.shape[1])
    cache = SemanticCache(store, "semantic", True, top_k=3, verifier=verifier, min_similarity=floor)
    out = []
    for i, r in enumerate(df.itertuples()):
        d = cache.lookup("ns", r.prompt, emb[i], threshold)
        if d.hit:
            out.append((d.status, d.entry.response["intent"] == r.intent, d.similarity, d.entry.prompt))
        else:
            if d.status == "MISS":
                store.add("ns", r.prompt, prompt_hash(r.prompt), emb[i], {"intent": r.intent})
            out.append((d.status, None, d.similarity, None))
    return pd.DataFrame(out, columns=["status", "correct", "similarity", "matched"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cross-encoder/quora-distilroberta-base")
    ap.add_argument("--onnx-file", default="onnx/model_quint8_avx2.onnx")
    ap.add_argument("--floor", type=float, default=0.70, help="cosine retrieval floor (fixed a priori)")
    ap.add_argument("--reps", type=int, default=50)
    a = ap.parse_args()
    v = CachedVerifier(CrossEncoderVerifier(a.model, a.onnx_file))

    # ---- pair-level study (same 50 random splits protocol as v0.1) -------------------------
    rows, cal_tables = [], {}
    for name in ("qqp", "paws", "mrpc"):
        d = pair_scores(v.v, name, a.floor)
        y = d.label.astype(bool).to_numpy()
        rng = np.random.default_rng(7)
        for col in ("sim_guarded", "ce_guarded"):
            s = d[col].to_numpy()
            for r in range(a.reps):
                idx = rng.permutation(len(d))
                cal, test = idx[: len(d) // 2], idx[len(d) // 2 :]
                for b in BUDGETS:
                    res = calibrate(s[cal], y[cal], b)
                    hit = s[test] >= res.threshold
                    rows.append(
                        {
                            "dataset": name,
                            "scorer": col,
                            "budget": b,
                            "rep": r,
                            "threshold": res.threshold,
                            "hit_rate": hit.mean(),
                            "error": (hit & ~y[test]).mean(),
                            "violated": (hit & ~y[test]).mean() > b,
                            "recall": (hit & y[test]).sum() / max(y[test].sum(), 1),
                        }
                    )
        cal_tables[name] = {b: calibrate(d.ce_guarded.to_numpy(), y, b) for b in BUDGETS}
        if name == "qqp":  # the table the proxy loads when VERIFIER=cross-encoder
            from common import embedder

            from veracache.app import calibration_key
            from veracache.calibration import build_table

            t = build_table(d.ce_guarded.to_numpy(), y, BUDGETS, calibration_key(embedder().model_name, v))
            for k in t.budgets:
                t.budgets[k]["source"] = f"qqp ({len(d)} pairs, guards + cosine floor {a.floor}, cross-encoder)"
            t.save(RESULTS / "calibration_verifier.json")
    sp = pd.DataFrame(rows)
    sp.to_csv(RESULTS / "verifier_pairs_splits.csv", index=False)
    agg = (
        sp.groupby(["dataset", "scorer", "budget"])
        .agg(
            threshold=("threshold", "mean"),
            hit_rate=("hit_rate", "mean"),
            error=("error", "mean"),
            error_p95=("error", lambda x: np.percentile(x, 95)),
            violation_rate=("violated", "mean"),
            recall=("recall", "mean"),
        )
        .reset_index()
    )
    agg.to_csv(RESULTS / "verifier_pairs_summary.csv", index=False)
    print(agg.round(4).to_string(index=False))

    # ---- held-out workload: v0.1 rule vs v0.2 verified rule -------------------------------
    wl = pd.read_csv(DATA / "workload_stream.csv")
    emb = embed_cached(wl.prompt.tolist(), "workload_stream")
    is_cal = (wl.family >= 0) & (wl.family % 2 == 0)
    test, etest = wl[~is_cal].reset_index(drop=True), emb[~is_cal.values]
    cal, ecal = wl[is_cal].reset_index(drop=True), emb[is_cal.values]
    import json

    tokens = {}
    tf = RESULTS / "llm_tokens.json"
    if tf.exists():
        tokens = {k: tuple(x) for k, x in json.loads(tf.read_text()).items()}
    qqp_v1 = pd.read_csv(DATA / "qqp.csv")
    d = pair_scores(v.v, "qqp", a.floor)
    out = []
    for b in BUDGETS:
        t1 = calibrate(d.sim_guarded.to_numpy(), d.label.astype(bool).to_numpy(), b).threshold
        r = summarise(f"v0.1_cosine_qqp_eps{b:g}", test, replay(test, etest, t1), tokens)
        out.append({**r, "threshold": t1, "calibrated_on": "qqp", "decision": "cosine+guards"})
        for src in ("qqp", "mrpc", "paws"):
            c = cal_tables[src][b]
            t2 = c.threshold if c.feasible else 1.01
            v.calls, v.seconds = 0, 0.0
            res = replay(test, etest, t2, verifier=v, floor=a.floor)
            r = summarise(f"v0.2_verifier_{src}_eps{b:g}", test, res, tokens)
            out.append(
                {
                    **r,
                    "threshold": t2,
                    "calibrated_on": src,
                    "decision": "cosine floor+guards+cross-encoder",
                    "feasible": c.feasible,
                    "verifier_pairs_scored": v.calls,
                }
            )
    # workload-calibration stream as calibration source (independent of the verifier's training data)
    from veracache.calibration import stream_samples

    s_cal, y_cal = stream_samples(ecal, cal.intent.tolist(), prompts=cal.prompt.tolist(), use_guards=True)
    for b in BUDGETS:
        out.append(
            {
                **summarise(
                    f"v0.1_cosine_wl_eps{b:g}",
                    test,
                    replay(test, etest, calibrate(s_cal, y_cal, b, min_hits=10).threshold),
                    tokens,
                ),
                "calibrated_on": "workload_cal",
            }
        )
    o = pd.DataFrame(out)
    o.to_csv(RESULTS / "verifier_workload.csv", index=False)
    print(
        o[["strategy", "threshold", "hit_rate", "false_hits", "wrong_per_request", "llm_calls"]]
        .round(4)
        .to_string(index=False)
    )
    # verifier latency on the workload (real CPU timing over fresh pairs)
    vv = CrossEncoderVerifier(a.model, a.onnx_file)
    pairs = [(x, y) for x, y in zip(test.prompt[:-1], test.prompt[1:])][:100]
    vv.score(pairs[:4])
    lat = []
    for p in pairs:
        t = time.perf_counter()
        vv.score([p, p, p])  # top-3 candidates, as in the proxy
        lat.append((time.perf_counter() - t) * 1000)
    save_json(
        {
            "floor": a.floor,
            "model": v.model_name,
            "verifier_ms_top3_p50": float(np.percentile(lat, 50)),
            "verifier_ms_top3_p95": float(np.percentile(lat, 95)),
            "qqp_thresholds": {str(b): cal_tables["qqp"][b].threshold for b in BUDGETS},
        },
        RESULTS / "verifier_summary.json",
    )
    del qqp_v1


if __name__ == "__main__":
    main()
