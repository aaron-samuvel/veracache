"""Copy REAL measured results into site/ for the static GitHub Pages site (no numbers are typed by hand)."""

from __future__ import annotations

import json
import shutil

import pandas as pd
from common import RESULTS, ROOT

SITE = ROOT / "site"


def main():
    (SITE / "data").mkdir(parents=True, exist_ok=True)
    (SITE / "assets").mkdir(parents=True, exist_ok=True)
    for png in (RESULTS / "charts").glob("*.png"):
        shutil.copy(png, SITE / "assets" / png.name)
    out = {
        "datasets": json.loads((RESULTS / "datasets.json").read_text()),
        "pairs_summary": json.loads((RESULTS / "pairs_summary.json").read_text()),
        "calibration_summary": pd.read_csv(RESULTS / "pairs_calibration_summary.csv").round(6).to_dict("records"),
        "strategies": pd.read_csv(RESULTS / "workload_strategies.csv")
        .round(6)
        .astype(object)
        .fillna("")
        .to_dict("records"),
        "workload_sweep": pd.read_csv(RESULTS / "workload_threshold_sweep.csv").round(6).to_dict("records"),
        "qqp_sweep": pd.read_csv(RESULTS / "pairs_sweep_qqp_guarded.csv").round(6).to_dict("records"),
        "workload_summary": json.loads((RESULTS / "workload_summary.json").read_text()),
    }
    bs = RESULTS / "bench_summary.json"
    if bs.exists():
        b = json.loads(bs.read_text())
        b.pop("proxy_metrics_after_run", None)
        out["bench"] = b
        req = pd.read_csv(RESULTS / "bench_requests.csv")
        cols = [
            "phase",
            "i",
            "prompt",
            "intent",
            "status",
            "similarity",
            "threshold",
            "reason",
            "matched",
            "client_ms",
            "correct",
        ]
        out["bench_requests"] = req[cols].round(3).astype(object).where(req[cols].notna(), None).to_dict("records")
    # v0.2: cross-encoder verifier (before vs after on the same held-out workload), pair study, live checks
    vw = RESULTS / "verifier_workload.csv"
    if vw.exists():
        out["verifier_workload"] = pd.read_csv(vw).round(6).astype(object).fillna("").to_dict("records")
        out["verifier_pairs"] = pd.read_csv(RESULTS / "verifier_pairs_summary.csv").round(6).to_dict("records")
        out["verifier_summary"] = json.loads((RESULTS / "verifier_summary.json").read_text())
    lf = RESULTS / "live_feature_check.json"
    if lf.exists():
        out["live_checks"] = json.loads(lf.read_text())
    b2 = RESULTS / "bench_v02_summary.json"
    if b2.exists():
        b = json.loads(b2.read_text())
        b.pop("proxy_metrics_after_run", None)
        out["bench_v02"] = b
        req = pd.read_csv(RESULTS / "bench_v02_requests.csv")
        cols2 = [c for c in cols + ["verifier_score"] if c in req.columns]
        out["bench_v02_requests"] = (
            req[cols2].round(3).astype(object).where(req[cols2].notna(), None).to_dict("records")
        )
    (SITE / "data" / "results.json").write_text(json.dumps(out, default=str))
    print("site data written:", {k: (len(v) if isinstance(v, list) else "obj") for k, v in out.items()})


if __name__ == "__main__":
    main()
