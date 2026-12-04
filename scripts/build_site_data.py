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
        "calibration_summary": pd.read_csv(RESULTS / "pairs_calibration_summary.csv").round(4).to_dict("records"),
        "strategies": pd.read_csv(RESULTS / "workload_strategies.csv")
        .round(4)
        .astype(object)
        .fillna("")
        .to_dict("records"),
        "workload_sweep": pd.read_csv(RESULTS / "workload_threshold_sweep.csv").round(4).to_dict("records"),
        "qqp_sweep": pd.read_csv(RESULTS / "pairs_sweep_qqp_guarded.csv").round(4).to_dict("records"),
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
    (SITE / "data" / "results.json").write_text(json.dumps(out, default=str))
    print("site data written:", {k: (len(v) if isinstance(v, list) else "obj") for k, v in out.items()})


if __name__ == "__main__":
    main()
