"""Error-bounded threshold calibration.

Given labelled calibration samples (cosine similarity of a query to its best
cached candidate, and whether that candidate has the same intent) we want the
*lowest* similarity threshold t (=> most cache hits) such that the error rate
is below a user-chosen budget epsilon *with statistical confidence*.

Two error definitions are supported:

* ``per_request`` (default, as in vCache):  ERR(t) = FP(t) / N
  - the fraction of all requests that would receive a wrong cached answer;
* ``conditional``:  FHR(t) = FP(t) / (TP(t) + FP(t))
  - the fraction of *served cache hits* that are wrong (much stricter).

We use a one-sided (1-delta) upper confidence bound on FHR(t)
(Clopper-Pearson exact or Wilson score) and a fixed-sequence test: thresholds
are scanned from strict to lenient and we stop at the first threshold whose
upper bound exceeds the budget (Learn-then-Test, Angelopoulos et al. 2021).
Under exchangeability between calibration and live traffic this controls the
probability that the chosen threshold violates the budget at <= delta.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import beta, norm


def clopper_pearson_upper(k: int, n: int, confidence: float = 0.95) -> float:
    """Exact one-sided upper bound for a binomial proportion k/n."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(confidence, k + 1, n - k))


def wilson_upper(k: int, n: int, confidence: float = 0.95) -> float:
    """One-sided Wilson score upper bound for a binomial proportion k/n."""
    if n <= 0:
        return 1.0
    z = norm.ppf(confidence)
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float(min(1.0, (centre + margin) / denom))


BOUNDS = {"clopper_pearson": clopper_pearson_upper, "wilson": wilson_upper}


@dataclass
class CalibrationResult:
    threshold: float
    budget: float
    confidence: float
    method: str
    n_hits: int  # calibration pairs with sim >= threshold
    n_false_hits: int
    empirical_error: float
    upper_bound_error: float
    hit_rate: float  # fraction of all calibration pairs that would hit
    recall: float  # fraction of same-intent pairs that would hit
    feasible: bool
    n_pairs: int
    target: str = "per_request"

    def to_dict(self) -> dict:
        return asdict(self)


def default_grid(lo: float = 0.50, hi: float = 0.995, step: float = 0.005) -> np.ndarray:
    return np.round(np.arange(hi, lo - 1e-9, -step), 4)  # strict -> lenient


def calibrate(
    scores: Sequence[float],
    same: Sequence[bool],
    budget: float,
    confidence: float = 0.95,
    method: str = "clopper_pearson",
    grid: Iterable[float] | None = None,
    min_hits: int = 20,
    target: str = "per_request",
) -> CalibrationResult:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(same, dtype=bool)
    if s.shape != y.shape or s.size == 0:
        raise ValueError("scores and labels must be non-empty and the same length")
    upper = BOUNDS[method]
    grid = np.sort(np.asarray(list(grid) if grid is not None else default_grid()))[::-1]
    n_pos = max(int(y.sum()), 1)

    best = None
    for t in grid:
        hit = s >= t
        n = int(hit.sum())
        if n < min_hits:
            continue  # too little evidence at this threshold; keep scanning
        k = int((hit & ~y).sum())
        ub = upper(k, n if target == "conditional" else int(s.size), confidence)
        if ub > budget:
            break  # fixed-sequence test: first failure ends the scan
        emp = k / n if target == "conditional" else k / s.size
        best = CalibrationResult(
            float(t),
            budget,
            confidence,
            method,
            n,
            k,
            emp,
            ub,
            n / s.size,
            int((hit & y).sum()) / n_pos,
            True,
            int(s.size),
            target,
        )
    if best is None:  # budget unattainable -> never serve semantic hits
        return CalibrationResult(1.0, budget, confidence, method, 0, 0, 0.0, 1.0, 0.0, 0.0, False, int(s.size), target)
    return best


def stream_samples(emb, intents, namespaces=None, prompts=None, use_guards: bool = True, directional: bool = True):
    """Turn a labelled request stream into calibration samples.

    For every request (except exact repeats, which the exact-match layer serves)
    take the most similar *earlier* request that passes the guards; the sample is
    (similarity, same_intent).  This mirrors what the proxy sees online.
    """
    from . import guards as G
    from .cache import normalise_prompt

    emb = np.asarray(emb, dtype=np.float32)
    sims, same = [], []
    seen: set[str] = set()
    for i in range(len(intents)):
        key = normalise_prompt(prompts[i]) if prompts is not None else str(i)
        if key in seen:
            continue
        if i > 0:
            sc = emb[:i] @ emb[i]
            best, ok = -1.0, False
            for j in np.argsort(-sc)[:5]:
                if namespaces is not None and namespaces[j] != namespaces[i]:
                    continue
                if use_guards and prompts is not None and not G.check_hit(prompts[i], prompts[j], directional).ok:
                    continue
                best, ok = float(sc[j]), intents[j] == intents[i]
                break
            if best > -1:
                sims.append(best)
                same.append(ok)
        seen.add(key)
    return np.array(sims), np.array(same, dtype=bool)


def sweep(scores: Sequence[float], same: Sequence[bool], thresholds: Iterable[float]) -> list[dict]:
    """Metrics at each threshold, used for charts/tables."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(same, dtype=bool)
    rows = []
    for t in thresholds:
        hit = s >= t
        n = int(hit.sum())
        tp = int((hit & y).sum())
        fp = n - tp
        rows.append(
            {
                "threshold": round(float(t), 4),
                "hit_rate": n / s.size,
                "false_hit_rate": fp / n if n else 0.0,  # wrong among served hits
                "precision": tp / n if n else 1.0,
                "recall": tp / max(int(y.sum()), 1),
                "wrong_per_request": fp / s.size,
                "n_hits": n,
                "n_false_hits": fp,
            }
        )
    return rows


@dataclass
class CalibrationTable:
    """Serialised calibration: budget -> threshold, optionally per category."""

    embed_model: str
    confidence: float
    method: str
    target: str = "per_request"
    budgets: dict[str, dict] = field(default_factory=dict)  # "0.02" -> {"global": res, "categories": {cat: res}}

    def threshold(self, budget: float, category: str | None = None) -> float | None:
        key = _bkey(budget)
        entry = self.budgets.get(key)
        if entry is None:  # fall back to the strictest budget not looser than requested
            keys = sorted((float(k) for k in self.budgets if float(k) <= budget), reverse=True)
            if not keys:
                return None
            entry = self.budgets[_bkey(keys[0])]
        if category and category in entry.get("categories", {}):
            return float(entry["categories"][category]["threshold"])
        return float(entry["global"]["threshold"])

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> CalibrationTable:
        return cls(**json.loads(Path(path).read_text()))


def _bkey(b: float) -> str:
    return f"{b:.4f}".rstrip("0").rstrip(".")


def build_table(
    scores: Sequence[float],
    same: Sequence[bool],
    budgets: Sequence[float],
    embed_model: str,
    categories: Sequence[str] | None = None,
    confidence: float = 0.95,
    method: str = "clopper_pearson",
    min_category_pairs: int = 200,
    target: str = "per_request",
) -> CalibrationTable:
    s, y = np.asarray(scores), np.asarray(same, dtype=bool)
    table = CalibrationTable(embed_model=embed_model, confidence=confidence, method=method, target=target)
    for b in budgets:
        entry = {"global": calibrate(s, y, b, confidence, method, target=target).to_dict(), "categories": {}}
        if categories is not None:
            c = np.asarray(categories)
            for cat in sorted(set(c.tolist())):
                m = c == cat
                if m.sum() >= min_category_pairs:
                    entry["categories"][cat] = calibrate(s[m], y[m], b, confidence, method, target=target).to_dict()
        table.budgets[_bkey(b)] = entry
    return table
