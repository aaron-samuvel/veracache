from __future__ import annotations

import threading
from collections import Counter, deque

import numpy as np


class Metrics:
    def __init__(self, window: int = 5000):
        self.c = Counter()
        self.lat = {"hit": deque(maxlen=window), "miss": deque(maxlen=window), "bypass": deque(maxlen=window)}
        self.tokens_saved = {"prompt": 0, "completion": 0}
        self._lock = threading.Lock()

    def record(self, status: str, latency_ms: float, reason: str = "", saved=(0, 0)):
        kind = "hit" if status.startswith("HIT") else ("bypass" if status == "BYPASS" else "miss")
        with self._lock:
            self.c["requests"] += 1
            self.c[status.lower()] += 1
            if reason:
                self.c[f"reason:{reason}"] += 1
            self.lat[kind].append(latency_ms)
            self.tokens_saved["prompt"] += saved[0]
            self.tokens_saved["completion"] += saved[1]

    def snapshot(self, price_in: float, price_out: float, entries: int | None = None) -> dict:
        def pct(xs, q):
            return round(float(np.percentile(list(xs), q)), 2) if xs else None

        with self._lock:
            hits = self.c["hit_exact"] + self.c["hit_semantic"]
            req = self.c["requests"]
            return {
                "requests": req,
                "hits": hits,
                "hit_exact": self.c["hit_exact"],
                "hit_semantic": self.c["hit_semantic"],
                "misses": self.c["miss"],
                "bypass": self.c["bypass"],
                "hit_rate": round(hits / req, 4) if req else 0.0,
                "guard_reasons": {k[7:]: v for k, v in self.c.items() if k.startswith("reason:")},
                "latency_ms": {k: {"p50": pct(v, 50), "p95": pct(v, 95), "n": len(v)} for k, v in self.lat.items()},
                "tokens_saved": dict(self.tokens_saved),
                "est_cost_saved_usd": round(
                    self.tokens_saved["prompt"] / 1e6 * price_in + self.tokens_saved["completion"] / 1e6 * price_out, 6
                ),
                "price_assumption_usd_per_mtok": {"input": price_in, "output": price_out},
                "cache_entries": entries,
            }
