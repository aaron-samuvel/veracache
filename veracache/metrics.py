"""In-process metrics: JSON snapshot (/metrics) and Prometheus text exposition (/metrics/prometheus)."""

from __future__ import annotations

import threading
import time
from collections import Counter, deque

import numpy as np

BUCKETS_S = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)


class Metrics:
    def __init__(self, window: int = 5000, recent: int = 50):
        self.c = Counter()
        self.lat = {"hit": deque(maxlen=window), "miss": deque(maxlen=window), "bypass": deque(maxlen=window)}
        self.hist = {k: [0] * (len(BUCKETS_S) + 1) for k in self.lat}
        self.hist_sum = Counter()
        self.tokens_saved = {"prompt": 0, "completion": 0}
        self.tenants = Counter()
        self.recent = deque(maxlen=recent)
        self.started = time.time()
        self._lock = threading.Lock()

    @staticmethod
    def kind(status: str) -> str:
        return "hit" if status.startswith("HIT") else ("bypass" if status == "BYPASS" else "miss")

    def record(
        self,
        status: str,
        latency_ms: float,
        reason: str = "",
        saved=(0, 0),
        tenant="default",
        stream=False,
        prompt: str | None = None,
        similarity=None,
    ):
        kind = self.kind(status)
        sec = latency_ms / 1000
        with self._lock:
            self.c["requests"] += 1
            self.c[status.lower()] += 1
            if stream:
                self.c["stream"] += 1
            if reason:
                self.c[f"reason:{reason}"] += 1
            self.lat[kind].append(latency_ms)
            i = next((j for j, b in enumerate(BUCKETS_S) if sec <= b), len(BUCKETS_S))
            self.hist[kind][i] += 1
            self.hist_sum[kind] += sec
            self.tokens_saved["prompt"] += saved[0]
            self.tokens_saved["completion"] += saved[1]
            self.tenants[tenant] += 1
            self.recent.appendleft(
                {
                    "ts": time.time(),
                    "status": status,
                    "latency_ms": round(latency_ms, 2),
                    "tenant": tenant,
                    "reason": reason,
                    "stream": stream,
                    "similarity": similarity,
                    "prompt": (prompt or "")[:120],
                }
            )

    def recent_requests(self) -> list[dict]:
        with self._lock:
            return list(self.recent)

    def inc(self, name: str, n: int = 1):
        with self._lock:
            self.c[name] += n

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
                "streamed": self.c["stream"],
                "hit_rate": round(hits / req, 4) if req else 0.0,
                "guard_reasons": {k[7:]: v for k, v in self.c.items() if k.startswith("reason:")},
                "latency_ms": {k: {"p50": pct(v, 50), "p95": pct(v, 95), "n": len(v)} for k, v in self.lat.items()},
                "tokens_saved": dict(self.tokens_saved),
                "est_cost_saved_usd": round(
                    self.tokens_saved["prompt"] / 1e6 * price_in + self.tokens_saved["completion"] / 1e6 * price_out, 6
                ),
                "price_assumption_usd_per_mtok": {"input": price_in, "output": price_out},
                "cache_entries": entries,
                "evictions": self.c["evictions"],
                "rate_limited": self.c["rate_limited"],
                "auth_failures": self.c["auth_failures"],
                "imported": self.c["imported"],
                "invalidated": self.c["invalidated"],
                "upstream_errors": self.c["upstream_errors"],
                "requests_by_tenant": dict(self.tenants),
                "uptime_s": round(time.time() - self.started, 1),
            }

    def prometheus(self, entries: int | None, price_in: float, price_out: float) -> str:
        L = []

        def metric(name, typ, help_, samples):
            L.append(f"# HELP {name} {help_}")
            L.append(f"# TYPE {name} {typ}")
            for labels, v in samples:
                lab = ",".join(f'{k}="{_esc(x)}"' for k, x in labels.items())
                L.append(f"{name}{{{lab}}} {v}" if lab else f"{name} {v}")

        with self._lock:
            st = [(s, self.c[s]) for s in ("hit_exact", "hit_semantic", "miss", "bypass")]
            metric(
                "veracache_requests_total",
                "counter",
                "Chat completion requests by cache status.",
                [({"status": s}, v) for s, v in st],
            )
            metric(
                "veracache_requests_by_tenant_total",
                "counter",
                "Requests by tenant.",
                [({"tenant": t}, v) for t, v in self.tenants.items()],
            )
            metric(
                "veracache_guard_vetoes_total",
                "counter",
                "Cache decisions changed by a guard or bypass reason.",
                [({"reason": k[7:]}, v) for k, v in self.c.items() if k.startswith("reason:")],
            )
            metric(
                "veracache_tokens_saved_total",
                "counter",
                "LLM tokens not generated thanks to cache hits.",
                [({"kind": k}, v) for k, v in self.tokens_saved.items()],
            )
            saved = self.tokens_saved["prompt"] / 1e6 * price_in + self.tokens_saved["completion"] / 1e6 * price_out
            metric(
                "veracache_estimated_cost_saved_usd_total",
                "counter",
                "Estimated USD saved at the configured (assumed) token prices.",
                [({}, round(saved, 8))],
            )
            for name, key, help_ in (
                ("veracache_evictions_total", "evictions", "Entries evicted by the size cap (LRU) or expiry."),
                ("veracache_rate_limited_total", "rate_limited", "Requests rejected with HTTP 429."),
                ("veracache_auth_failures_total", "auth_failures", "Requests rejected with HTTP 401."),
                ("veracache_imported_entries_total", "imported", "Entries added through cache warming/import."),
                ("veracache_invalidated_entries_total", "invalidated", "Entries removed by invalidation."),
                ("veracache_upstream_errors_total", "upstream_errors", "Failed calls to the upstream LLM."),
                ("veracache_stream_requests_total", "stream", "Requests served as SSE streams."),
            ):
                metric(name, "counter", help_, [({}, self.c[key])])
            metric(
                "veracache_cache_entries",
                "gauge",
                "Live (non-expired) cache entries.",
                [({}, entries if entries is not None else 0)],
            )
            L.append("# HELP veracache_request_duration_seconds End-to-end request latency inside the proxy.")
            L.append("# TYPE veracache_request_duration_seconds histogram")
            for kind, counts in self.hist.items():
                cum = 0
                for b, n in zip(BUCKETS_S + (float("inf"),), counts):
                    cum += n
                    le = "+Inf" if b == float("inf") else f"{b:g}"
                    L.append(f'veracache_request_duration_seconds_bucket{{kind="{kind}",le="{le}"}} {cum}')
                L.append(f'veracache_request_duration_seconds_sum{{kind="{kind}"}} {self.hist_sum[kind]:.6f}')
                L.append(f'veracache_request_duration_seconds_count{{kind="{kind}"}} {cum}')
            metric(
                "veracache_uptime_seconds",
                "gauge",
                "Seconds since start.",
                [({}, round(time.time() - self.started, 1))],
            )
        return "\n".join(L) + "\n"


def _esc(s) -> str:
    return str(s).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
