"""Per-tenant token-bucket rate limiter (in-process; one bucket per tenant)."""

from __future__ import annotations

import threading
import time


class RateLimiter:
    def __init__(self, rpm: float, burst: int = 0, clock=time.monotonic):
        self.rate = rpm / 60.0  # tokens per second
        self.cap = float(burst or max(1, int(rpm)))
        self.clock = clock
        self._b: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.rate > 0

    def allow(self, key: str) -> tuple[bool, float]:
        """Returns (allowed, retry_after_seconds)."""
        if not self.enabled:
            return True, 0.0
        now = self.clock()
        with self._lock:
            tokens, last = self._b.get(key, (self.cap, now))
            tokens = min(self.cap, tokens + (now - last) * self.rate)
            if tokens >= 1:
                self._b[key] = (tokens - 1, now)
                return True, 0.0
            self._b[key] = (tokens, now)
            return False, (1 - tokens) / self.rate
