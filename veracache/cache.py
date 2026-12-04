"""Cache decision logic, independent of HTTP so the evaluator can reuse it."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

import numpy as np

from . import guards
from .store import Entry


def normalise_prompt(p: str) -> str:
    return re.sub(r"\s+", " ", p.strip().lower())


def prompt_hash(p: str) -> str:
    return hashlib.sha256(normalise_prompt(p).encode()).hexdigest()


def namespace_for(model: str, messages: list[dict]) -> str:
    """Cache scope = model + every message except the final user turn (system prompt, history)."""
    ctx = [m for m in messages[:-1]]
    return hashlib.sha256(json.dumps([model, ctx], sort_keys=True).encode()).hexdigest()[:32]


@dataclass
class Decision:
    status: str  # HIT_EXACT | HIT_SEMANTIC | MISS | BYPASS
    entry: Entry | None = None
    similarity: float | None = None
    threshold: float | None = None
    reason: str = ""  # guard / bypass reason
    best_similarity: float | None = None

    @property
    def hit(self) -> bool:
        return self.status.startswith("HIT")


class SemanticCache:
    """mode: 'none' | 'exact' | 'semantic' (exact + embedding). Guards optional."""

    def __init__(
        self, store, mode: str = "semantic", use_guards: bool = True, top_k: int = 3, directional: bool = True
    ):
        self.store, self.mode, self.use_guards, self.top_k = store, mode, use_guards, top_k
        self.directional = directional

    def lookup(self, namespace: str, prompt: str, emb: np.ndarray | None, threshold: float) -> Decision:
        if self.mode == "none":
            return Decision("MISS", reason="cache_disabled")
        if self.use_guards:
            g = guards.cacheable(prompt)
            if not g.ok:
                return Decision("BYPASS", reason=g.reason)
        e = self.store.exact(namespace, prompt_hash(prompt))
        if e is not None:
            return Decision("HIT_EXACT", e, 1.0, threshold)
        if self.mode == "exact" or emb is None:
            return Decision("MISS")
        cands = self.store.search(namespace, emb, self.top_k)
        best = cands[0][1] if cands else None
        reason = ""
        for entry, sim in cands:
            if sim < threshold:
                break
            if self.use_guards:
                g = guards.check_hit(prompt, entry.prompt, self.directional)
                if not g.ok:
                    reason = reason or g.reason
                    continue
            return Decision("HIT_SEMANTIC", entry, sim, threshold, best_similarity=best)
        return Decision("MISS", similarity=best, threshold=threshold, reason=reason, best_similarity=best)

    def should_store(self, prompt: str, decision: Decision) -> bool:
        return self.mode != "none" and decision.status == "MISS"
