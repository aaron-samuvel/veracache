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


def namespace_for(model: str, messages: list[dict], tenant: str = "default") -> str:
    """Cache scope = tenant + model + every message except the final user turn (system prompt, history)."""
    ctx = [m for m in messages[:-1]]
    return f"{tenant}:" + hashlib.sha256(json.dumps([model, ctx], sort_keys=True).encode()).hexdigest()[:32]


@dataclass
class Decision:
    status: str  # HIT_EXACT | HIT_SEMANTIC | MISS | BYPASS
    entry: Entry | None = None
    similarity: float | None = None
    threshold: float | None = None
    reason: str = ""  # guard / bypass reason
    best_similarity: float | None = None
    verifier_score: float | None = None

    @property
    def hit(self) -> bool:
        return self.status.startswith("HIT")


class SemanticCache:
    """mode: 'none' | 'exact' | 'semantic' (exact + embedding). Guards optional."""

    def __init__(
        self,
        store,
        mode: str = "semantic",
        use_guards: bool = True,
        top_k: int = 3,
        directional: bool = True,
        verifier=None,
        min_similarity: float = 0.70,
    ):
        """verifier: optional object with .score(pairs) -> P(same). When set, the calibrated threshold
        applies to the verifier score; cosine similarity is only a retrieval floor (min_similarity)."""
        self.store, self.mode, self.use_guards, self.top_k = store, mode, use_guards, top_k
        self.directional = directional
        self.verifier, self.min_similarity = verifier, min_similarity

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
        if self.verifier is not None:
            return self._verified(prompt, cands, threshold, best)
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

    def _verified(self, prompt, cands, threshold, best) -> Decision:
        reason, ok = "", []
        for entry, sim in cands:
            if sim < self.min_similarity:
                break
            if self.use_guards:
                g = guards.check_hit(prompt, entry.prompt, self.directional)
                if not g.ok:
                    reason = reason or g.reason
                    continue
            ok.append((entry, sim))
        if not ok:
            return Decision("MISS", similarity=best, threshold=threshold, reason=reason, best_similarity=best)
        scores = self.verifier.score([(prompt, e.prompt) for e, _ in ok])
        i = int(np.argmax(scores))
        v = float(scores[i])
        if v >= threshold:
            return Decision("HIT_SEMANTIC", ok[i][0], ok[i][1], threshold, best_similarity=best, verifier_score=v)
        return Decision(
            "MISS",
            similarity=best,
            threshold=threshold,
            reason=reason or "verifier",
            best_similarity=best,
            verifier_score=v,
        )

    def should_store(self, prompt: str, decision: Decision) -> bool:
        return self.mode != "none" and decision.status == "MISS"
