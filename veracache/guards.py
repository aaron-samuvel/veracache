"""Safety guards that veto a semantic cache hit even when similarity is high.

Embeddings are notoriously insensitive to small but meaning-changing edits
("convert 5 km" vs "convert 50 km", "capital of France" vs "of Germany",
"is X safe" vs "is X not safe").  These cheap lexical checks catch many such
near-misses and decide when a prompt must never be cached at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

TIME_SENSITIVE = {
    "today",
    "tonight",
    "tomorrow",
    "yesterday",
    "now",
    "currently",
    "current",
    "latest",
    "recent",
    "recently",
    "this week",
    "this month",
    "this year",
    "right now",
    "live",
    "breaking",
    "news",
    "weather",
    "forecast",
    "stock price",
    "exchange rate",
    "score",
    "trending",
    "upcoming",
    "deadline",
    "time is it",
}
_TIME_RE = re.compile(
    r"\b(" + "|".join(sorted((re.escape(w) for w in TIME_SENSITIVE), key=len, reverse=True)) + r")\b", re.I
)
_NUM_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)*(?:\.\d+)?%?")
_QUOTED_RE = re.compile(r"[\"'`“”‘’]([^\"'`“”‘’]{2,60})[\"'`“”‘’]")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9+#.\-]*")
_NEGATION_RE = re.compile(
    r"\b(not|no|never|without|isn't|aren't|doesn't|don't|can't|cannot|won't|shouldn't|didn't|wasn't|weren't|nor)\b",
    re.I,
)
_STOP_CAPS = {
    "i",
    "what",
    "how",
    "why",
    "when",
    "where",
    "who",
    "which",
    "can",
    "is",
    "are",
    "do",
    "does",
    "should",
    "the",
    "a",
    "an",
    "please",
    "explain",
    "tell",
    "give",
    "write",
    "list",
    "in",
    "on",
    "for",
    "of",
    "and",
    "or",
    "to",
    "my",
    "me",
    "it",
    "its",
    "vs",
    "best",
    "difference",
}


# Contrast pairs that embeddings tend to treat as near-synonyms.
ANTONYMS = [
    ("ascending", "descending"),
    ("largest", "smallest"),
    ("biggest", "smallest"),
    ("increase", "decrease"),
    ("horizontally", "vertically"),
    ("horizontal", "vertical"),
    ("minimum", "maximum"),
    ("min", "max"),
    ("before", "after"),
    ("first", "last"),
    ("upload", "download"),
    ("import", "export"),
    ("read", "write"),
    ("encrypt", "decrypt"),
    ("enable", "disable"),
    ("add", "remove"),
    ("install", "uninstall"),
    ("start", "stop"),
    ("open", "close"),
    ("buy", "sell"),
    ("upgrade", "downgrade"),
    ("keep", "discard"),
    ("freeze", "boil"),
    ("freezing", "boiling"),
    ("high", "low"),
    ("positive", "negative"),
    ("true", "false"),
    ("input", "output"),
    ("client", "server"),
    ("left", "right"),
    ("lowercase", "uppercase"),
    ("push", "pull"),
    ("encode", "decode"),
    ("compress", "decompress"),
    ("serialize", "deserialize"),
    ("cheapest", "most expensive"),
    ("fastest", "slowest"),
    ("pros", "cons"),
    ("advantages", "disadvantages"),
    ("lock", "unlock"),
    ("mount", "unmount"),
    ("zip", "unzip"),
    ("login", "logout"),
    ("sign in", "sign out"),
]
_TOK_RE = re.compile(r"[a-z0-9]+(?: [a-z]+)?")


def _has(text: str, word: str) -> bool:
    return re.search(r"\b" + re.escape(word) + r"\b", text) is not None


def antonym_mismatch(a: str, b: str) -> bool:
    al, bl = a.lower(), b.lower()
    for x, y in ANTONYMS:
        if (_has(al, x) and _has(bl, y) and not _has(al, y) and not _has(bl, x)) or (
            _has(al, y) and _has(bl, x) and not _has(al, x) and not _has(bl, y)
        ):
            return True
        if all(_has(t, w) for t in (al, bl) for w in (x, y)):  # both present: compare order
            if (al.find(x) < al.find(y)) != (bl.find(x) < bl.find(y)):
                return True
    return False


def _entity_seq(text: str) -> list[str]:
    seq = []
    for w in _WORD_RE.findall(text):
        lw = w.lower().rstrip(".")
        if lw in _STOP_CAPS:
            continue
        if w[0].isupper() and lw not in seq:
            seq.append(lw)
    return seq


def order_mismatch(a: str, b: str) -> bool:
    """Same entities in reversed order, e.g. '100 Fahrenheit to Celsius' vs '100 Celsius to Fahrenheit'."""
    sa, sb = _entity_seq(a), _entity_seq(b)
    shared = [e for e in sa if e in sb]
    if len(shared) < 2:
        return False
    ob = [e for e in sb if e in shared]
    return shared != ob


def is_time_sensitive(text: str) -> bool:
    return bool(_TIME_RE.search(text))


def numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUM_RE.findall(text)}


def entities(text: str) -> set[str]:
    """Very light NER: capitalised / mixed-case / code-like tokens plus quoted spans."""
    ents = {q.strip().lower() for q in _QUOTED_RE.findall(text)}
    for w in _WORD_RE.findall(text):
        lw = w.lower().rstrip(".")
        if lw in _STOP_CAPS or len(lw) < 2:
            continue
        if w[0].isupper() or any(c.isupper() for c in w[1:]) or any(c in w for c in "+#"):
            ents.add(lw)
    return ents


def has_negation(text: str) -> bool:
    return bool(_NEGATION_RE.search(text))


@dataclass(frozen=True)
class GuardResult:
    ok: bool
    reason: str = ""


def check_hit(query: str, cached: str, directional: bool = True) -> GuardResult:
    """Return ok=False if serving `cached`'s answer for `query` looks unsafe.

    v1 checks (number / entity / negation) were designed before evaluation.
    `directional` adds v2 checks (antonym + entity-order) added after error
    analysis of the workload; evaluation reports both so the effect is visible.
    """
    if numbers(query) != numbers(cached):
        return GuardResult(False, "number_mismatch")
    ql, cl = query.lower(), cached.lower()
    q_only = {e for e in entities(query) if e not in cl}
    c_only = {e for e in entities(cached) if e not in ql}
    if q_only and c_only:  # an entity was *substituted*, not just re-cased/dropped
        return GuardResult(False, "entity_mismatch")
    if has_negation(query) != has_negation(cached):
        return GuardResult(False, "negation_mismatch")
    if directional:
        if antonym_mismatch(query, cached):
            return GuardResult(False, "antonym_mismatch")
        if order_mismatch(query, cached):
            return GuardResult(False, "order_mismatch")
    return GuardResult(True)


def cacheable(query: str) -> GuardResult:
    """Prompts whose correct answer changes over time are never served from / stored in cache."""
    if is_time_sensitive(query):
        return GuardResult(False, "time_sensitive")
    return GuardResult(True)
