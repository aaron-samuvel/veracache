"""Shared helpers for the evaluation scripts."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from veracache.config import get_settings  # noqa: E402
from veracache.embeddings import make_embedder  # noqa: E402

_EMB = None


def embedder():
    global _EMB
    if _EMB is None:
        s = get_settings()
        _EMB = make_embedder(
            os.getenv("EMBED_BACKEND", s.embed_backend), os.getenv("EMBED_MODEL", s.embed_model), s.ollama_url
        )
    return _EMB


def embed_cached(texts: list[str], tag: str) -> np.ndarray:
    """Embed with an on-disk cache (data/emb_<model>_<tag>.npy) so reruns are instant."""
    e = embedder()
    key = hashlib.sha1(("\n".join(texts)).encode()).hexdigest()[:10]
    f = DATA / f"emb_{e.model_name.split('/')[-1]}_{tag}_{key}.npy"
    if f.exists():
        return np.load(f)
    v = e.embed(texts)
    DATA.mkdir(exist_ok=True)
    np.save(f, v)
    return v


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))
