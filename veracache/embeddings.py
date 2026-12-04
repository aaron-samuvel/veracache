"""Embedding backends. All vectors are L2-normalised so cosine == dot product."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import httpx
import numpy as np


class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


class FastEmbedEmbedder:
    """ONNX-runtime sentence embeddings on CPU (no PyTorch needed)."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from fastembed import TextEmbedding

        self.model_name = model
        self._m = TextEmbedding(model)
        self.dim = int(len(next(iter(self._m.embed(["probe"])))))

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return _normalise(np.vstack(list(self._m.embed(list(texts), batch_size=256))))


class OllamaEmbedder:
    """Embeddings from a local Ollama server (e.g. nomic-embed-text)."""

    def __init__(self, model: str = "nomic-embed-text", url: str = "http://127.0.0.1:11434"):
        self.model_name = model
        self.url = url.rstrip("/")
        self.dim = int(self.embed(["probe"]).shape[1])

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        r = httpx.post(f"{self.url}/api/embed", json={"model": self.model_name, "input": list(texts)}, timeout=120)
        r.raise_for_status()
        return _normalise(np.array(r.json()["embeddings"]))


def make_embedder(backend: str, model: str, ollama_url: str = "http://127.0.0.1:11434") -> Embedder:
    if backend == "fastembed":
        return FastEmbedEmbedder(model)
    if backend == "ollama":
        return OllamaEmbedder(model, ollama_url)
    raise ValueError(f"unknown embed backend {backend!r}")
