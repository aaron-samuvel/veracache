"""Proxy integration test with a fake embedder and a fake upstream LLM (runs in CI, no Ollama needed)."""

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from veracache import app as appmod
from veracache.config import Settings
from veracache.store import MemoryStore


class FakeEmbedder:
    """Bag-of-words hashing embedder: paraphrases with the same words get similarity 1.0."""

    dim = 64
    model_name = "fake"

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().replace("?", "").split():
                out[i, hash(w) % self.dim] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True)


calls = []


def upstream(request: httpx.Request):
    if request.url.path.endswith("/models"):
        return httpx.Response(200, json={"data": [{"id": "fake-llm"}]})
    body = __import__("json").loads(request.content)
    calls.append(body)
    q = body["messages"][-1]["content"]
    return httpx.Response(
        200,
        json={
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": f"answer to {q}"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 7, "completion_tokens": 11, "total_tokens": 18},
        },
    )


@pytest.fixture()
def client(tmp_path):
    calls.clear()
    appmod.OVERRIDES.update(
        settings=Settings(
            _env_file=None,
            calibration_file=str(tmp_path / "none.json"),
            default_threshold=0.9,
            llm_model="fake-llm",
            embed_model="fake",
        ),
        embedder=FakeEmbedder(),
        store=MemoryStore(64),
        transport=httpx.MockTransport(upstream),
    )
    with TestClient(appmod.app) as c:
        yield c
    appmod.OVERRIDES.clear()


def ask(c, q, headers=None, **extra):
    return c.post(
        "/v1/chat/completions", json={"messages": [{"role": "user", "content": q}], **extra}, headers=headers or {}
    )


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["upstream"] == "ok"


def test_miss_then_exact_then_semantic_hit(client):
    r1 = ask(client, "How do I sort a list in Python?")
    assert r1.headers["X-VeraCache"] == "MISS" and len(calls) == 1
    r2 = ask(client, "how do i sort a list in python?")
    assert r2.headers["X-VeraCache"] == "HIT_EXACT"
    r3 = ask(client, "In Python how do I sort a list?")  # same bag of words
    assert r3.headers["X-VeraCache"] == "HIT_SEMANTIC"
    assert float(r3.headers["X-VeraCache-Similarity"]) >= 0.9
    assert r3.json()["choices"][0]["message"]["content"] == "answer to How do I sort a list in Python?"
    assert r3.json()["veracache"]["matched_prompt"] == "How do I sort a list in Python?"
    assert len(calls) == 1
    m = client.get("/metrics").json()
    assert m["hits"] == 2 and m["misses"] == 1 and m["tokens_saved"]["completion"] == 22


def test_guards_and_bypass(client):
    ask(client, "Convert 5 km to miles")
    r = ask(client, "Convert 50 km to miles")
    assert r.headers["X-VeraCache"] == "MISS"
    assert ask(client, "What is the weather today?").headers["X-VeraCache"] == "BYPASS"
    r = ask(client, "Convert 5 km to miles", headers={"X-VeraCache-Bypass": "1"})
    assert r.headers["X-VeraCache"] == "BYPASS" and r.headers["X-VeraCache-Reason"] == "client_bypass"
    r = ask(client, "Convert 5 km to miles", headers={"Cache-Control": "no-cache"})
    assert r.headers["X-VeraCache"] == "BYPASS"


def test_threshold_header_and_system_prompt_scope(client):
    ask(client, "What is a primary key in SQL?")
    r = ask(client, "What is a primary key in SQL databases?", headers={"X-VeraCache-Threshold": "0.99"})
    assert r.headers["X-VeraCache"] == "MISS"
    r = client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {"role": "system", "content": "pirate"},
                {"role": "user", "content": "What is a primary key in SQL?"},
            ]
        },
    )
    assert r.headers["X-VeraCache"] == "MISS"  # different system prompt -> different cache scope


def test_errors(client):
    assert client.post("/v1/chat/completions", json={}).status_code == 400
    assert ask(client, "hi", stream=True).status_code == 400
    assert client.post("/v1/chat/completions", content=b"not json").status_code == 400


def test_admin_clear(client):
    ask(client, "What is a foreign key?")
    assert client.delete("/admin/cache").json() == {"cleared": True}
    assert ask(client, "What is a foreign key?").headers["X-VeraCache"] == "MISS"
