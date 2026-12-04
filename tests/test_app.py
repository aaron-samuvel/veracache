"""Proxy integration test with a fake embedder and a fake upstream LLM (runs in CI, no Ollama needed)."""

import zlib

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
                out[i, zlib.crc32(w.encode()) % self.dim] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True)


calls = []


def upstream(request: httpx.Request):
    if request.url.path.endswith("/models"):
        return httpx.Response(200, json={"data": [{"id": "fake-llm"}]})
    body = __import__("json").loads(request.content)
    calls.append(body)
    q = body["messages"][-1]["content"]
    if q == "upstream-fail":
        return httpx.Response(500, json={"error": {"message": "model crashed"}})
    if body.get("stream"):
        import json as _j

        words = f"answer to {q}".split(" ")
        chunks = [
            {
                "id": "s",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "delta": {"content": (" " if i else "") + w}, "finish_reason": None}],
            }
            for i, w in enumerate(words)
        ]
        chunks.append(
            {
                "id": "s",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
        )
        sse = "".join(f"data: {_j.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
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
def client(tmp_path, request):
    calls.clear()
    extra = getattr(request, "param", {})
    appmod.OVERRIDES.update(
        verifier=None,
        settings=Settings(
            _env_file=None,
            **extra,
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
    assert client.post("/v1/chat/completions", json={"messages": "x"}).status_code == 400
    r = ask(client, "upstream-fail")
    assert r.status_code == 500 and r.json()["error"]["message"] == "model crashed"
    assert client.post("/v1/chat/completions", content=b"not json").status_code == 400


def test_admin_clear(client):
    ask(client, "What is a foreign key?")
    assert client.delete("/admin/cache").json() == {"cleared": True}
    assert ask(client, "What is a foreign key?").headers["X-VeraCache"] == "MISS"


def sse_text(r):
    import json as _j

    out, info = "", None
    for line in r.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            c = _j.loads(line[6:])
            out += "".join((x.get("delta") or {}).get("content") or "" for x in c["choices"])
            info = c.get("veracache") or info
    return out, info


def test_streaming_miss_is_cached_then_replayed(client):
    r = ask(client, "Explain recursion briefly", stream=True)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["X-VeraCache"] == "MISS"
    assert sse_text(r)[0] == "answer to Explain recursion briefly" and r.text.rstrip().endswith("data: [DONE]")
    r2 = ask(client, "Explain recursion briefly", stream=True)  # served from cache as SSE
    assert r2.headers["X-VeraCache"] == "HIT_EXACT"
    text, info = sse_text(r2)
    assert text == "answer to Explain recursion briefly" and info["status"] == "HIT_EXACT"
    assert len(calls) == 1
    r3 = ask(client, "Explain recursion briefly")  # non-stream request reuses the streamed answer
    assert r3.headers["X-VeraCache"] == "HIT_EXACT"
    assert r3.json()["choices"][0]["message"]["content"] == "answer to Explain recursion briefly"
    assert client.get("/metrics").json()["streamed"] == 2


def test_stream_upstream_error_passthrough(client):
    r = ask(client, "upstream-fail", stream=True)
    assert r.status_code == 500 and client.get("/metrics").json()["upstream_errors"] == 1


def test_tenants_are_isolated_and_invalidation(client):
    ask(client, "What is a mutex?", headers={"X-VeraCache-Tenant": "teamA", "X-VeraCache-Tag": "docs"})
    assert ask(client, "What is a mutex?", headers={"X-VeraCache-Tenant": "teamB"}).headers["X-VeraCache"] == "MISS"
    assert (
        ask(client, "What is a mutex?", headers={"X-VeraCache-Tenant": "teamA"}).headers["X-VeraCache"] == "HIT_EXACT"
    )
    ask(client, "What is a semaphore?", headers={"X-VeraCache-Tenant": "teamA", "X-VeraCache-Tag": "faq"})
    r = client.delete("/admin/cache", params={"tenant": "teamA", "category": "docs"})
    assert r.json()["deleted"] == 1
    assert ask(client, "What is a mutex?", headers={"X-VeraCache-Tenant": "teamA"}).headers["X-VeraCache"] == "MISS"
    assert ask(client, "What is a semaphore?", headers={"X-VeraCache-Tenant": "teamA"}).headers["X-VeraCache"] == (
        "HIT_EXACT"
    )
    assert client.delete("/v1/cache", headers={"X-VeraCache-Tenant": "teamB"}).json() == {
        "deleted": 1,
        "tenant": "teamB",
    }
    assert ask(client, "x", headers={"X-VeraCache-Tenant": "bad tenant!"}).status_code == 400
    ents = client.get("/admin/entries", params={"tenant": "teamA"}).json()["entries"]
    assert {e["prompt"] for e in ents} == {"What is a mutex?", "What is a semaphore?"}


@pytest.mark.parametrize("client", [{"api_keys": "key-aaaa-1111:alpha,key-bbbb-2222:beta"}], indirect=True)
def test_api_keys(client):
    assert ask(client, "What is DNS?").status_code == 401
    assert ask(client, "What is DNS?", headers={"Authorization": "Bearer wrong-key-123"}).status_code == 401
    r = ask(client, "What is DNS?", headers={"Authorization": "Bearer key-aaaa-1111"})
    assert r.status_code == 200 and r.headers["X-VeraCache-Tenant"] == "alpha"
    r = ask(client, "What is DNS?", headers={"X-API-Key": "key-bbbb-2222", "X-VeraCache-Tenant": "alpha"})
    assert r.headers["X-VeraCache-Tenant"] == "beta" and r.headers["X-VeraCache"] == "MISS"  # key decides tenant
    assert ask(client, "What is DNS?", headers={"Authorization": "Bearer key-aaaa-1111"}).headers["X-VeraCache"] == (
        "HIT_EXACT"
    )
    m = client.get("/metrics").json()
    assert m["auth_failures"] == 2 and m["requests_by_tenant"] == {"alpha": 2, "beta": 1}


@pytest.mark.parametrize("client", [{"rate_limit_rpm": 60, "rate_limit_burst": 2}], indirect=True)
def test_rate_limit(client):
    codes = [ask(client, f"What is TCP {i}?").status_code for i in range(3)]
    assert codes == [200, 200, 429]
    r = ask(client, "What is UDP?", headers={"X-VeraCache-Tenant": "other"})
    assert r.status_code == 200  # buckets are per tenant
    r = ask(client, "What is TCP?")
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    assert client.get("/metrics").json()["rate_limited"] == 2


@pytest.mark.parametrize("client", [{"max_entries": 3}], indirect=True)
def test_lru_cap(client):
    for q in ("What is Rust?", "What is Go?", "What is Zig?"):
        ask(client, q)
    ask(client, "What is Rust?")  # touch Rust -> Go is now least recently used
    ask(client, "What is Elixir?")  # 4th entry -> evict one
    m = client.get("/metrics").json()
    assert m["cache_entries"] == 3 and m["evictions"] == 1
    assert ask(client, "What is Go?").headers["X-VeraCache"] == "MISS"
    assert ask(client, "What is Rust?").headers["X-VeraCache"] == "HIT_EXACT"


def test_import_export_roundtrip(client):
    lines = "\n".join(
        __import__("json").dumps(x)
        for x in [
            {"prompt": "What are your opening hours?", "response": "9am-5pm, Monday to Friday.", "category": "faq"},
            {"prompt": "What is the weather today?", "response": "sunny"},  # time-sensitive -> skipped
            {"prompt": "Refund policy?", "response": "30 days.", "tenant": "shop", "system": "You are a shop bot"},
            {"bad": 1},
        ]
    )
    r = client.post("/admin/import", content=lines)
    assert r.json() == {"imported": 2, "skipped": 1, "errors": ["line 4: needs 'prompt' (string) and 'response'"]}
    assert client.post("/admin/import", content=lines).json()["skipped"] == 3  # duplicates skipped
    r = ask(client, "What are your opening hours?")
    assert r.headers["X-VeraCache"] == "HIT_EXACT" and r.json()["choices"][0]["message"]["content"].startswith("9am")
    r = client.post(
        "/v1/chat/completions",
        headers={"X-VeraCache-Tenant": "shop"},
        json={
            "messages": [
                {"role": "system", "content": "You are a shop bot"},
                {"role": "user", "content": "Refund policy?"},
            ]
        },
    )
    assert r.headers["X-VeraCache"] == "HIT_EXACT"
    exported = client.get("/admin/export").text.strip().splitlines()
    assert len(exported) == 2
    client.delete("/admin/cache")
    assert client.post("/admin/import", content="\n".join(exported)).json()["imported"] == 2
    assert ask(client, "What are your opening hours?").headers["X-VeraCache"] == "HIT_EXACT"
    assert len(calls) == 0
    assert client.post("/admin/import", content="{not json").status_code == 400


def test_prometheus_dashboard_probes(client):
    ask(client, "What is a CPU cache?")
    ask(client, "What is a CPU cache?")
    t = client.get("/metrics/prometheus").text
    assert 'veracache_requests_total{status="hit_exact"} 1' in t
    assert 'veracache_requests_total{status="miss"} 1' in t
    assert 'veracache_request_duration_seconds_count{kind="hit"} 1' in t
    assert "veracache_cache_entries 1" in t
    d = client.get("/dashboard")
    assert d.status_code == 200 and "VeraCache dashboard" in d.text
    assert client.get("/live").json()["status"] == "alive"
    assert client.get("/ready").json() == {"status": "ready"}
    rec = client.get("/admin/recent").json()["recent"]
    assert rec[0]["status"] == "HIT_EXACT" and "recent" not in client.get("/metrics").json()


@pytest.mark.parametrize("client", [{"admin_token": "s3cret-token"}], indirect=True)
def test_admin_token(client):
    assert client.get("/admin/entries").status_code == 403
    assert client.get("/admin/entries", headers={"X-Admin-Token": "s3cret-token"}).status_code == 200
    assert client.delete("/admin/cache").status_code == 403


def test_settings_validation():
    with pytest.raises(ValueError):
        Settings(_env_file=None, error_budget=2)
    with pytest.raises(ValueError):
        Settings(_env_file=None, database_url="mysql://x")
    with pytest.raises(ValueError):
        Settings(_env_file=None, api_keys="short:team")
    with pytest.raises(ValueError):
        Settings(_env_file=None, api_keys="longenoughkey:bad tenant")
    assert Settings(_env_file=None, api_keys="k-12345678:a, k-87654321:b").tenant_keys() == {
        "k-12345678": "a",
        "k-87654321": "b",
    }


class FakeVerifier:
    model_name = "fake-verifier"

    def score(self, pairs):
        # "same question" unless the two prompts differ in the word 'not'
        return np.array([0.2 if ("not" in a.split()) != ("not" in b.split()) else 0.97 for a, b in pairs])


@pytest.mark.parametrize("client", [{"verifier_default_threshold": 0.9, "verifier_min_similarity": 0.5}], indirect=True)
def test_verifier_path(client):
    appmod.S.cache.verifier = FakeVerifier()
    ask(client, "How do I sort a list in Python?")
    r = ask(client, "In Python how do I sort a list?", headers={"X-VeraCache-Threshold": "0.9"})
    assert r.headers["X-VeraCache"] == "HIT_SEMANTIC" and float(r.headers["X-VeraCache-Verifier-Score"]) == 0.97


def test_import_tag_alias_and_invalidate_by_tag(client):
    item = {"prompt": "How do I contact billing?", "response": "Email billing@example.com.", "tag": "billing"}
    assert client.post("/admin/import", json=[item]).json()["imported"] == 1
    entries = client.get("/admin/entries", params={"category": "billing"}).json()["entries"]
    assert len(entries) == 1 and entries[0]["category"] == "billing"
    assert client.delete("/admin/cache", params={"category": "billing"}).json()["deleted"] == 1
    assert ask(client, "How do I contact billing?").headers["X-VeraCache"] == "MISS"
