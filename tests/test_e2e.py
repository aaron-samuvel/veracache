"""End-to-end test against a RUNNING proxy (real embeddings + DB + Ollama).

Skipped automatically when nothing listens on VERACACHE_URL (default http://127.0.0.1:8000),
e.g. in CI.  Uses a unique system prompt so it never touches other cached data.
"""

import os
import uuid

import httpx
import pytest

URL = os.getenv("VERACACHE_URL", "http://127.0.0.1:8000")


def _up():
    try:
        return httpx.get(f"{URL}/health", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


pytestmark = pytest.mark.skipif(not _up(), reason=f"no VeraCache proxy at {URL}")


def chat(q, sys_prompt, **headers):
    r = httpx.post(
        f"{URL}/v1/chat/completions",
        timeout=300,
        headers=headers,
        json={
            "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": q}],
            "max_tokens": 40,
            "temperature": 0,
        },
    )
    r.raise_for_status()
    return r


def test_e2e_miss_hit_guard():
    sp = f"You are a concise assistant. run={uuid.uuid4()}"
    r1 = chat("What is the capital of France?", sp)
    assert r1.headers["x-veracache"] == "MISS"
    assert r1.json()["choices"][0]["message"]["content"]
    r2 = chat("What is the capital of France?", sp)
    assert r2.headers["x-veracache"] == "HIT_EXACT"
    r3 = chat("Which city is the capital of France?", sp, **{"X-VeraCache-Threshold": "0.7"})  # verifier score scale
    assert r3.headers["x-veracache"] == "HIT_SEMANTIC", r3.json()["veracache"]
    assert float(r3.headers["x-veracache-latency-ms"]) < float(r1.headers["x-veracache-latency-ms"])
    r4 = chat("What is the capital of Germany?", sp, **{"X-VeraCache-Threshold": "0.5"})
    assert r4.headers["x-veracache"] == "MISS"  # entity guard vetoes even at a very low threshold
    r5 = chat("What is the weather today in Paris?", sp)
    assert r5.headers["x-veracache"] == "BYPASS"


def test_e2e_health_and_metrics():
    h = httpx.get(f"{URL}/health").json()
    assert h["status"] == "ok"
    m = httpx.get(f"{URL}/metrics").json()
    assert m["requests"] >= 1 and "latency_ms" in m
