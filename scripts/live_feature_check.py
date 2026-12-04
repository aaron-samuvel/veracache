"""Exercise every documented feature against REAL running VeraCache processes (real embedder,
real store, real Ollama upstream). Starts its own instances on spare ports with temporary SQLite
databases, so it never touches your main cache. Writes results/live_feature_check.json.

    python scripts/live_feature_check.py [--upstream http://127.0.0.1:11434/v1] [--model llama3.2:1b]
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CHECKS: list[dict] = []
INFO: list[dict] = []


def check(name, ok, detail=""):
    CHECKS.append({"feature": name, "ok": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def start(port, env_extra, tmp):
    env = {
        **os.environ,
        "DATABASE_URL": f"sqlite:///{tmp}/vc_{port}.db",
        "PORT": str(port),
        "HOST": "127.0.0.1",
        "LOG_FORMAT": "json",
        **env_extra,
    }
    log = open(f"{tmp}/vc_{port}.log", "w")
    p = subprocess.Popen([sys.executable, "-m", "veracache.app"], cwd=ROOT, env=env, stdout=log, stderr=log)
    for _ in range(240):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/ready", timeout=2).status_code == 200:
                return p
        except httpx.HTTPError:
            pass
        if p.poll() is not None:
            raise SystemExit(f"instance on {port} exited; see {tmp}/vc_{port}.log")
        time.sleep(0.5)
    raise SystemExit(f"instance on {port} did not become ready")


def chat(base, prompt, headers=None, stream=False, system=None, max_tokens=48):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    return httpx.post(
        f"{base}/v1/chat/completions",
        headers=headers or {},
        timeout=300,
        json={"messages": msgs, "max_tokens": max_tokens, "temperature": 0, "stream": stream},
    )


def sse_text(r):
    out = ""
    for line in r.text.splitlines():
        if line.startswith("data: ") and line.strip() != "data: [DONE]":
            for c in json.loads(line[6:]).get("choices") or []:
                out += (c.get("delta") or {}).get("content") or ""
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default=os.getenv("UPSTREAM_BASE_URL", "http://127.0.0.1:11434/v1"))
    ap.add_argument("--model", default=os.getenv("LLM_MODEL", "llama3.2:1b"))
    ap.add_argument("--verifier", default="cross-encoder")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="vc_live_")
    common = {"UPSTREAM_BASE_URL": a.upstream, "LLM_MODEL": a.model}
    KA, KB, ADMIN = "live-key-alpha-1", "live-key-beta-22", "live-admin-token"
    A = "http://127.0.0.1:8011"
    pa = start(
        8011,
        {
            **common,
            "API_KEYS": f"{KA}:alpha,{KB}:beta",
            "ADMIN_TOKEN": ADMIN,
            "MAX_ENTRIES": "4",
            "VERIFIER": a.verifier,
        },
        tmp,
    )
    ha, hb, adm = ({"Authorization": f"Bearer {KA}"}, {"Authorization": f"Bearer {KB}"}, {"X-Admin-Token": ADMIN})
    try:
        h = httpx.get(f"{A}/health").json()
        check(
            "health: upstream ok, verifier loaded, auth on",
            h["status"] == "ok" and h["verifier"] and h["auth"] == "api_keys",
            f"verifier={h['verifier']} calibrated={h['calibrated']}",
        )
        check(
            "probes: /live and /ready",
            httpx.get(f"{A}/live").status_code == 200 and httpx.get(f"{A}/ready").json()["status"] == "ready",
        )
        check("auth: request without key -> 401", chat(A, "What is DNS?").status_code == 401)
        check(
            "auth: wrong key -> 401",
            chat(A, "What is DNS?", {"Authorization": "Bearer nope-nope-nope"}).status_code == 401,
        )
        r1 = chat(A, "What is the capital of France?", ha)
        r2 = chat(A, "what is the capital of france?", ha)
        check(
            "cache: miss then exact hit",
            r1.headers["X-VeraCache"] == "MISS"
            and r2.headers["X-VeraCache"] == "HIT_EXACT"
            and r1.json()["choices"][0]["message"]["content"] == r2.json()["choices"][0]["message"]["content"],
            f"miss {r1.headers['X-VeraCache-Latency-Ms']} ms, hit {r2.headers['X-VeraCache-Latency-Ms']} ms",
        )
        chat(A, "How do I reverse a list in Python?", ha)
        r3 = chat(A, "How can I reverse a list in Python?", ha)
        check(
            "verifier: paraphrase served as semantic hit",
            r3.headers["X-VeraCache"] == "HIT_SEMANTIC",
            f"similarity={r3.headers.get('X-VeraCache-Similarity')} "
            f"verifier={r3.headers.get('X-VeraCache-Verifier-Score')}",
        )
        r3b = chat(A, "Which city is the capital of France?", ha)
        INFO.append(
            {
                "note": "paraphrase 'Which city is the capital of France?' (not a pass/fail check)",
                "status": r3b.headers["X-VeraCache"],
                "similarity": r3b.headers.get("X-VeraCache-Similarity"),
                "verifier_score": r3b.headers.get("X-VeraCache-Verifier-Score"),
            }
        )
        r4 = chat(A, "What is the capital of Germany?", ha)
        check(
            "guards: different entity is not served from cache",
            r4.headers["X-VeraCache"] == "MISS",
            f"reason={r4.headers.get('X-VeraCache-Reason')}",
        )
        rb = chat(A, "What is the capital of France?", hb)
        check(
            "tenants: beta does not see alpha's entry",
            rb.headers["X-VeraCache"] == "MISS" and rb.headers["X-VeraCache-Tenant"] == "beta",
        )
        s1 = chat(A, "Name three primary colours.", ha, stream=True)
        t1 = sse_text(s1)
        s2 = chat(A, "Name three primary colours.", ha, stream=True)
        t2 = sse_text(s2)
        check(
            "streaming: SSE miss streamed then cached and replayed",
            s1.headers["X-VeraCache"] == "MISS"
            and s2.headers["X-VeraCache"] == "HIT_EXACT"
            and t1 == t2
            and len(t1) > 0
            and s2.text.rstrip().endswith("data: [DONE]"),
            f"{len(t1)} chars",
        )
        check(
            "time-sensitive prompt bypasses cache",
            chat(A, "What is the weather today?", ha).headers["X-VeraCache"] == "BYPASS",
        )
        n = httpx.get(f"{A}/metrics").json()["cache_entries"]
        chat(A, "Explain what a hash map is in one sentence.", ha)
        m = httpx.get(f"{A}/metrics").json()
        check(
            "LRU cap: MAX_ENTRIES=4 enforced with evictions",
            m["cache_entries"] <= 4 and m["evictions"] >= 1,
            f"entries {n}->{m['cache_entries']}, evictions={m['evictions']}",
        )
        check("admin: /admin/* needs token", httpx.get(f"{A}/admin/entries").status_code == 403)
        e = httpx.get(f"{A}/admin/entries", headers=adm, params={"tenant": "alpha"}).json()["entries"]
        check("admin: list entries per tenant", len(e) >= 1 and all(x["tenant"] == "alpha" for x in e), f"{len(e)}")
        warm = Path(tmp) / "warm.jsonl"
        warm.write_text(
            "\n".join(
                json.dumps(x)
                for x in [
                    {
                        "prompt": "What are your support hours?",
                        "response": "Monday-Friday, 9:00-17:00 UTC.",
                        "tenant": "alpha",
                        "category": "faq",
                    },
                    {
                        "prompt": "How do I reset my password?",
                        "response": "Use 'Forgot password' on the sign-in page.",
                        "tenant": "alpha",
                        "category": "faq",
                    },
                ]
            )
        )
        env = {**os.environ, "VERACACHE_URL": A, "VERACACHE_ADMIN_TOKEN": ADMIN}
        cli = [sys.executable, "-m", "veracache.cli"]
        out = subprocess.run(cli + ["import", str(warm)], cwd=ROOT, env=env, capture_output=True, text=True)
        check(
            "CLI import (cache warming)", out.returncode == 0 and '"imported": 2' in out.stdout, out.stdout.strip()[:80]
        )
        r = chat(A, "I forgot my password - how can I reset it?", ha)
        check(
            "warmed entry answers a paraphrase",
            r.headers["X-VeraCache"].startswith("HIT")
            and "Forgot password" in r.json()["choices"][0]["message"]["content"],
            r.headers["X-VeraCache"],
        )
        out = subprocess.run(
            cli + ["--api-key", KA, "ask", "What are your support hours?"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        check("CLI ask", out.returncode == 0 and "Monday-Friday" in out.stdout and "HIT_EXACT" in out.stderr)
        out = subprocess.run(cli + ["stats"], cwd=ROOT, env=env, capture_output=True, text=True)
        check("CLI stats", out.returncode == 0 and json.loads(out.stdout)["requests"] > 0)
        exp = Path(tmp) / "export.jsonl"
        out = subprocess.run(
            cli + ["export", str(exp), "--tenant", "alpha"], cwd=ROOT, env=env, capture_output=True, text=True
        )
        check(
            "CLI export",
            out.returncode == 0 and exp.exists() and len(exp.read_text().splitlines()) >= 2,
            out.stdout.strip(),
        )
        out = subprocess.run(
            cli + ["clear", "--tenant", "alpha", "--category", "faq"], cwd=ROOT, env=env, capture_output=True, text=True
        )
        check("CLI clear by tenant+tag (invalidation)", out.returncode == 0 and json.loads(out.stdout)["deleted"] == 2)
        check("invalidated entry is gone", chat(A, "What are your support hours?", ha).headers["X-VeraCache"] == "MISS")
        r = httpx.delete(f"{A}/v1/cache", headers=hb)
        check(
            "self-service tenant invalidation DELETE /v1/cache", r.status_code == 200 and r.json()["tenant"] == "beta"
        )
        prom = httpx.get(f"{A}/metrics/prometheus").text
        check(
            "Prometheus metrics",
            'veracache_requests_total{status="hit_exact"}' in prom
            and "veracache_request_duration_seconds_bucket" in prom
            and "veracache_auth_failures_total 2" in prom,
        )
        d = httpx.get(f"{A}/dashboard")
        check("dashboard page served", d.status_code == 200 and "VeraCache dashboard" in d.text)
        rec = httpx.get(f"{A}/admin/recent", headers=adm).json()["recent"]
        check("dashboard data: recent requests (admin)", len(rec) > 5)
        out = subprocess.run(cli + ["purge"], cwd=ROOT, env=env, capture_output=True, text=True)
        check("CLI purge", out.returncode == 0)
        bad = httpx.post(f"{A}/v1/chat/completions", headers=ha, content=b"{bad json")
        check("error handling: invalid JSON -> 400", bad.status_code == 400)
        big = httpx.post(
            f"{A}/v1/chat/completions",
            headers={**ha, "content-type": "application/json"},
            content=b'{"messages":[{"role":"user","content":"' + b"x" * 1_100_000 + b'"}]}',
        )
        check("error handling: oversized body -> 413", big.status_code == 413)
        chat(A, "What does HTTP stand for?", ha)
        r = chat(A, "What does HTTP stand for?", {**ha, "X-VeraCache-Bypass": "1"})
        check("bypass header skips the cache", r.headers["X-VeraCache"] == "BYPASS")
        r1 = chat(A, "Tell me what the HTTP acronym means.", {**ha, "X-VeraCache-Error-Budget": "0.01"})
        r2 = chat(
            A,
            "Tell me what the HTTP acronym means.",
            {**ha, "X-VeraCache-Error-Budget": "0.05", "X-VeraCache-Bypass": "1"},
        )
        v1 = r1.json()["veracache"]
        check(
            "per-request error budget header",
            v1.get("error_budget") == 0.01 and float(r1.headers.get("X-VeraCache-Threshold") or 0) > 0.9,
            f"status={v1.get('status')} threshold@1%={r1.headers.get('X-VeraCache-Threshold')} "
            f"bypass status={r2.headers.get('X-VeraCache')}",
        )
        out = subprocess.run(cli + ["health"], cwd=ROOT, env=env, capture_output=True, text=True)
        check("CLI health", out.returncode == 0 and json.loads(out.stdout)["status"] == "ok")
        out = subprocess.run(cli + ["entries", "--tenant", "alpha"], cwd=ROOT, env=env, capture_output=True, text=True)
        check("CLI entries", out.returncode == 0 and "alpha" in out.stdout)
        import sqlite3

        uv = sqlite3.connect(f"{tmp}/vc_8011.db").execute("PRAGMA user_version").fetchone()[0]
        check("schema migrations applied (SQLite user_version)", uv >= 1, f"user_version={uv}")
    finally:
        pa.send_signal(signal.SIGTERM)
        try:
            code = pa.wait(30)
        except subprocess.TimeoutExpired:
            pa.kill()
            code = None
        log = Path(f"{tmp}/vc_8011.log").read_text()
        # uvicorn re-raises the signal after a clean shutdown, so the exit status is -SIGTERM
        check(
            "graceful shutdown on SIGTERM",
            code in (0, -signal.SIGTERM) and "VeraCache stopped" in log and "Application shutdown complete" in log,
            f"exit={code}",
        )
        lines = [x for x in log.splitlines() if x.startswith("{")]
        check("structured JSON logs", lines and all(json.loads(x).get("level") for x in lines), f"{len(lines)} lines")

    # rate limiting + upstream failure on a second instance
    B = "http://127.0.0.1:8012"
    pb = start(8012, {**common, "RATE_LIMIT_RPM": "30", "RATE_LIMIT_BURST": "3", "VERIFIER": ""}, tmp)
    try:
        codes = [chat(B, "Say OK.", {"X-VeraCache-Tenant": "burst"}).status_code for _ in range(4)]
        r = chat(B, "Say OK.", {"X-VeraCache-Tenant": "burst"})
        check(
            "rate limit: burst 3 then 429 with Retry-After",
            codes == [200, 200, 200, 429] and r.status_code == 429 and int(r.headers["Retry-After"]) >= 1,
            str(codes),
        )
        check("rate limit is per tenant", chat(B, "Say OK.", {"X-VeraCache-Tenant": "other"}).status_code == 200)
    finally:
        pb.send_signal(signal.SIGTERM)
        pb.wait(30)
    C = "http://127.0.0.1:8013"
    pc = start(8013, {**common, "UPSTREAM_BASE_URL": "http://127.0.0.1:9/v1", "VERIFIER": ""}, tmp)
    try:
        r = chat(C, "Hello?")
        check(
            "upstream down -> 502 upstream_error, health degraded",
            r.status_code == 502 and httpx.get(f"{C}/health").status_code == 503,
        )
    finally:
        pc.send_signal(signal.SIGTERM)
        pc.wait(30)
    bad = subprocess.run(
        [sys.executable, "-m", "veracache.app"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "ERROR_BUDGET": "5", "DATABASE_URL": "memory://"},
        timeout=120,
    )
    check("config validation: bad ERROR_BUDGET refuses to start", bad.returncode != 0 and "ERROR_BUDGET" in bad.stderr)

    pairs = Path(tmp) / "pairs.csv"
    pairs.write_text(
        "text_a,text_b,label\n"
        + "".join(
            f"How do I reset my password {i}?,How can I reset my password {i}?,1\n"
            f"How do I reset my password {i}?,How do I delete my account {i}?,0\n"
            for i in range(40)
        )
    )
    out = subprocess.run(
        [sys.executable, "-m", "veracache.cli", "calibrate", str(pairs), "--out", str(Path(tmp) / "cal.json")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    ok = out.returncode == 0 and json.loads(out.stdout)["pairs"] == 80 and (Path(tmp) / "cal.json").exists()
    check(
        "CLI calibrate (custom pairs -> calibration file)", ok, out.stdout.strip()[-120:] if ok else out.stderr[-200:]
    )

    RESULTS.mkdir(exist_ok=True)
    out = {
        "when": time.strftime("%Y-%m-%d %H:%M %z"),
        "upstream": a.upstream,
        "model": a.model,
        "passed": sum(c["ok"] for c in CHECKS),
        "total": len(CHECKS),
        "checks": CHECKS,
        "info": INFO,
    }
    (RESULTS / "live_feature_check.json").write_text(json.dumps(out, indent=2))
    print(f"\n{out['passed']}/{out['total']} live checks passed")
    return 0 if out["passed"] == out["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
