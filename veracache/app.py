"""VeraCache proxy: OpenAI-compatible /v1/chat/completions with an error-bounded semantic cache."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse

from . import __version__
from .cache import Decision, SemanticCache, namespace_for, prompt_hash
from .calibration import CalibrationTable
from .config import TENANT_RE, Settings, get_settings
from .embeddings import make_embedder
from .guards import cacheable
from .metrics import Metrics
from .ratelimit import RateLimiter
from .store import make_store
from .verifier import make_verifier

log = logging.getLogger("veracache")
TRUE = {"1", "true", "yes", "on"}
LOCAL = ("127.0.0.1", "::1", "localhost", "testclient")
OVERRIDES: dict = {}  # tests inject {"embedder", "store", "transport", "settings", "verifier"}
STATIC = Path(__file__).parent / "static"


class JsonFormatter(logging.Formatter):
    def format(self, r: logging.LogRecord) -> str:
        d = {
            "ts": self.formatTime(r, "%Y-%m-%dT%H:%M:%S%z"),
            "level": r.levelname,
            "logger": r.name,
            "msg": r.getMessage(),
        }
        d.update(getattr(r, "fields", {}) or {})
        if r.exc_info:
            d["exc"] = self.formatException(r.exc_info)
        return json.dumps(d, default=str)


def setup_logging(fmt: str = "json", level: str = "INFO") -> None:
    h = logging.StreamHandler()
    h.setFormatter(
        JsonFormatter() if fmt == "json" else logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [h]
    root.setLevel(level)
    logging.getLogger("httpx").setLevel(logging.WARNING)


class State:
    settings: Settings
    embedder = None
    store = None
    verifier = None
    cache: SemanticCache
    calib: CalibrationTable | None = None
    http: httpx.AsyncClient
    metrics: Metrics
    limiter: RateLimiter
    keys: dict[str, str]
    ready: bool = False


S = State()


def calibration_key(embed_model: str, verifier) -> str:
    return embed_model if verifier is None else f"{embed_model}|verifier={verifier.model_name}"


def load_calibration(path: str, key: str) -> CalibrationTable | None:
    p = Path(path)
    if not p.exists():
        log.warning("no calibration file at %s; using the default threshold", path)
        return None
    t = CalibrationTable.load(p)
    if t.embed_model != key:
        log.warning(
            "calibration file %s was made for %s but this setup is %s - ignoring it (recalibrate!)",
            path,
            t.embed_model,
            key,
        )
        return None
    return t


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = S.settings = OVERRIDES.get("settings") or get_settings()
    S.keys = s.tenant_keys()
    S.embedder = OVERRIDES.get("embedder") or make_embedder(s.embed_backend, s.embed_model, s.ollama_url)
    S.store = OVERRIDES.get("store") or make_store(s.database_url, S.embedder.dim, s.cache_table)
    if "verifier" in OVERRIDES:
        S.verifier = OVERRIDES["verifier"]
    else:
        try:
            S.verifier = make_verifier(s.verifier)
        except Exception:  # e.g. model download failed: degrade to cosine-only decisions (still calibrated)
            log.exception("could not load verifier %r; continuing with cosine-only decisions", s.verifier)
            S.verifier = None
    S.cache = SemanticCache(
        S.store, "semantic", s.enable_guards, s.top_k, verifier=S.verifier, min_similarity=s.verifier_min_similarity
    )
    key = calibration_key(s.embed_model, S.verifier)
    S.calib = load_calibration(s.verifier_calibration_file if S.verifier else s.calibration_file, key)
    S.metrics = Metrics()
    S.limiter = RateLimiter(s.rate_limit_rpm, s.rate_limit_burst)
    S.http = httpx.AsyncClient(
        base_url=s.upstream_base_url.rstrip("/"),
        timeout=s.upstream_timeout_s,
        transport=OVERRIDES.get("transport"),
        headers={"Authorization": f"Bearer {s.upstream_api_key}"},
    )
    S.ready = True
    log.info(
        "VeraCache ready",
        extra={
            "fields": {
                "store": type(S.store).__name__,
                "embed": s.embed_model,
                "calibrated": bool(S.calib),
                "verifier": getattr(S.verifier, "model_name", None),
                "tenants": len(set(S.keys.values())),
                "rate_limit_rpm": s.rate_limit_rpm,
                "max_entries": s.max_entries,
            }
        },
    )
    yield
    S.ready = False  # graceful shutdown: readiness fails first, then resources are released
    await S.http.aclose()
    S.store.close()
    log.info("VeraCache stopped")


app = FastAPI(title="VeraCache", version=__version__, lifespan=lifespan)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("unhandled error", extra={"fields": {"path": request.url.path}})
    return _err(500, "internal error in VeraCache (see server logs)")


def _err(status: int, msg: str, headers: dict | None = None, typ: str = "veracache_error") -> JSONResponse:
    return JSONResponse({"error": {"message": msg, "type": typ}}, status_code=status, headers=headers)


def choose_threshold(budget: float, category: str | None, override: str | None) -> tuple[float, str]:
    if override:
        return float(override), "header"
    if S.calib:
        t = S.calib.threshold(budget, category)
        if t is not None:
            return t, f"calibrated(budget={budget})"
    s = S.settings
    return (s.verifier_default_threshold if S.verifier else s.default_threshold), "default"


def client_tenant(request: Request) -> tuple[str | None, JSONResponse | None]:
    """With API_KEYS set, the key decides the tenant. Without it, X-VeraCache-Tenant (or 'default')."""
    h = request.headers
    if S.keys:
        auth = h.get("authorization", "")
        key = auth[7:].strip() if auth.lower().startswith("bearer ") else h.get("x-api-key", "")
        tenant = S.keys.get(key)
        if tenant is None:
            S.metrics.inc("auth_failures")
            return None, _err(401, "missing or invalid API key", {"WWW-Authenticate": "Bearer"}, "auth_error")
        return tenant, None
    tenant = h.get("x-veracache-tenant", "default")
    if not TENANT_RE.match(tenant):
        return None, _err(400, "invalid X-VeraCache-Tenant (letters, digits, _ . - ; max 64)")
    return tenant, None


def admin_error(request: Request) -> JSONResponse | None:
    tok = S.settings.admin_token
    if tok:
        return None if request.headers.get("x-admin-token") == tok else _err(403, "invalid admin token")
    if request.client and request.client.host not in LOCAL:
        return _err(403, "admin endpoints are only allowed from localhost (or set ADMIN_TOKEN)")
    return None


def _content(resp: dict) -> str:
    return ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


async def _store_answer(ns, prompt, emb, resp, category):
    s = S.settings
    usage = resp.get("usage") or {}
    try:
        await asyncio.to_thread(
            S.store.add,
            ns,
            prompt,
            prompt_hash(prompt),
            emb,
            resp,
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
            category,
            s.cache_ttl_seconds,
        )
        if s.max_entries:
            n = await asyncio.to_thread(S.store.evict_lru, s.max_entries)
            if n:
                S.metrics.inc("evictions", n)
    except Exception:
        log.exception("cache store failed")


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    t0 = time.perf_counter()
    s = S.settings
    tenant, err = client_tenant(request)
    if err:
        return err
    ok, retry = S.limiter.allow(tenant)
    if not ok:
        S.metrics.inc("rate_limited")
        return _err(
            429,
            f"rate limit exceeded for tenant '{tenant}'",
            {"Retry-After": str(max(1, round(retry)))},
            "rate_limit_error",
        )
    if int(request.headers.get("content-length") or 0) > s.max_body_bytes:
        return _err(413, f"request body larger than {s.max_body_bytes} bytes")
    try:
        body = await request.json()
    except Exception:
        return _err(400, "invalid JSON body")
    if not isinstance(body, dict):
        return _err(400, "JSON body must be an object")
    messages = body.get("messages") or []
    if not messages or not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return _err(400, "'messages' must be a non-empty list of message objects")
    stream = bool(body.get("stream"))
    model = body.get("model") or s.llm_model
    if model in ("veracache", "default"):
        model = s.llm_model
    body["model"] = model
    last = messages[-1]
    prompt = last.get("content") if isinstance(last.get("content"), str) else None

    h = request.headers
    bypass = h.get("x-veracache-bypass", "").lower() in TRUE or any(
        x in h.get("cache-control", "").lower() for x in ("no-cache", "no-store")
    )
    category = (
        h.get("x-veracache-tag")
        or h.get("x-veracache-category")
        or (body.get("metadata") or {}).get("category")
        or "default"
    )
    try:
        budget = float(h.get("x-veracache-error-budget") or s.error_budget)
        threshold, tsource = choose_threshold(budget, category, h.get("x-veracache-threshold"))
    except ValueError:
        return _err(400, "X-VeraCache-Error-Budget / X-VeraCache-Threshold must be numbers")
    ns = namespace_for(model, messages, tenant)

    emb = None
    if bypass or prompt is None or last.get("role") != "user":
        decision = Decision("BYPASS", reason="client_bypass" if bypass else "non_text_prompt")
    else:
        try:
            emb = (await asyncio.to_thread(S.embedder.embed, [prompt]))[0]
            decision = await asyncio.to_thread(S.cache.lookup, ns, prompt, emb, threshold)
        except Exception:  # fail open: a cache problem must never block the LLM call
            log.exception("cache lookup failed; serving from LLM", extra={"fields": {"model": model}})
            decision, emb = Decision("BYPASS", reason="cache_error"), None

    def info(ms):
        return {
            "status": decision.status,
            "similarity": None if decision.similarity is None else round(decision.similarity, 4),
            "verifier_score": None if decision.verifier_score is None else round(decision.verifier_score, 4),
            "threshold": round(threshold, 4),
            "threshold_source": tsource,
            "error_budget": budget,
            "category": category,
            "tenant": tenant,
            "reason": decision.reason,
            "matched_prompt": decision.entry.prompt if decision.hit else None,
            "latency_ms": round(ms, 2),
        }

    def headers(i):
        out = {
            "X-VeraCache": decision.status,
            "X-VeraCache-Similarity": "" if i["similarity"] is None else str(i["similarity"]),
            "X-VeraCache-Threshold": str(i["threshold"]),
            "X-VeraCache-Latency-Ms": str(i["latency_ms"]),
            "X-VeraCache-Tenant": tenant,
        }
        if decision.reason:
            out["X-VeraCache-Reason"] = decision.reason
        if decision.verifier_score is not None:
            out["X-VeraCache-Verifier-Score"] = str(i["verifier_score"])
        return out

    def finish(ms, saved=(0, 0)):
        i = info(ms)
        S.metrics.record(decision.status, ms, decision.reason, saved, tenant, stream, prompt, i["similarity"])
        log.info(
            "chat_completion",
            extra={
                "fields": {
                    k: i[k]
                    for k in (
                        "status",
                        "similarity",
                        "verifier_score",
                        "threshold",
                        "reason",
                        "latency_ms",
                        "category",
                        "tenant",
                    )
                }
                | {"model": model, "stream": stream}
            },
        )
        return i

    if decision.hit:
        e = decision.entry
        await asyncio.to_thread(S.store.touch, e.id)
        resp = copy.deepcopy(e.response)
        resp["id"] = f"chatcmpl-vc-{uuid.uuid4().hex[:16]}"
        resp["created"] = int(time.time())
        i = finish((time.perf_counter() - t0) * 1000, (e.prompt_tokens, e.completion_tokens))
        if stream:
            return StreamingResponse(_replay_stream(resp, i), media_type="text/event-stream", headers=headers(i))
        resp["veracache"] = i
        return JSONResponse(resp, headers=headers(i))

    store_it = decision.status == "MISS" and emb is not None
    if stream:
        return await _stream_from_upstream(body, ns, prompt, emb, category, store_it, t0, finish, headers, info)
    try:
        up = await S.http.post("/chat/completions", json=body)
    except httpx.HTTPError as ex:
        S.metrics.inc("upstream_errors")
        return _err(502, f"upstream LLM unreachable: {type(ex).__name__}: {ex}", typ="upstream_error")
    if up.status_code != 200:
        S.metrics.inc("upstream_errors")
        return JSONResponse(
            up.json()
            if up.headers.get("content-type", "").startswith("application/json")
            else {"error": {"message": up.text, "type": "upstream_error"}},
            status_code=up.status_code,
        )
    resp = up.json()
    if store_it and _content(resp):
        await _store_answer(ns, prompt, emb, resp, category)
    i = finish((time.perf_counter() - t0) * 1000)
    resp["veracache"] = i
    return JSONResponse(resp, headers=headers(i))


def _sse(obj) -> str:
    return f"data: {json.dumps(obj)}\n\n"


async def _replay_stream(resp: dict, i: dict):
    """Serve a cached answer as an OpenAI-style SSE stream."""
    base = {"id": resp["id"], "object": "chat.completion.chunk", "created": resp["created"], "model": resp.get("model")}
    ch = (resp.get("choices") or [{}])[0]
    yield _sse(
        {
            **base,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": _content(resp)}, "finish_reason": None}],
        }
    )
    yield _sse(
        {
            **base,
            "choices": [{"index": 0, "delta": {}, "finish_reason": ch.get("finish_reason") or "stop"}],
            "veracache": i,
        }
    )
    yield "data: [DONE]\n\n"


async def _stream_from_upstream(body, ns, prompt, emb, category, store_it, t0, finish, headers, info):
    req = S.http.build_request("POST", "/chat/completions", json=body)
    try:
        up = await S.http.send(req, stream=True)
    except httpx.HTTPError as ex:
        S.metrics.inc("upstream_errors")
        return _err(502, f"upstream LLM unreachable: {type(ex).__name__}: {ex}", typ="upstream_error")
    if up.status_code != 200:
        raw = await up.aread()
        await up.aclose()
        S.metrics.inc("upstream_errors")
        try:
            return JSONResponse(json.loads(raw), status_code=up.status_code)
        except ValueError:
            return _err(up.status_code, raw.decode(errors="replace"), typ="upstream_error")

    async def gen():
        parts, finish_reason, usage, meta, done = [], None, None, {}, False
        try:
            async for line in up.aiter_lines():
                yield line + "\n"
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    continue
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                meta = meta or {k: chunk.get(k) for k in ("id", "model", "created")}
                for c in chunk.get("choices") or []:
                    parts.append((c.get("delta") or {}).get("content") or "")
                    finish_reason = c.get("finish_reason") or finish_reason
                usage = chunk.get("usage") or usage
        except Exception:
            log.exception("upstream stream failed; answer not cached")
            S.metrics.inc("upstream_errors")
            store = False
        else:
            store = store_it and done and finish_reason is not None
        finally:
            await up.aclose()
        text = "".join(parts)
        if store and text:
            resp = {
                "id": meta.get("id") or "chatcmpl-vc",
                "object": "chat.completion",
                "created": meta.get("created") or int(time.time()),
                "model": meta.get("model") or body["model"],
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}
                ],
                "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
            await _store_answer(ns, prompt, emb, resp, category)
        finish((time.perf_counter() - t0) * 1000)

    return StreamingResponse(
        gen(), media_type="text/event-stream", headers=headers(info((time.perf_counter() - t0) * 1000))
    )


# ---------------------------------------------------------------- health / metrics / dashboard
@app.get("/live")
async def live():
    return {"status": "alive", "version": __version__}


@app.get("/ready")
async def ready():
    if not S.ready:
        return JSONResponse({"status": "starting_or_stopping"}, status_code=503)
    try:
        await asyncio.to_thread(S.store.count)
    except Exception as ex:
        return JSONResponse({"status": "store_unavailable", "error": str(ex)}, status_code=503)
    return {"status": "ready"}


@app.get("/health")
async def health():
    s = S.settings
    out = {
        "status": "ok",
        "version": __version__,
        "store": type(S.store).__name__,
        "embed_model": s.embed_model,
        "llm_model": s.llm_model,
        "verifier": getattr(S.verifier, "model_name", None),
        "calibrated": S.calib is not None,
        "auth": "api_keys" if S.keys else "none",
        "rate_limit_rpm": s.rate_limit_rpm,
        "max_entries": s.max_entries,
    }
    try:
        out["cache_entries"] = await asyncio.to_thread(S.store.count)
    except Exception as ex:  # pragma: no cover
        out.update(status="degraded", store_error=str(ex))
    try:
        r = await S.http.get("/models", timeout=5)
        out["upstream"] = "ok" if r.status_code == 200 else f"http {r.status_code}"
        if r.status_code != 200:
            out["status"] = "degraded"
    except httpx.HTTPError as ex:
        out.update(status="degraded", upstream=f"unreachable: {ex}")
    return JSONResponse(out, status_code=200 if out["status"] == "ok" else 503)


@app.get("/metrics")
async def metrics():
    entries = await asyncio.to_thread(S.store.count)
    snap = S.metrics.snapshot(S.settings.price_input_per_mtok, S.settings.price_output_per_mtok, entries)
    if S.calib:
        snap["calibration"] = {b: v["global"]["threshold"] for b, v in S.calib.budgets.items()}
    snap["verifier"] = getattr(S.verifier, "model_name", None)
    return snap


@app.get("/metrics/prometheus")
async def metrics_prometheus():
    entries = await asyncio.to_thread(S.store.count)
    txt = S.metrics.prometheus(entries, S.settings.price_input_per_mtok, S.settings.price_output_per_mtok)
    return PlainTextResponse(txt, media_type="text/plain; version=0.0.4")


@app.get("/dashboard")
async def dashboard():
    return HTMLResponse((STATIC / "dashboard.html").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- admin
def _opt(request: Request, name: str) -> str | None:
    v = request.query_params.get(name)
    return v if v not in (None, "") else None


@app.get("/admin/entries")
async def admin_entries(request: Request):
    if e := admin_error(request):
        return e
    limit = min(int(request.query_params.get("limit", 50)), 1000)
    rows = await asyncio.to_thread(S.store.entries, limit, _opt(request, "tenant"), _opt(request, "category"))
    return {"entries": [r.summary() for r in rows]}


@app.get("/admin/recent")
async def admin_recent(request: Request):
    if e := admin_error(request):
        return e
    return {"recent": S.metrics.recent_requests()}


@app.delete("/admin/cache")
async def clear_cache(request: Request):
    if e := admin_error(request):
        return e
    tenant, category = _opt(request, "tenant"), _opt(request, "category") or _opt(request, "tag")
    if tenant is None and category is None:
        await asyncio.to_thread(S.store.clear)
        return {"cleared": True}
    n = await asyncio.to_thread(S.store.delete, tenant, category)
    S.metrics.inc("invalidated", n)
    return {"cleared": True, "deleted": n, "tenant": tenant, "category": category}


@app.delete("/v1/cache")
async def tenant_clear(request: Request):
    """Self-service invalidation: a client can drop its own tenant's entries (optionally one category/tag)."""
    tenant, err = client_tenant(request)
    if err:
        return err
    n = await asyncio.to_thread(S.store.delete, tenant, _opt(request, "category") or _opt(request, "tag"))
    S.metrics.inc("invalidated", n)
    return {"deleted": n, "tenant": tenant}


@app.post("/admin/purge")
async def purge(request: Request):
    if e := admin_error(request):
        return e
    n = await asyncio.to_thread(S.store.purge_expired)
    if S.settings.max_entries:
        n += await asyncio.to_thread(S.store.evict_lru, S.settings.max_entries)
    S.metrics.inc("evictions", n)
    return {"removed": n}


def _as_response(r, model: str) -> dict:
    if isinstance(r, dict):
        return r
    return {
        "id": "chatcmpl-vc-import",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": str(r)}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


@app.post("/admin/import")
async def admin_import(request: Request):
    """Cache warming. Body: JSON Lines (one object per line) or a JSON array. Each object:
    {"prompt": str, "response": str | OpenAI chat.completion, "model"?, "system"?, "messages"? (context),
     "tenant"?, "category"? (or "tag"), "ttl"?, "namespace"? (raw, from /admin/export)}"""
    if e := admin_error(request):
        return e
    raw = (await request.body()).decode("utf-8", errors="replace").strip()
    try:
        items = json.loads(raw) if raw.startswith("[") else [json.loads(x) for x in raw.splitlines() if x.strip()]
    except ValueError as ex:
        return _err(400, f"invalid JSON/JSONL: {ex}")
    s = S.settings
    rows, skipped, errors = [], 0, []
    for n, it in enumerate(items, 1):
        if not isinstance(it, dict) or not isinstance(it.get("prompt"), str) or "response" not in it:
            errors.append(f"line {n}: needs 'prompt' (string) and 'response'")
            continue
        tenant = it.get("tenant") or "default"
        if not TENANT_RE.match(tenant):
            errors.append(f"line {n}: invalid tenant")
            continue
        model = it.get("model") or s.llm_model
        ctx = list(it.get("messages") or [])
        if it.get("system"):
            ctx = [{"role": "system", "content": it["system"]}, *ctx]
        ns = it.get("namespace") or namespace_for(model, [*ctx, {"role": "user", "content": it["prompt"]}], tenant)
        if s.enable_guards and not cacheable(it["prompt"]).ok:
            skipped += 1
            continue
        if await asyncio.to_thread(S.store.exact, ns, prompt_hash(it["prompt"])):
            skipped += 1
            continue
        rows.append((ns, it, _as_response(it["response"], model)))
    if rows:
        embs = await asyncio.to_thread(S.embedder.embed, [it["prompt"] for _, it, _ in rows])
        for (ns, it, resp), emb in zip(rows, embs):
            u = resp.get("usage") or {}
            ttl = it.get("ttl", s.cache_ttl_seconds)
            await asyncio.to_thread(
                S.store.add,
                ns,
                it["prompt"],
                prompt_hash(it["prompt"]),
                emb,
                resp,
                int(u.get("prompt_tokens") or 0),
                int(u.get("completion_tokens") or 0),
                it.get("category") or it.get("tag") or "default",
                int(ttl or 0),
            )
        if s.max_entries:
            S.metrics.inc("evictions", await asyncio.to_thread(S.store.evict_lru, s.max_entries))
    S.metrics.inc("imported", len(rows))
    return {"imported": len(rows), "skipped": skipped, "errors": errors[:50]}


@app.get("/admin/export")
async def admin_export(request: Request):
    if e := admin_error(request):
        return e
    rows = await asyncio.to_thread(S.store.entries, 0, _opt(request, "tenant"), _opt(request, "category"))
    lines = (
        json.dumps(
            {
                "prompt": r.prompt,
                "response": r.response,
                "namespace": r.namespace,
                "tenant": r.tenant,
                "category": r.category,
            }
        )
        + "\n"
        for r in rows
    )
    return StreamingResponse(lines, media_type="application/x-ndjson")


@app.get("/v1/models")
async def models():
    try:
        r = await S.http.get("/models")
    except httpx.HTTPError as ex:
        return _err(502, f"upstream LLM unreachable: {ex}", typ="upstream_error")
    return JSONResponse(r.json(), status_code=r.status_code)


def main():  # `python -m veracache.app`
    import uvicorn

    s = get_settings()
    setup_logging(s.log_format, s.log_level)
    uvicorn.run(
        "veracache.app:app", host=s.host, port=s.port, log_config=None, access_log=False, timeout_graceful_shutdown=20
    )


if __name__ == "__main__":
    main()
