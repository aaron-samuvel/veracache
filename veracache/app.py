"""VeraCache proxy: OpenAI-compatible /v1/chat/completions with an error-bounded semantic cache."""

from __future__ import annotations

import asyncio
import copy
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import __version__
from .cache import SemanticCache, namespace_for, prompt_hash
from .calibration import CalibrationTable
from .config import Settings, get_settings
from .embeddings import make_embedder
from .metrics import Metrics
from .store import make_store

log = logging.getLogger("veracache")
TRUE = {"1", "true", "yes", "on"}
OVERRIDES: dict = {}  # tests inject {"embedder", "store", "transport", "settings"}


class JsonFormatter(logging.Formatter):
    def format(self, r: logging.LogRecord) -> str:
        import json as _json

        d = {
            "ts": self.formatTime(r, "%Y-%m-%dT%H:%M:%S%z"),
            "level": r.levelname,
            "logger": r.name,
            "msg": r.getMessage(),
        }
        d.update(getattr(r, "fields", {}) or {})
        if r.exc_info:
            d["exc"] = self.formatException(r.exc_info)
        return _json.dumps(d, default=str)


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
    cache: SemanticCache
    calib: CalibrationTable | None = None
    http: httpx.AsyncClient
    metrics: Metrics


S = State()


def load_calibration(path: str, embed_model: str) -> CalibrationTable | None:
    p = Path(path)
    if not p.exists():
        return None
    t = CalibrationTable.load(p)
    if t.embed_model != embed_model:
        log.warning(
            "calibration file was made for %s but embedder is %s - ignoring it (recalibrate!)",
            t.embed_model,
            embed_model,
        )
        return None
    return t


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = S.settings = OVERRIDES.get("settings") or get_settings()
    S.embedder = OVERRIDES.get("embedder") or make_embedder(s.embed_backend, s.embed_model, s.ollama_url)
    S.store = OVERRIDES.get("store") or make_store(s.database_url, S.embedder.dim, s.cache_table)
    S.cache = SemanticCache(S.store, "semantic", s.enable_guards, s.top_k)
    S.calib = load_calibration(s.calibration_file, s.embed_model)
    S.metrics = Metrics()
    S.http = httpx.AsyncClient(
        base_url=s.upstream_base_url.rstrip("/"),
        timeout=s.upstream_timeout_s,
        transport=OVERRIDES.get("transport"),
        headers={"Authorization": f"Bearer {s.upstream_api_key}"},
    )
    log.info("VeraCache ready: store=%s embed=%s calib=%s", type(S.store).__name__, s.embed_model, bool(S.calib))
    yield
    await S.http.aclose()
    S.store.close()


app = FastAPI(title="VeraCache", version=__version__, lifespan=lifespan)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("unhandled error", extra={"fields": {"path": request.url.path}})
    return _err(500, "internal error in VeraCache (see server logs)")


def choose_threshold(budget: float, category: str | None, override: str | None) -> tuple[float, str]:
    if override:
        return float(override), "header"
    if S.calib:
        t = S.calib.threshold(budget, category)
        if t is not None:
            return t, f"calibrated(budget={budget})"
    return S.settings.default_threshold, "default"


def _err(status: int, msg: str) -> JSONResponse:
    return JSONResponse({"error": {"message": msg, "type": "veracache_error"}}, status_code=status)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    t0 = time.perf_counter()
    s = S.settings
    try:
        body = await request.json()
    except Exception:
        return _err(400, "invalid JSON body")
    messages = body.get("messages") or []
    if not messages or not isinstance(messages, list):
        return _err(400, "'messages' is required")
    if body.get("stream"):
        return _err(400, "streaming is not supported by VeraCache yet; send stream=false")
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
    category = h.get("x-veracache-category") or (body.get("metadata") or {}).get("category") or "default"
    budget = float(h.get("x-veracache-error-budget") or s.error_budget)
    threshold, tsource = choose_threshold(budget, category, h.get("x-veracache-threshold"))
    ns = namespace_for(model, messages)

    decision, emb = None, None
    if bypass or prompt is None or last.get("role") != "user":
        from .cache import Decision

        decision = Decision("BYPASS", reason="client_bypass" if bypass else "non_text_prompt")
    else:
        try:
            emb = (await asyncio.to_thread(S.embedder.embed, [prompt]))[0]
            decision = await asyncio.to_thread(S.cache.lookup, ns, prompt, emb, threshold)
        except Exception:  # fail open: a cache problem must never block the LLM call
            log.exception("cache lookup failed; serving from LLM", extra={"fields": {"model": model}})
            from .cache import Decision

            decision, emb = Decision("BYPASS", reason="cache_error"), None

    if decision.hit:
        e = decision.entry
        await asyncio.to_thread(S.store.touch, e.id)
        resp = copy.deepcopy(e.response)
        resp["id"] = f"chatcmpl-vc-{uuid.uuid4().hex[:16]}"
        resp["created"] = int(time.time())
        saved = (e.prompt_tokens, e.completion_tokens)
    else:
        try:
            up = await S.http.post("/chat/completions", json=body)
        except httpx.HTTPError as ex:
            return _err(502, f"upstream LLM unreachable: {ex}")
        if up.status_code != 200:
            return JSONResponse(
                up.json()
                if up.headers.get("content-type", "").startswith("application/json")
                else {"error": {"message": up.text}},
                status_code=up.status_code,
            )
        resp = up.json()
        saved = (0, 0)
        if decision.status == "MISS" and emb is not None:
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
            except Exception:
                log.exception("cache store failed")

    ms = (time.perf_counter() - t0) * 1000
    S.metrics.record(decision.status, ms, decision.reason, saved)
    info = {
        "status": decision.status,
        "similarity": None if decision.similarity is None else round(decision.similarity, 4),
        "threshold": round(threshold, 4),
        "threshold_source": tsource,
        "error_budget": budget,
        "category": category,
        "reason": decision.reason,
        "matched_prompt": decision.entry.prompt if decision.hit else None,
        "latency_ms": round(ms, 2),
    }
    resp["veracache"] = info
    log.info(
        "chat_completion",
        extra={
            "fields": {k: info[k] for k in ("status", "similarity", "threshold", "reason", "latency_ms", "category")}
            | {"model": model}
        },
    )
    headers = {
        "X-VeraCache": decision.status,
        "X-VeraCache-Similarity": "" if info["similarity"] is None else str(info["similarity"]),
        "X-VeraCache-Threshold": str(info["threshold"]),
        "X-VeraCache-Latency-Ms": str(info["latency_ms"]),
    }
    if decision.reason:
        headers["X-VeraCache-Reason"] = decision.reason
    return JSONResponse(resp, headers=headers)


@app.get("/health")
async def health():
    out = {
        "status": "ok",
        "version": __version__,
        "store": type(S.store).__name__,
        "embed_model": S.settings.embed_model,
        "llm_model": S.settings.llm_model,
        "calibrated": S.calib is not None,
    }
    try:
        out["cache_entries"] = await asyncio.to_thread(S.store.count)
    except Exception as ex:  # pragma: no cover
        out.update(status="degraded", store_error=str(ex))
    try:
        r = await S.http.get("/models", timeout=5)
        out["upstream"] = "ok" if r.status_code == 200 else f"http {r.status_code}"
    except httpx.HTTPError as ex:
        out.update(status="degraded", upstream=f"unreachable: {ex}")
    return JSONResponse(out, status_code=200 if out["status"] == "ok" else 503)


@app.get("/metrics")
async def metrics():
    entries = await asyncio.to_thread(S.store.count)
    snap = S.metrics.snapshot(S.settings.price_input_per_mtok, S.settings.price_output_per_mtok, entries)
    if S.calib:
        snap["calibration"] = {b: v["global"]["threshold"] for b, v in S.calib.budgets.items()}
    return snap


@app.delete("/admin/cache")
async def clear_cache(request: Request):
    tok = S.settings.admin_token
    if tok and request.headers.get("x-admin-token") != tok:
        return _err(403, "invalid admin token")
    if not tok and request.client and request.client.host not in ("127.0.0.1", "::1", "localhost", "testclient"):
        return _err(403, "cache clear is only allowed from localhost (or set ADMIN_TOKEN)")
    await asyncio.to_thread(S.store.clear)
    return {"cleared": True}


@app.get("/v1/models")
async def models():
    r = await S.http.get("/models")
    return JSONResponse(r.json(), status_code=r.status_code)


def main():  # `python -m veracache.app`
    import uvicorn

    s = get_settings()
    setup_logging(s.log_format, s.log_level)
    uvicorn.run("veracache.app:app", host=s.host, port=s.port, log_config=None, access_log=False)


if __name__ == "__main__":
    main()
