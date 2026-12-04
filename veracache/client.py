"""Small synchronous Python client for a running VeraCache proxy.

from veracache.client import VeraCacheClient
vc = VeraCacheClient("http://127.0.0.1:8000", api_key="...", admin_token="...")
r = vc.chat("How do I reverse a list in Python?")
print(r.text, r.cache_status, r.similarity)
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import httpx


@dataclass
class ChatResult:
    text: str
    cache_status: str
    similarity: float | None
    latency_ms: float | None
    raw: dict


class VeraCacheError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


class VeraCacheClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        api_key: str = "",
        admin_token: str = "",
        tenant: str = "",
        timeout: float = 300,
        transport=None,
    ):
        h = {}
        if api_key:
            h["Authorization"] = f"Bearer {api_key}"
        if admin_token:
            h["X-Admin-Token"] = admin_token
        if tenant:
            h["X-VeraCache-Tenant"] = tenant
        self.http = httpx.Client(base_url=base_url.rstrip("/"), headers=h, timeout=timeout, transport=transport)

    def close(self):
        self.http.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def _check(self, r: httpx.Response) -> httpx.Response:
        if r.status_code >= 400:
            try:
                msg = r.json()["error"]["message"]
            except Exception:
                msg = r.text
            raise VeraCacheError(r.status_code, msg)
        return r

    def chat(
        self,
        prompt: str | None = None,
        *,
        messages: list[dict] | None = None,
        model: str | None = None,
        system: str | None = None,
        tag: str | None = None,
        error_budget: float | None = None,
        bypass: bool = False,
        **params,
    ) -> ChatResult:
        msgs = list(messages or [])
        if system:
            msgs.insert(0, {"role": "system", "content": system})
        if prompt is not None:
            msgs.append({"role": "user", "content": prompt})
        h = {}
        if tag:
            h["X-VeraCache-Tag"] = tag
        if error_budget is not None:
            h["X-VeraCache-Error-Budget"] = str(error_budget)
        if bypass:
            h["X-VeraCache-Bypass"] = "1"
        body = {"messages": msgs, **params}
        if model:
            body["model"] = model
        j = self._check(self.http.post("/v1/chat/completions", json=body, headers=h)).json()
        info = j.get("veracache") or {}
        return ChatResult(
            j["choices"][0]["message"]["content"],
            info.get("status", ""),
            info.get("similarity"),
            info.get("latency_ms"),
            j,
        )

    def stream(self, prompt: str, **params) -> Iterator[str]:
        """Yield content deltas of an SSE stream (cached answers stream too)."""
        body = {"messages": [{"role": "user", "content": prompt}], "stream": True, **params}
        with self.http.stream("POST", "/v1/chat/completions", json=body) as r:
            if r.status_code >= 400:
                r.read()
                self._check(r)
            for line in r.iter_lines():
                if line.startswith("data: ") and line[6:].strip() != "[DONE]":
                    for c in json.loads(line[6:]).get("choices") or []:
                        d = (c.get("delta") or {}).get("content")
                        if d:
                            yield d

    def health(self) -> dict:
        return self.http.get("/health").json()

    def stats(self) -> dict:
        return self._check(self.http.get("/metrics")).json()

    def prometheus(self) -> str:
        return self._check(self.http.get("/metrics/prometheus")).text

    def entries(self, limit: int = 50, tenant: str | None = None, category: str | None = None) -> list[dict]:
        p = {k: v for k, v in {"limit": limit, "tenant": tenant, "category": category}.items() if v is not None}
        return self._check(self.http.get("/admin/entries", params=p)).json()["entries"]

    def clear(self, tenant: str | None = None, category: str | None = None) -> dict:
        p = {k: v for k, v in {"tenant": tenant, "category": category}.items() if v}
        return self._check(self.http.delete("/admin/cache", params=p)).json()

    def purge(self) -> dict:
        return self._check(self.http.post("/admin/purge")).json()

    def import_items(self, items: Iterable[dict]) -> dict:
        body = "\n".join(json.dumps(x) for x in items)
        return self._check(
            self.http.post("/admin/import", content=body, headers={"Content-Type": "application/x-ndjson"})
        ).json()

    def import_file(self, path: str | Path) -> dict:
        body = Path(path).read_text(encoding="utf-8")
        return self._check(
            self.http.post("/admin/import", content=body, headers={"Content-Type": "application/x-ndjson"})
        ).json()

    def export_file(self, path: str | Path, tenant: str | None = None) -> int:
        p = {"tenant": tenant} if tenant else {}
        text = self._check(self.http.get("/admin/export", params=p)).text
        Path(path).write_text(text, encoding="utf-8")
        return len([x for x in text.splitlines() if x.strip()])
