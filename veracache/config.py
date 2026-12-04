"""Runtime configuration, loaded from environment variables / .env, validated at start-up."""

from __future__ import annotations

import re
from functools import lru_cache

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

TENANT_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- storage -----------------------------------------------------------
    database_url: str = "postgresql://veracache:veracache@127.0.0.1:5432/veracache"
    cache_table: str = "vc_cache"
    max_entries: int = 0  # 0 = unlimited; otherwise least-recently-used entries are evicted

    # --- upstream LLM (any OpenAI-compatible server: Ollama, LiteLLM, vLLM, Routelligence) --
    upstream_base_url: str = "http://127.0.0.1:11434/v1"
    upstream_api_key: str = "ollama"  # Ollama ignores it; LiteLLM may need one
    llm_model: str = "llama3.2:1b"
    upstream_timeout_s: float = 300.0

    # --- embeddings ----------------------------------------------------------
    embed_backend: str = "fastembed"  # fastembed | ollama
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embed_dim: int = 384
    ollama_url: str = "http://127.0.0.1:11434"  # used when embed_backend=ollama

    # --- cache policy -------------------------------------------------------
    default_threshold: float = 0.90  # used when no calibration file is present
    calibration_file: str = "results/calibration.json"
    error_budget: float = 0.02  # which calibrated budget to use by default
    cache_ttl_seconds: int = 86400  # 0 = never expire
    top_k: int = 3
    enable_guards: bool = True

    # --- optional cross-encoder verifier (v0.2) -------------------------------
    verifier: str = ""  # "" = off | "cross-encoder" | "<hf-repo-or-local-dir>#<onnx file>"
    verifier_calibration_file: str = "results/calibration_verifier.json"
    verifier_min_similarity: float = 0.70  # cosine floor for candidates sent to the verifier
    verifier_default_threshold: float = 0.99  # used if no verifier calibration file matches

    # --- pricing assumption used only for the "estimated cost saved" metric --
    price_input_per_mtok: float = 0.15
    price_output_per_mtok: float = 0.60

    # --- security / multi-tenancy --------------------------------------------
    api_keys: str = ""  # "key1:tenantA,key2:tenantB"; empty = no client auth (local use)
    admin_token: str = ""  # if set, /admin/* requires header X-Admin-Token; else localhost only
    rate_limit_rpm: float = 0  # per tenant; 0 = off
    rate_limit_burst: int = 0  # bucket size; 0 = same as rpm
    max_body_bytes: int = 1_000_000

    log_format: str = "json"  # json | text
    log_level: str = "INFO"
    host: str = "127.0.0.1"
    port: int = 8000

    @field_validator("database_url")
    @classmethod
    def _db(cls, v):
        if not v.startswith(("postgresql://", "postgres://", "sqlite:///", "memory://")):
            raise ValueError("DATABASE_URL must start with postgresql://, sqlite:/// or memory://")
        return v

    @field_validator("error_budget")
    @classmethod
    def _budget(cls, v):
        if not 0 < v < 1:
            raise ValueError("ERROR_BUDGET must be between 0 and 1 (e.g. 0.02)")
        return v

    @field_validator("default_threshold", "verifier_min_similarity", "verifier_default_threshold")
    @classmethod
    def _unit(cls, v):
        if not 0 <= v <= 1.01:
            raise ValueError("thresholds must be in [0, 1]")
        return v

    @field_validator("embed_backend")
    @classmethod
    def _backend(cls, v):
        if v not in ("fastembed", "ollama"):
            raise ValueError("EMBED_BACKEND must be fastembed or ollama")
        return v

    @field_validator("log_format")
    @classmethod
    def _logfmt(cls, v):
        if v not in ("json", "text"):
            raise ValueError("LOG_FORMAT must be json or text")
        return v

    @field_validator("cache_table")
    @classmethod
    def _table(cls, v):
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", v):
            raise ValueError("CACHE_TABLE must be a lowercase SQL identifier")
        return v

    @model_validator(mode="after")
    def _ranges(self):
        if not 1 <= self.port <= 65535:
            raise ValueError("PORT must be 1-65535")
        for n in ("top_k", "max_entries", "cache_ttl_seconds", "rate_limit_burst", "max_body_bytes"):
            if getattr(self, n) < 0:
                raise ValueError(f"{n.upper()} must be >= 0")
        if self.rate_limit_rpm < 0:
            raise ValueError("RATE_LIMIT_RPM must be >= 0")
        self.tenant_keys()  # validates API_KEYS format
        return self

    def tenant_keys(self) -> dict[str, str]:
        """Parse API_KEYS into {key: tenant}."""
        out = {}
        for item in filter(None, (x.strip() for x in self.api_keys.split(","))):
            key, sep, tenant = item.rpartition(":")
            if not sep or not key or not TENANT_RE.match(tenant):
                raise ValueError("API_KEYS must look like 'key1:tenant1,key2:tenant2' (tenant: letters, digits, _.-)")
            if len(key) < 8:
                raise ValueError("each API key must be at least 8 characters")
            out[key] = tenant
        return out


@lru_cache
def get_settings() -> Settings:
    return Settings()
