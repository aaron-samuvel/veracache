"""Runtime configuration, loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- storage -----------------------------------------------------------
    database_url: str = "postgresql://veracache:veracache@127.0.0.1:5432/veracache"
    cache_table: str = "vc_cache"

    # --- upstream LLM (any OpenAI-compatible server: Ollama, LiteLLM, vLLM) --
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

    # --- pricing assumption used only for the "estimated cost saved" metric --
    price_input_per_mtok: float = 0.15
    price_output_per_mtok: float = 0.60

    log_format: str = "json"  # json | text
    log_level: str = "INFO"
    admin_token: str = ""  # if set, DELETE /admin/cache requires header X-Admin-Token

    host: str = "127.0.0.1"
    port: int = 8000


@lru_cache
def get_settings() -> Settings:
    return Settings()
