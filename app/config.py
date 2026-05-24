from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    openai_api_key: str = Field(..., alias="OPENAI_API_KEY")
    openai_model: str = Field("gpt-4.1-mini", alias="OPENAI_MODEL")
    openai_summarizer_model: str = Field("gpt-4.1-mini", alias="OPENAI_SUMMARIZER_MODEL")
    openai_embedding_model: str = Field("text-embedding-3-small", alias="OPENAI_EMBEDDING_MODEL")
    openai_request_timeout_s: float = Field(60.0, alias="OPENAI_REQUEST_TIMEOUT_S")
    openai_temperature: float = Field(0.2, alias="OPENAI_TEMPERATURE")
    openai_summarizer_temperature: float = Field(0.0, alias="OPENAI_SUMMARIZER_TEMPERATURE")

    database_url: str = Field(
        "postgresql://postgres:postgres@localhost:5432/sra",
        alias="DATABASE_URL",
    )
    redis_url: str = Field("redis://localhost:6379/0", alias="REDIS_URL")

    repo_backend: Literal["json_file", "postgres"] = Field("json_file", alias="REPO_BACKEND")
    seeds_dir: str = Field("seeds", alias="SEEDS_DIR")
    seed_on_boot: bool = Field(True, alias="SEED_ON_BOOT")

    compaction_threshold_tokens: int = Field(24000, alias="COMPACTION_THRESHOLD_TOKENS")
    keep_last_k_turns: int = Field(4, alias="KEEP_LAST_K_TURNS")
    max_graph_steps: int = Field(12, alias="MAX_GRAPH_STEPS")

    api_key: str | None = Field(None, alias="API_KEY")
    cors_origins: str = Field("*", alias="CORS_ORIGINS")
    rate_limit_per_minute: int = Field(60, alias="RATE_LIMIT_PER_MINUTE")
    log_level: str = Field("INFO", alias="LOG_LEVEL")
    debug_endpoints: bool = Field(False, alias="DEBUG_ENDPOINTS")

    session_cache_ttl_s: int = Field(3600, alias="SESSION_CACHE_TTL_S")
    turn_lock_ttl_ms: int = Field(30000, alias="TURN_LOCK_TTL_MS")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
