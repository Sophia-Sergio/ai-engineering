from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["openai", "anthropic"] = "anthropic"

    openai_api_key: str = ""
    anthropic_api_key: str = ""

    openai_model: str = "gpt-4o-mini"
    anthropic_model: str = "claude-haiku-4-5"

    # Provider to rotate to when the primary one is rate limited or failing.
    llm_fallback_provider: Literal["openai", "anthropic"] | None = None

    # Per-request timeout and same-provider retries (with backoff) on timeouts.
    llm_timeout_seconds: float = 30.0
    llm_timeout_retries: int = 2

    # Logging: readable console in development, JSON when ENV=production.
    env: str = "development"
    log_level: str = "INFO"

    # Exact-match response cache. Redis when REDIS_URL is set, in memory otherwise.
    cache_enabled: bool = True
    cache_ttl_seconds: int = 86400  # 24 hours
    redis_url: str | None = None

    # Guardrails. "log" records violations without blocking, to measure false positives.
    guardrails_mode: Literal["block", "log"] = "block"
    moderation_enabled: bool = True
    # A second model call reviews each new estimate. "log" only records the verdict.
    judge_mode: Literal["off", "log", "block"] = "log"

    # Semantic cache (needs REDIS_URL with Redis Stack, and an OpenAI key for embeddings).
    # Log only by default: watch the similarity scores before serving hits.
    semantic_cache_enabled: bool = True
    semantic_cache_log_only: bool = True
    semantic_cache_threshold: float = 0.92
    embedding_model: str = "text-embedding-3-small"

    # Where the Streamlit form finds the estimation service.
    api_url: str = "http://localhost:8000"

    def llm_model_for(self, provider: str) -> str:
        """Model string in LiteLLM format: '<provider>/<model>'."""
        model = {"openai": self.openai_model, "anthropic": self.anthropic_model}
        return f"{provider}/{model[provider]}"

    def api_key_for(self, provider: str) -> str:
        return {"openai": self.openai_api_key, "anthropic": self.anthropic_api_key}[
            provider
        ]


settings = Settings()
