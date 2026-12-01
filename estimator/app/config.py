from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["openai", "anthropic"] = "anthropic"

    openai_api_key: str = ""
    anthropic_api_key: str = ""

    openai_model: str = "gpt-4o-mini"
    anthropic_model: str = "claude-haiku-4-5"

    # Automatic retries (rate limits, 5xx, connection errors) done by the SDK.
    llm_max_retries: int = 2


    @property
    def llm_model(self) -> str:
        """Model string in LiteLLM format: '<provider>/<model>'."""
        model = {"openai": self.openai_model, "anthropic": self.anthropic_model}
        return f"{self.llm_provider}/{model[self.llm_provider]}"

    def api_key_for(self, provider: str) -> str:
        return {"openai": self.openai_api_key, "anthropic": self.anthropic_api_key}[
            provider
        ]


settings = Settings()
