from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    market_data_api_key: SecretStr | None = Field(default=None, exclude=True)
    market_data_base_url: str | None = None
    news_api_key: SecretStr | None = Field(default=None, exclude=True)
    news_api_base_url: str | None = None
    openai_api_key: SecretStr | None = Field(default=None, exclude=True)
    openai_model: str | None = None
    huggingface_token: SecretStr | None = Field(default=None, exclude=True)
    sentiment_backend: Literal["lexical", "huggingface"] = "lexical"
    huggingface_model_id: str = "ProsusAI/finbert"
    sec_user_agent: str = "EvidenceAlpha contact@example.com"
    mock_mode: bool = True
    database_path: Path = Path("./data/evidence_alpha.db")
    default_watchlist: list[str] = Field(
        default_factory=lambda: ["NVDA", "AMD", "MSFT", "AMZN", "AAPL"]
    )
    news_lookback_hours: int = Field(default=24, gt=0)
    minimum_confidence: float = Field(default=0.70, ge=0.0, le=1.0)
    http_timeout_seconds: float = Field(default=15.0, gt=0)

    @field_validator("default_watchlist", mode="before")
    @classmethod
    def normalize_watchlist(cls, value: Any) -> list[str]:
        values = value.split(",") if isinstance(value, str) else value
        if not isinstance(values, (list, tuple, set)):
            message = "DEFAULT_WATCHLIST must be a comma-separated string or list"
            raise ValueError(message)
        return [str(item).strip().upper() for item in values if str(item).strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""

    return Settings()
