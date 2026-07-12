import pytest
from pydantic import ValidationError

from evidence_alpha.config import Settings


def test_default_settings_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEFAULT_WATCHLIST", raising=False)
    settings = Settings(_env_file=None)
    assert settings.mock_mode is True
    assert settings.default_watchlist == ["NVDA", "AMD", "MSFT", "AMZN", "AAPL"]
    assert settings.market_data_api_key is None


def test_watchlist_normalization() -> None:
    settings = Settings(default_watchlist=" nvda, AMD, ,msft ", _env_file=None)
    assert settings.default_watchlist == ["NVDA", "AMD", "MSFT"]


def test_invalid_timeout_validation() -> None:
    with pytest.raises(ValidationError):
        Settings(http_timeout_seconds=0, _env_file=None)
