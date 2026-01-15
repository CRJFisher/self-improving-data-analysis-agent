import pytest
from src.config import Config, load_config


def test_config_has_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Config should have sensible defaults for optional fields."""
    # Isolate from .env file by clearing all config-related env vars
    monkeypatch.delenv("CLAUDE_MODEL", raising=False)
    monkeypatch.delenv("DATA_PATH", raising=False)
    monkeypatch.delenv("IMPROVEMENTS_PATH", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)

    config = Config(_env_file=None)  # pyright: ignore[reportCallIssue]

    assert config.claude_model == "claude-sonnet-4-5"
    assert config.data_path == "data/FUN_company_pl_actuals_dataset.csv"
    assert config.improvements_path == "improvements/"
    assert config.log_level == "INFO"


def test_config_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Config should allow overriding defaults via env vars."""
    monkeypatch.setenv("CLAUDE_MODEL", "claude-opus-4")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    config = load_config()

    assert config.claude_model == "claude-opus-4"
    assert config.log_level == "DEBUG"
