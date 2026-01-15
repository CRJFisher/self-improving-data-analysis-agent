from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Ignore extra env vars like ANTHROPIC_API_KEY
    )

    claude_model: str = "claude-sonnet-4-5"
    data_path: str = "data/FUN_company_pl_actuals_dataset.csv"
    improvements_path: str = "improvements/"
    log_level: str = "INFO"


def load_config() -> Config:
    """Load configuration from environment variables and .env file."""
    return Config()
