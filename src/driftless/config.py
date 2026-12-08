"""Application settings; credentials are never embedded in source."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", validate_default=True)

    bfl_api_key: SecretStr = SecretStr("")
    anthropic_api_key: SecretStr = SecretStr("")
    # Haiku 5.5 is ~20x cheaper than Sonnet 5.5 and is plenty for a yes/no visual check.
    judge_model: str = "claude-haiku-5-5"
    judge_effort: str = "low"
    judge_image_max_side: int = Field(default=768, ge=256, le=1568)
    min_score: int = Field(default=7, ge=1, le=10)
    max_retries: int = Field(default=3, ge=0)
    lpips_max: float = Field(default=0.05, ge=0)
    dino_min: float = Field(default=0.85, ge=0, le=1)
    judge_input_usd_per_million: float = Field(default=0.10, ge=0)
    judge_output_usd_per_million: float = Field(default=0.50, ge=0)
    # Content-addressed cache of paid results; reruns of identical calls cost nothing.
    cache_enabled: bool = True
    # Longest side for images accepted by the API/UI; keeps Klein in its cheapest tier.
    max_input_side: int = Field(default=1024, ge=256, le=2048)
    # Hard daily spend ceiling for the public API/web demo (0 disables paid calls).
    daily_budget_usd: float = Field(default=1.0, ge=0)
    # Optional shared code required for paid API calls on a public deployment.
    access_code: SecretStr = SecretStr("")
    aws_region: str = "us-east-1"
    s3_bucket: str = ""
    data_dir: Path = Path("data")
    cost_log_path: Path = Path("logs/costs.jsonl")

    @field_validator("cost_log_path", mode="after")
    @classmethod
    def absolute_log_path(cls, value: Path) -> Path:
        return value.expanduser().resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
