"""Central configuration loaded from environment variables / .env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # LLM
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.6-flash", alias="GEMINI_MODEL")
    gemini_vision_model: str = Field(default="gemini-3.6-flash", alias="GEMINI_VISION_MODEL")
    gemini_fallback_models: str = Field(default="gemini-3.8-flash,gemini-3.7-flash,gemini-3.5-flash-lite",
                                        alias="GEMINI_FALLBACK_MODELS")
    gemini_timeout_s: int = Field(default=120, alias="GEMINI_TIMEOUT_S")
    llm_max_concurrency: int = Field(default=2, ge=1, le=16, alias="LLM_MAX_CONCURRENCY")
    gemini_price_input_per_m: float = Field(default=0.30, alias="GEMINI_PRICE_INPUT_PER_M")
    gemini_price_output_per_m: float = Field(default=2.50, alias="GEMINI_PRICE_OUTPUT_PER_M")

    # Literature
    ncbi_api_key: str = Field(default="", alias="NCBI_API_KEY")
    ncbi_email: str = Field(default="", alias="NCBI_EMAIL")

    # Storage
    data_dir: Path = Field(default=PROJECT_ROOT / "data", alias="SCIDISCOVERY_DATA_DIR")
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", alias="EMBEDDING_MODEL"
    )

    # Sandbox
    sandbox_image: str = Field(default="scidiscovery-sandbox:latest", alias="SANDBOX_IMAGE")
    sandbox_timeout_s: int = Field(default=300, alias="SANDBOX_TIMEOUT_S")
    sandbox_memory: str = Field(default="2g", alias="SANDBOX_MEMORY")
    sandbox_cpus: float = Field(default=2.0, alias="SANDBOX_CPUS")
    sandbox_pids_limit: int = Field(default=256, alias="SANDBOX_PIDS_LIMIT")

    # LaTeX
    latex_engine: str = Field(default="", alias="LATEX_ENGINE")

    # Services
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_url: str = Field(default="http://127.0.0.1:8000", alias="SCIDISCOVERY_API_URL")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @property
    def resolved_data_dir(self) -> Path:
        p = Path(self.data_dir)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def db_path(self) -> Path:
        return self.resolved_data_dir / "scidiscovery.db"

    @property
    def checkpoint_path(self) -> Path:
        return self.resolved_data_dir / "checkpoints.db"

    @property
    def chroma_dir(self) -> Path:
        return self.resolved_data_dir / "chroma"

    def run_dir(self, run_id: str) -> Path:
        p = self.resolved_data_dir / "runs" / run_id
        p.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache
def get_settings() -> Settings:
    return Settings()
