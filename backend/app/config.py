"""Backend settings, read from environment variables (12-factor style).

Everything the backend talks to is configurable, so the same image runs on a laptop
(defaults below) and inside docker-compose (service names in docker-compose.yml).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # model servers (MLflow `models serve`); canary is optional, weight 0..1
    """Backend settings, read from environment variables (see the LLD, section 9)."""
    model_url: str = field(default_factory=lambda: _env("MODEL_URL", "http://127.0.0.1:5001"))
    canary_model_url: str = field(default_factory=lambda: _env("CANARY_MODEL_URL", ""))
    canary_weight: float = field(default_factory=lambda: float(_env("CANARY_WEIGHT", "0")))
    model_timeout_s: float = field(default_factory=lambda: float(_env("MODEL_TIMEOUT_S", "3")))

    # MLflow tracking server, only used by the pipeline console
    mlflow_url: str = field(
        default_factory=lambda: _env("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    )
    mlflow_experiment: str = field(
        default_factory=lambda: _env("MLFLOW_EXPERIMENT", "cinematch-recsys")
    )
    model_name: str = field(default_factory=lambda: _env("MODEL_NAME", "cinematch-recommender"))
    alertmanager_url: str = field(
        default_factory=lambda: _env("ALERTMANAGER_URL", "http://127.0.0.1:9093")
    )

    # semantic search: Qdrant (":memory:" in tests) + the query embedding model
    qdrant_url: str = field(default_factory=lambda: _env("QDRANT_URL", "http://127.0.0.1:6333"))
    search_alias: str = field(default_factory=lambda: _env("SEARCH_ALIAS", "movies"))
    search_model: str = field(
        default_factory=lambda: _env("SEARCH_MODEL", "BAAI/bge-small-en-v1.5")
    )

    # files produced by the DVC pipeline (read-only) and the app's own database
    repo_dir: Path = field(default_factory=lambda: Path(_env("REPO_DIR", ".")))
    serving_dir: Path = field(default_factory=lambda: Path(_env("SERVING_DIR", "data/serving")))
    app_db: Path = field(default_factory=lambda: Path(_env("APP_DB", "data/app/app.db")))
    # Feast repo (Phase 2); registry + online store sit next to it in data/feature_store/
    feature_repo: str = field(default_factory=lambda: _env("FEATURE_REPO", ""))

    default_k: int = field(default_factory=lambda: int(_env("DEFAULT_K", "10")))
    max_k: int = field(default_factory=lambda: int(_env("MAX_K", "50")))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o.strip()
            for o in _env("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",")
            if o.strip()
        )
    )

    @property
    def reports_dir(self) -> Path:
        """Folder with the DVC stage reports (reports/ in the repo)."""
        return self.repo_dir / "reports"

    @property
    def feature_repo_dir(self) -> Path:
        """Feast repo folder: FEATURE_REPO if set, else feature_repo/ in the repo."""
        return Path(self.feature_repo) if self.feature_repo else self.repo_dir / "feature_repo"

    @property
    def monitoring_dir(self) -> Path:
        """Written by the weekly replay job (cinematch.monitoring.replay)."""
        return self.repo_dir / "monitoring_state"

    def validate(self) -> None:
        """Reject inconsistent settings early (canary weight outside 0..1, or a weight without a
        URL).
        """
        if not 0.0 <= self.canary_weight <= 1.0:
            raise ValueError(f"CANARY_WEIGHT must be within 0..1, got {self.canary_weight}")
        if self.canary_weight > 0 and not self.canary_model_url:
            raise ValueError("CANARY_WEIGHT > 0 but CANARY_MODEL_URL is not set")


@lru_cache
def get_settings() -> Settings:
    """Settings from the environment, validated."""
    settings = Settings()
    settings.validate()
    return settings
