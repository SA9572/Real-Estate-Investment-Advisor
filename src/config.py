"""
Central configuration for the Real Estate Investment Advisor project.

Provides:
- Project & path configuration
- Data / artifacts locations
- MLflow settings
- Training / evaluation defaults
- Flask app settings

All paths are resolved relative to the project root, so the code works
from notebooks, scripts, and when deployed on Render.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Core paths
# ---------------------------------------------------------------------------

# src/config.py -> src -> project root (one level up)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

SRC_DIR: Path = PROJECT_ROOT / "src"
DATA_DIR: Path = PROJECT_ROOT / "data"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
MLRUNS_DIR: Path = PROJECT_ROOT / "mlruns"
APP_DIR: Path = PROJECT_ROOT / "app"


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _get_bool_env(name: str, default: bool = False) -> bool:
    """
    Read a boolean environment variable.
    Accepts: "1", "true", "yes" (case-insensitive) as True.
    """
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y"}


def _get_env(name: str, default: Optional[str] = None) -> Optional[str]:
    """Read an environment variable with an optional default."""
    return os.getenv(name, default)


# ---------------------------------------------------------------------------
# Dataclasses defining structured config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DataConfig:
    """Configuration related to input / output data."""
    base_dir: Path = DATA_DIR

    raw_dir: Path = field(default_factory=lambda: DATA_DIR / "raw")
    interim_dir: Path = field(default_factory=lambda: DATA_DIR / "interim")
    processed_dir: Path = field(default_factory=lambda: DATA_DIR / "processed")

    raw_file: Path = field(
        default_factory=lambda: DATA_DIR / "raw" / "india_housing_prices.csv"
    )
    processed_file: Path = field(
        default_factory=lambda: DATA_DIR / "processed" / "housing_processed.csv"
    )
    processed_with_targets_file: Path = field(
        default_factory=lambda: DATA_DIR / "processed" / "housing_with_targets.csv"
    )


@dataclass(frozen=True)
class ArtifactsConfig:
    """Configuration for persisted artifacts used in training/inference."""
    base_dir: Path = ARTIFACTS_DIR

    preprocessing_dir: Path = field(default_factory=lambda: ARTIFACTS_DIR / "preprocessing")
    models_dir: Path = field(default_factory=lambda: ARTIFACTS_DIR / "models")
    reports_dir: Path = field(default_factory=lambda: ARTIFACTS_DIR / "reports")

    preprocessor_file: Path = field(
        default_factory=lambda: ARTIFACTS_DIR / "preprocessing" / "preprocessor.pkl"
    )
    feature_metadata_file: Path = field(
        default_factory=lambda: ARTIFACTS_DIR / "preprocessing" / "feature_metadata.json"
    )

    classifier_model_file: Path = field(
        default_factory=lambda: ARTIFACTS_DIR / "models" / "classifier_good_investment.pkl"
    )
    regressor_model_file: Path = field(
        default_factory=lambda: ARTIFACTS_DIR / "models" / "regressor_future_price_5y.pkl"
    )

    metrics_summary_file: Path = field(
        default_factory=lambda: ARTIFACTS_DIR / "reports" / "metrics_summary.json"
    )
    eda_report_file: Path = field(
        default_factory=lambda: ARTIFACTS_DIR / "reports" / "eda_report.html"
    )


@dataclass(frozen=True)
class MLflowConfig:
    """
    MLflow tracking and experiment configuration.

    If MLFLOW_TRACKING_URI is set in the environment, it will be used.
    Otherwise, a local `mlruns/` directory in the project root is used.
    """
    tracking_uri: str = field(
        default_factory=lambda: _get_env("MLFLOW_TRACKING_URI") or MLRUNS_DIR.as_uri()
    )

    experiment_classification: str = "RealEstate_GoodInvestment_Classification"
    experiment_regression: str = "RealEstate_FuturePrice_Regression"


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters and defaults for training & evaluation."""
    random_state: int = 42
    test_size: float = 0.2
    default_classification_threshold: float = 0.5

    # RandomForest defaults (can be used by training scripts)
    rf_n_estimators_cls: int = 200
    rf_n_estimators_reg: int = 300
    rf_max_depth: Optional[int] = None


@dataclass(frozen=True)
class AppConfig:
    """Flask app / deployment configuration."""
    env: str = _get_env("APP_ENV", "development")

    # Debug should be False in production; overridden by FLASK_DEBUG
    debug: bool = _get_bool_env("FLASK_DEBUG", default=True)

    host: str = _get_env("FLASK_HOST", "0.0.0.0")
    port: int = int(_get_env("FLASK_PORT", "5000"))

    # Secret key for forms / sessions (override in .env for production)
    secret_key: str = _get_env("FLASK_SECRET_KEY", "dev-secret-key-change-me")


@dataclass(frozen=True)
class LoggingConfig:
    """
    Basic logging configuration values.
    The logger module can use these to configure log format / level.
    """
    level: str = _get_env("LOG_LEVEL", "INFO")
    log_dir: Path = PROJECT_ROOT / "logs"
    log_file: Path = field(default_factory=lambda: PROJECT_ROOT / "logs" / "real_estate_app.log")


@dataclass(frozen=True)
class Settings:
    """
    Aggregated application settings.

    Usage:
        from src.config import settings
        settings.data.raw_file
        settings.artifacts.classifier_model_file
    """
    project_root: Path = PROJECT_ROOT
    src_dir: Path = SRC_DIR
    data: DataConfig = field(default_factory=DataConfig)
    artifacts: ArtifactsConfig = field(default_factory=ArtifactsConfig)
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    app: AppConfig = field(default_factory=AppConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


# Global settings instance used throughout the project
settings = Settings()


# ---------------------------------------------------------------------------
# Utility function to ensure directories exist
# ---------------------------------------------------------------------------

def ensure_directories() -> None:
    """
    Create all key directories (data, artifacts, logs, mlruns) if they
    do not exist. Safe to call multiple times.
    """
    paths_to_create = [
        settings.data.raw_dir,
        settings.data.interim_dir,
        settings.data.processed_dir,
        settings.artifacts.preprocessing_dir,
        settings.artifacts.models_dir,
        settings.artifacts.reports_dir,
        settings.logging.log_dir,
        MLRUNS_DIR,
    ]
    for path in paths_to_create:
        path.mkdir(parents=True, exist_ok=True)


# Ensure base directories exist at import-time (optional but convenient)
ensure_directories()


if __name__ == "__main__":
    # Simple debug print so running `python src/config.py` is useful
    print("Project root:", settings.project_root)
    print("Raw data file:", settings.data.raw_file)
    print("Processed data file:", settings.data.processed_file)
    print("MLflow tracking URI:", settings.mlflow.tracking_uri)
    print("Artifacts (models) dir:", settings.artifacts.models_dir)
