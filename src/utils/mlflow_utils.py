"""
MLflow utility functions for the Real Estate Investment Advisor project.

Provides:
    - Initialization of MLflow with proper tracking URI & experiment name
    - Simple wrappers to start runs, log params/metrics, and log models
    - Convenience helpers for classification vs regression experiments
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

# ---------------------------------------------------------------------------
# Safe imports for project-local utilities
# ---------------------------------------------------------------------------
try:
    import mlflow
    import mlflow.sklearn  # type: ignore

    from src.config import settings
    from src.utils.logger import get_logger
except ModuleNotFoundError:
    # Fallback path adjustment to make this work when run as a script
    import sys

    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]  # .../real_estate_investment_advisor
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    import mlflow  # type: ignore
    import mlflow.sklearn  # type: ignore

    from src.config import settings  # type: ignore
    from src.utils.logger import get_logger  # type: ignore


logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Initialization helpers
# ---------------------------------------------------------------------------

def init_mlflow(tracking_uri: Optional[str] = None, experiment_name: Optional[str] = None) -> None:
    """
    Initialize MLflow with a tracking URI and experiment.

    Args:
        tracking_uri: Custom tracking URI. If None, uses settings.mlflow.tracking_uri.
        experiment_name: MLflow experiment name. If None, experiment must be set separately.
    """
    uri_to_use = tracking_uri or settings.mlflow.tracking_uri
    mlflow.set_tracking_uri(uri_to_use)
    logger.info(f"MLflow tracking URI set to: {uri_to_use}")

    if experiment_name is not None:
        mlflow.set_experiment(experiment_name)
        logger.info(f"MLflow experiment set to: {experiment_name}")


def init_mlflow_for_classification() -> None:
    """Initialize MLflow for the classification experiment."""
    init_mlflow(
        tracking_uri=settings.mlflow.tracking_uri,
        experiment_name=settings.mlflow.experiment_classification,
    )


def init_mlflow_for_regression() -> None:
    """Initialize MLflow for the regression experiment."""
    init_mlflow(
        tracking_uri=settings.mlflow.tracking_uri,
        experiment_name=settings.mlflow.experiment_regression,
    )


# ---------------------------------------------------------------------------
# Run management
# ---------------------------------------------------------------------------

@contextmanager
def start_run(run_name: Optional[str] = None, tags: Optional[Dict[str, Any]] = None):
    """
    Context manager wrapper around mlflow.start_run.

    Ensures proper closing and logs run information.

    Args:
        run_name: Optional name for the run.
        tags: Optional dictionary of tags to set for the run.

    Yields:
        The active mlflow run object.
    """
    current_experiment = None
    try:
        active_run = mlflow.active_run()
        if active_run is not None:
            current_experiment = mlflow.get_experiment(active_run.info.experiment_id)
        else:
            # No active run; experiment is whichever was set last
            exp_id = mlflow.get_experiment_by_name(
                settings.mlflow.experiment_classification
            ) or mlflow.get_experiment_by_name(settings.mlflow.experiment_regression)
            current_experiment = exp_id
    except Exception:
        current_experiment = None

    logger.info(
        f"Starting MLflow run: {run_name or '<no-name>'} "
        f"in experiment: {getattr(current_experiment, 'name', '<unknown>')}"
    )

    with mlflow.start_run(run_name=run_name) as run:
        if tags:
            mlflow.set_tags(tags)
        try:
            yield run
        finally:
            logger.info(f"Finished MLflow run: {run.info.run_id}")


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

def log_params_dict(params: Mapping[str, Any]) -> None:
    """
    Log a dictionary of parameters to MLflow.

    Args:
        params: Mapping of parameter name -> value.
    """
    if not params:
        return

    clean_params = {str(k): _to_loggable_value(v) for k, v in params.items()}
    mlflow.log_params(clean_params)
    logger.debug(f"Logged params: {list(clean_params.keys())}")


def log_metrics_dict(metrics: Mapping[str, float], step: Optional[int] = None) -> None:
    """
    Log a dictionary of metrics to MLflow.

    Args:
        metrics: Mapping of metric name -> value (numeric).
        step: Optional training step/epoch number.
    """
    if not metrics:
        return

    clean_metrics = {str(k): float(v) for k, v in metrics.items()}
    mlflow.log_metrics(clean_metrics, step=step)
    logger.debug(f"Logged metrics: {clean_metrics}")


def log_artifact(path: str | Path, artifact_path: Optional[str] = None) -> None:
    """
    Log a single local file or directory as an MLflow artifact.

    Args:
        path: Path to the file or directory.
        artifact_path: Optional subdirectory within the run's artifact root.
    """
    p = Path(path)

    if not p.exists():
        logger.warning(f"Artifact path does not exist and will not be logged: {p}")
        return

    if p.is_dir():
        mlflow.log_artifacts(str(p), artifact_path=artifact_path)
        logger.info(f"Logged directory artifacts from: {p} (artifact_path={artifact_path})")
    else:
        mlflow.log_artifact(str(p), artifact_path=artifact_path)
        logger.info(f"Logged artifact file: {p} (artifact_path={artifact_path})")


def log_sklearn_model(
    model: Any,
    artifact_path: str = "model",
    registered_model_name: Optional[str] = None,
) -> None:
    """
    Log a scikit-learn model or Pipeline to MLflow.

    Args:
        model: The fitted scikit-learn estimator or Pipeline.
        artifact_path: Path within the run's artifact URI.
        registered_model_name: Optional name to register the model in the MLflow Model Registry.
    """
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path=artifact_path,
        registered_model_name=registered_model_name,
    )
    logger.info(
        f"Logged sklearn model to MLflow (artifact_path='{artifact_path}', "
        f"registered_model_name='{registered_model_name}')"
    )


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _to_loggable_value(value: Any) -> Any:
    """
    Convert values to a form that is safe to log as an MLflow param.

    - Lists/tuples are converted to comma-separated strings.
    - Complex objects are stringified.
    """
    if isinstance(value, (list, tuple)):
        return ",".join(map(str, value))
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)


# ---------------------------------------------------------------------------
# Self-test when run directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("Running mlflow_utils self-test...")

    init_mlflow_for_classification()

    with start_run(run_name="mlflow_utils_self_test", tags={"module": "mlflow_utils"}) as run:
        log_params_dict({"test_param": 123, "model_type": "dummy"})
        log_metrics_dict({"dummy_metric": 0.987})

    logger.info("mlflow_utils self-test completed.")
