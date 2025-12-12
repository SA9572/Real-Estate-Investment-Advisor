"""
Model registry utilities for Real Estate Investment Advisor.

Provides:
- Local artifact-based registry (always available)
- Optional MLflow model registry helpers (works when MLflow is installed and
  the tracking server supports model registry)

Local registry layout:
artifacts/models/<model_name>/
    v1/
      model.pkl
      metadata.json
    v2/
      model.pkl
      metadata.json

Primary functions:
- register_local_model(...)
- list_local_models(...)
- list_local_model_versions(...)
- get_latest_local_model_path(...)
- load_local_model(...)
- register_model_with_mlflow(...)  # best-effort, may raise if MLflow not configured
- promote_mlflow_model_version(...)  # best-effort
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib

# Safe imports for project-local utilities
try:
    from src.config import settings
    from src.utils.logger import get_logger
    from src.utils.io_utils import save_json, load_json, ensure_dir
except ModuleNotFoundError:
    # Allow running this module directly
    import sys

    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.config import settings  # type: ignore
    from src.utils.logger import get_logger  # type: ignore
    from src.utils.io_utils import save_json, load_json, ensure_dir  # type: ignore

logger = get_logger(__name__)

# Optional MLflow imports (best-effort)
try:
    import mlflow
    from mlflow.exceptions import MlflowException  # type: ignore
    MLflow_AVAILABLE = True
except Exception:
    MLflow_AVAILABLE = False


@dataclass
class ModelVersionMetadata:
    version: int
    created_at: str  # ISO timestamp
    source_path: str  # original source path (if provided)
    run_id: Optional[str] = None
    metrics: Optional[Dict[str, float]] = None
    notes: Optional[str] = None


# -------------------------
# Local registry helpers
# -------------------------


def _model_base_dir(model_name: str) -> Path:
    """Return path for local model name directory."""
    return settings.artifacts.models_dir / model_name


def _version_dir(model_name: str, version: int) -> Path:
    return _model_base_dir(model_name) / f"v{version}"


def _read_metadata(path: Path) -> Optional[Dict[str, Any]]:
    meta_path = path / "metadata.json"
    if not meta_path.exists():
        return None
    try:
        return load_json(meta_path)
    except Exception:
        logger.exception("Failed to read metadata at %s", meta_path)
        return None


def list_local_models() -> List[str]:
    """
    List model names available in local artifacts/models directory.
    """
    base = settings.artifacts.models_dir
    if not base.exists():
        return []
    return [p.name for p in base.iterdir() if p.is_dir()]


def list_local_model_versions(model_name: str) -> List[ModelVersionMetadata]:
    """
    List versions for a given local model name, sorted by version ascending.
    """
    base = _model_base_dir(model_name)
    versions: List[ModelVersionMetadata] = []
    if not base.exists():
        return versions

    for vdir in sorted(base.iterdir()):
        if not vdir.is_dir():
            continue
        meta = _read_metadata(vdir)
        if meta:
            try:
                mv = ModelVersionMetadata(
                    version=int(vdir.name.lstrip("v")),
                    created_at=meta.get("created_at", ""),
                    source_path=meta.get("source_path", ""),
                    run_id=meta.get("run_id"),
                    metrics=meta.get("metrics"),
                    notes=meta.get("notes"),
                )
                versions.append(mv)
            except Exception:
                logger.warning("Skipping version directory with unexpected name: %s", vdir)
    return versions


def _next_local_version(model_name: str) -> int:
    base = _model_base_dir(model_name)
    if not base.exists():
        return 1
    existing = [int(p.name.lstrip("v")) for p in base.iterdir() if p.is_dir() and p.name.lstrip("v").isdigit()]
    return max(existing) + 1 if existing else 1


def register_local_model(
    source_model_path: Path | str,
    model_name: str,
    run_id: Optional[str] = None,
    metrics: Optional[Dict[str, float]] = None,
    notes: Optional[str] = None,
    copy: bool = True,
) -> Tuple[Path, ModelVersionMetadata]:
    """
    Register a local model artifact by copying it into the local registry.

    Args:
        source_model_path: path to model file (pickle/joblib) or directory (artifact dir)
        model_name: logical name for the model
        run_id: optional MLflow run id or external id
        metrics: optional dict of metrics to store in metadata
        notes: optional notes string
        copy: if True, copy source to registry; if False, attempt to move

    Returns:
        (version_dir_path, metadata)
    """
    src = Path(source_model_path)
    if not src.exists():
        raise FileNotFoundError(f"Source model path not found: {src}")

    version = _next_local_version(model_name)
    dest_dir = _version_dir(model_name, version)
    ensure_dir(dest_dir)

    # Decide dest file name. If source is file, store as model.pkl; if dir, copy whole dir
    if src.is_file():
        dest_model_file = dest_dir / "model.pkl"
        if copy:
            shutil.copy2(src, dest_model_file)
        else:
            shutil.move(src, dest_model_file)
    else:
        # copy entire directory
        dest_subdir = dest_dir / "artifact"
        if copy:
            shutil.copytree(src, dest_subdir)
        else:
            shutil.move(src, dest_subdir)
        dest_model_file = dest_subdir  # directory path

    metadata = ModelVersionMetadata(
        version=version,
        created_at=datetime.utcnow().isoformat() + "Z",
        source_path=str(src),
        run_id=run_id,
        metrics=metrics,
        notes=notes,
    )

    # Save metadata.json
    meta_path = dest_dir / "metadata.json"
    save_json(asdict(metadata), meta_path)
    logger.info("Registered local model %s v%d at %s", model_name, version, dest_dir)
    return dest_dir, metadata


def get_latest_local_model_path(model_name: str) -> Optional[Path]:
    """
    Return Path to latest model artifact file or directory for a given model name.
    """
    versions = list_local_model_versions(model_name)
    if not versions:
        return None
    latest = versions[-1].version
    vdir = _version_dir(model_name, latest)
    # model file could be model.pkl or artifact directory
    model_file = vdir / "model.pkl"
    if model_file.exists():
        return model_file
    artifact_dir = vdir / "artifact"
    if artifact_dir.exists():
        return artifact_dir
    return None


def load_local_model(model_name: str, version: Optional[int] = None) -> Any:
    """
    Load a local model by name and optional version.

    If version is None, loads the latest available version.

    Returns:
        The deserialized model object (via joblib.load) or raises FileNotFoundError.
    """
    if version is None:
        versions = list_local_model_versions(model_name)
        if not versions:
            raise FileNotFoundError(f"No local versions found for model '{model_name}'")
        version = versions[-1].version

    vdir = _version_dir(model_name, version)
    if not vdir.exists():
        raise FileNotFoundError(f"Version directory not found: {vdir}")

    model_file = vdir / "model.pkl"
    if model_file.exists():
        try:
            model = joblib.load(model_file)
            logger.info("Loaded local model %s v%d from %s", model_name, version, model_file)
            return model
        except Exception as exc:
            logger.exception("Failed to load local model file %s: %s", model_file, exc)
            raise

    # If it's an artifact directory, return path (caller handles)
    artifact_dir = vdir / "artifact"
    if artifact_dir.exists():
        logger.info("Loaded local model artifact directory for %s v%d: %s", model_name, version, artifact_dir)
        return artifact_dir

    raise FileNotFoundError(f"No model file found for {model_name} v{version} in {vdir}")


# -------------------------
# MLflow registry helpers (best-effort)
# -------------------------


def register_model_with_mlflow(artifact_uri: str, registered_model_name: str) -> Optional[str]:
    """
    Register an MLflow model from an artifact URI (e.g. run artifact path)
    into the MLflow Model Registry.

    NOTE: This will only work if MLflow is available and the tracking server
    supports the Model Registry (e.g., Databricks or a proper MLflow server).

    Args:
        artifact_uri: e.g. "runs:/<run_id>/model" or a direct artifact URI.
        registered_model_name: desired name in MLflow Model Registry.

    Returns:
        The created model version number as a string, or None on failure.
    """
    if not MLflow_AVAILABLE:
        logger.warning("MLflow not available; cannot register model with MLflow.")
        return None

    try:
        result = mlflow.register_model(artifact_uri, registered_model_name)
        version = result.version
        logger.info("Registered model with MLflow: %s (version=%s)", registered_model_name, version)
        return str(version)
    except MlflowException as exc:
        logger.exception("MLflow register_model failed: %s", exc)
        return None
    except Exception as exc:
        logger.exception("Unexpected error while registering model with MLflow: %s", exc)
        return None


def promote_mlflow_model_version(registered_model_name: str, version: str, stage: str = "Staging") -> bool:
    """
    Promote an MLflow registered model version to a stage (Production/Staging).

    Returns True if successful, False otherwise.
    """
    if not MLflow_AVAILABLE:
        logger.warning("MLflow not available; cannot promote model version.")
        return False

    try:
        client = mlflow.client.MlflowClient() if hasattr(mlflow, "client") else mlflow.tracking.MlflowClient()
        client.transition_model_version_stage(
            name=registered_model_name,
            version=version,
            stage=stage,
            archive_existing_versions=False,
        )
        logger.info("Promoted MLflow model %s version %s to stage %s", registered_model_name, version, stage)
        return True
    except Exception as exc:
        logger.exception("Failed to promote MLflow model version: %s", exc)
        return False


def get_mlflow_model_versions(registered_model_name: str) -> Optional[List[Dict[str, Any]]]:
    """
    Return a list of versions for a registered MLflow model (or None if unavailable).
    """
    if not MLflow_AVAILABLE:
        return None

    try:
        client = mlflow.client.MlflowClient() if hasattr(mlflow, "client") else mlflow.tracking.MlflowClient()
        versions = client.get_latest_versions(name=registered_model_name)
        out = []
        for v in versions:
            out.append(
                {
                    "version": v.version,
                    "stage": v.current_stage,
                    "creation_timestamp": v.creation_timestamp,
                    "run_id": getattr(v, "run_id", None),
                    "source": getattr(v, "source", None),
                }
            )
        return out
    except Exception as exc:
        logger.exception("Failed to list MLflow model versions for %s: %s", registered_model_name, exc)
        return None


def load_model(name: str, preferred: str = "local") -> Any:
    """
    Load a model by name. `preferred` controls where to try first:
      - "local": try local registry first, then MLflow (if available)
      - "mlflow": try MLflow registry first, then local

    Returns:
        - deserialized model object (if local joblib) or mlflow.pyfunc model (if MLflow)
    Raises:
        FileNotFoundError if model not found in either place.
    """
    errors: List[str] = []

    if preferred == "mlflow" and MLflow_AVAILABLE:
        try:
            # try to load from MLflow model registry (latest production/staging)
            client = mlflow.client.MlflowClient() if hasattr(mlflow, "client") else mlflow.tracking.MlflowClient()
            # get latest versions and prefer production, then staging, then none
            versions = client.get_latest_versions(name)
            if versions:
                # try to pick Production -> Staging -> any
                prod = next((v for v in versions if v.current_stage == "Production"), None)
                stag = next((v for v in versions if v.current_stage == "Staging"), None)
                chosen = prod or stag or versions[0]
                model_uri = chosen.source
                # mlflow.pyfunc.load_model can load local artifact or registry URI
                mod = mlflow.pyfunc.load_model(model_uri)
                logger.info("Loaded model %s from MLflow (version=%s, stage=%s)", name, chosen.version, chosen.current_stage)
                return mod
        except Exception as exc:
            errors.append(f"mlflow load failed: {exc}")

    # Try local
    try:
        return load_local_model(name)
    except Exception as exc:
        errors.append(f"local load failed: {exc}")

    # If prefer local then mlflow
    if preferred == "local" and MLflow_AVAILABLE:
        try:
            # Attempt MLflow as fallback
            client = mlflow.client.MlflowClient() if hasattr(mlflow, "client") else mlflow.tracking.MlflowClient()
            versions = client.get_latest_versions(name)
            if versions:
                chosen = versions[0]
                mod = mlflow.pyfunc.load_model(chosen.source)
                logger.info("Loaded model %s from MLflow (version=%s, stage=%s)", name, chosen.version, chosen.current_stage)
                return mod
        except Exception as exc:
            errors.append(f"mlflow fallback load failed: {exc}")

    raise FileNotFoundError(f"Could not load model '{name}'. Errors: {'; '.join(errors)}")


# -------------------------
# Convenience small CLI-style helpers
# -------------------------


def print_local_registry() -> None:
    """Pretty print local registry contents to logger."""
    names = list_local_models()
    if not names:
        logger.info("No local models registered under %s", settings.artifacts.models_dir)
        return
    for name in names:
        logger.info("Model: %s", name)
        versions = list_local_model_versions(name)
        for v in versions:
            logger.info("  v%d - created_at=%s run_id=%s metrics=%s", v.version, v.created_at, v.run_id, v.metrics)


# If run as a script, print registry summary
if __name__ == "__main__":
    logger.info("Local model registry root: %s", settings.artifacts.models_dir)
    print_local_registry()
