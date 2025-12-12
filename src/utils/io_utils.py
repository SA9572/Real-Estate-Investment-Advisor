"""
I/O utilities for the Real Estate Investment Advisor project.

Provides convenient, logged helpers for:
- Saving and loading pickle (joblib) artifacts
- Saving and loading JSON files
- Saving and loading CSV (pandas DataFrame)
- Ensuring directories exist

Usage:
    from src.utils.io_utils import (
        ensure_dir,
        save_pickle, load_pickle,
        save_json, load_json,
        save_dataframe, load_dataframe,
    )
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Mapping, Union

import joblib
import pandas as pd

# -----------------------------------------------------------------------------
# Safe import of logger (and indirectly config) even when run as a script
# -----------------------------------------------------------------------------
try:
    from src.utils.logger import get_logger
    from src.config import settings
except ModuleNotFoundError:
    import sys

    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]  # .../real_estate_investment_advisor
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.utils.logger import get_logger  # type: ignore
    from src.config import settings          # type: ignore


logger = get_logger(__name__)

PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: PathLike) -> Path:
    """
    Ensure that the directory for the given path exists.

    If `path` is a file path, its parent directory will be created.
    If `path` is a directory path, the directory itself will be created.

    Returns:
        The Path object corresponding to the directory that now exists.
    """
    p = Path(path)
    # If it has a suffix, treat it as a file and create parent dir.
    dir_path = p.parent if p.suffix else p
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


# ---------------------------------------------------------------------------
# Pickle / joblib helpers
# ---------------------------------------------------------------------------

def save_pickle(obj: Any, path: PathLike) -> Path:
    """
    Save a Python object to disk using joblib (recommended for models / large objects).

    Args:
        obj: The Python object to persist.
        path: File path where the object should be saved.

    Returns:
        The Path to the saved file.
    """
    file_path = Path(path)
    ensure_dir(file_path)

    try:
        joblib.dump(obj, file_path)
        logger.info(f"Saved pickle object to: {file_path}")
    except Exception as exc:
        logger.exception(f"Failed to save pickle object to: {file_path}. Error: {exc}")
        raise

    return file_path


def load_pickle(path: PathLike) -> Any:
    """
    Load a Python object from a pickle/joblib file.

    Args:
        path: File path to load the object from.

    Returns:
        The loaded Python object.
    """
    file_path = Path(path)

    if not file_path.exists():
        msg = f"Pickle file not found: {file_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    try:
        obj = joblib.load(file_path)
        logger.info(f"Loaded pickle object from: {file_path}")
        return obj
    except Exception as exc:
        logger.exception(f"Failed to load pickle object from: {file_path}. Error: {exc}")
        raise


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def save_json(data: Mapping[str, Any], path: PathLike, indent: int = 2) -> Path:
    """
    Save a mapping (dict-like) object to a JSON file.

    Args:
        data: The dict or mapping to save.
        path: File path for the JSON file.
        indent: Indentation level for pretty-printing JSON.

    Returns:
        The Path to the saved JSON file.
    """
    file_path = Path(path)
    ensure_dir(file_path)

    try:
        with file_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=indent, ensure_ascii=False)
        logger.info(f"Saved JSON to: {file_path}")
    except Exception as exc:
        logger.exception(f"Failed to save JSON to: {file_path}. Error: {exc}")
        raise

    return file_path


def load_json(path: PathLike) -> Mapping[str, Any]:
    """
    Load a JSON file into a Python dict.

    Args:
        path: File path to the JSON file.

    Returns:
        A dict representing the JSON content.
    """
    file_path = Path(path)

    if not file_path.exists():
        msg = f"JSON file not found: {file_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    try:
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info(f"Loaded JSON from: {file_path}")
        return data
    except Exception as exc:
        logger.exception(f"Failed to load JSON from: {file_path}. Error: {exc}")
        raise


# ---------------------------------------------------------------------------
# CSV / DataFrame helpers
# ---------------------------------------------------------------------------

def save_dataframe(
    df: pd.DataFrame,
    path: PathLike,
    index: bool = False,
    **to_csv_kwargs: Any,
) -> Path:
    """
    Save a pandas DataFrame to a CSV file.

    Args:
        df: The DataFrame to save.
        path: File path where the CSV should be written.
        index: Whether to write row indices.
        **to_csv_kwargs: Additional keyword arguments passed to DataFrame.to_csv.

    Returns:
        The Path to the saved CSV file.
    """
    file_path = Path(path)
    ensure_dir(file_path)

    try:
        df.to_csv(file_path, index=index, **to_csv_kwargs)
        logger.info(
            f"Saved DataFrame to CSV: {file_path} "
            f"(rows={len(df)}, cols={df.shape[1]})"
        )
    except Exception as exc:
        logger.exception(f"Failed to save DataFrame to CSV: {file_path}. Error: {exc}")
        raise

    return file_path


def load_dataframe(
    path: PathLike,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """
    Load a CSV file into a pandas DataFrame.

    Args:
        path: File path to the CSV file.
        **read_csv_kwargs: Additional keyword arguments passed to pandas.read_csv.

    Returns:
        A pandas DataFrame.
    """
    file_path = Path(path)

    if not file_path.exists():
        msg = f"CSV file not found: {file_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    try:
        df = pd.read_csv(file_path, **read_csv_kwargs)
        logger.info(
            f"Loaded DataFrame from CSV: {file_path} "
            f"(rows={len(df)}, cols={df.shape[1]})"
        )
        return df
    except Exception as exc:
        logger.exception(f"Failed to load DataFrame from CSV: {file_path}. Error: {exc}")
        raise


# ---------------------------------------------------------------------------
# Optional: pickle via standard library (for small objects / metadata)
# ---------------------------------------------------------------------------

def save_pickle_std(obj: Any, path: PathLike) -> Path:
    """
    Save a Python object using the standard library pickle.

    Generally, `save_pickle` (joblib) is preferred for large objects, but this
    is available for small metadata objects if desired.
    """
    file_path = Path(path)
    ensure_dir(file_path)

    try:
        with file_path.open("wb") as f:
            pickle.dump(obj, f)
        logger.info(f"Saved (std) pickle object to: {file_path}")
    except Exception as exc:
        logger.exception(
            f"Failed to save (std) pickle object to: {file_path}. Error: {exc}"
        )
        raise

    return file_path


def load_pickle_std(path: PathLike) -> Any:
    """
    Load a Python object from a pickle file using the standard library.

    Args:
        path: File path to the pickle file.

    Returns:
        The loaded Python object.
    """
    file_path = Path(path)

    if not file_path.exists():
        msg = f"(std) Pickle file not found: {file_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    try:
        with file_path.open("rb") as f:
            obj = pickle.load(f)
        logger.info(f"Loaded (std) pickle object from: {file_path}")
        return obj
    except Exception as exc:
        logger.exception(
            f"Failed to load (std) pickle object from: {file_path}. Error: {exc}"
        )
        raise


# ---------------------------------------------------------------------------
# Self-test when run as a script
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("Running io_utils self-test...")

    tmp_dir = settings.artifacts.base_dir / "io_utils_test"
    ensure_dir(tmp_dir)

    # Test JSON
    test_json_path = tmp_dir / "test.json"
    save_json({"hello": "world", "value": 123}, test_json_path)
    _json_loaded = load_json(test_json_path)

    # Test pickle
    test_pickle_path = tmp_dir / "test.pkl"
    save_pickle({"a": 1, "b": [1, 2, 3]}, test_pickle_path)
    _pickle_loaded = load_pickle(test_pickle_path)

    # Test DataFrame
    test_df_path = tmp_dir / "test.csv"
    df_test = pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]})
    save_dataframe(df_test, test_df_path)
    _df_loaded = load_dataframe(test_df_path)

    logger.info("io_utils self-test completed successfully.")
