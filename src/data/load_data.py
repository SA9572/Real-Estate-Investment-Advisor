"""
Data loading utilities for the Real Estate Investment Advisor project.

This module centralizes logic for reading:
    - Raw dataset          -> data/raw/india_housing_prices.csv
    - Processed dataset    -> data/processed/housing_processed.csv
    - Enhanced dataset     -> data/processed/housing_with_targets.csv

All public functions return pandas DataFrames and use project-wide
paths from `src.config.settings`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import pandas as pd

# -----------------------------------------------------------------------------
# Safe imports for project-local utilities
# -----------------------------------------------------------------------------
try:
    from src.config import settings
    from src.utils.logger import get_logger
except ModuleNotFoundError:
    # Make this file runnable directly: python -m src.data.load_data
    import sys

    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]  # .../real_estate_investment_advisor
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.config import settings  # type: ignore
    from src.utils.logger import get_logger  # type: ignore


logger = get_logger(__name__)

PathLike = Union[str, Path]


def _resolve_path(path: Optional[PathLike], default: Path) -> Path:
    """
    Internal helper to resolve a file path.

    If `path` is None, use the provided default.
    """
    return Path(path) if path is not None else default


def _load_csv(path: PathLike, **read_csv_kwargs) -> pd.DataFrame:
    """
    Internal helper to load a CSV file with logging.
    """
    file_path = Path(path)

    if not file_path.exists():
        msg = f"CSV file not found: {file_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    logger.info(f"Loading dataset from: {file_path}")
    df = pd.read_csv(file_path, **read_csv_kwargs)
    logger.info(f"Dataset loaded from {file_path}: shape={df.shape}")
    return df


def load_raw_data(path: Optional[PathLike] = None, **read_csv_kwargs) -> pd.DataFrame:
    """
    Load the raw housing dataset.

    Args:
        path: Optional path to the raw CSV file. If None, uses
              `settings.data.raw_file`.
        **read_csv_kwargs: Additional keyword arguments passed to pandas.read_csv.

    Returns:
        DataFrame containing the raw dataset.
    """
    file_path = _resolve_path(path, settings.data.raw_file)
    logger.info(f"Loading RAW dataset from: {file_path}")
    df = _load_csv(file_path, **read_csv_kwargs)
    logger.info(f"RAW dataset loaded: shape={df.shape}")
    return df


def load_processed_data(path: Optional[PathLike] = None, **read_csv_kwargs) -> pd.DataFrame:
    """
    Load the cleaned & preprocessed housing dataset.

    Args:
        path: Optional path to the processed CSV file. If None, uses
              `settings.data.processed_file`.
        **read_csv_kwargs: Additional keyword arguments passed to pandas.read_csv.

    Returns:
        DataFrame containing the processed dataset.
    """
    file_path = _resolve_path(path, settings.data.processed_file)
    logger.info(f"Loading PROCESSED dataset from: {file_path}")
    df = _load_csv(file_path, **read_csv_kwargs)
    logger.info(f"PROCESSED dataset loaded: shape={df.shape}")
    return df


def load_processed_with_targets(
    path: Optional[PathLike] = None, **read_csv_kwargs
) -> pd.DataFrame:
    """
    Load the processed dataset with engineered features & targets.

    Expected to contain:
        - Future_Price_5Y
        - Good_Investment
        - Any other engineered columns

    Args:
        path: Optional path to the enhanced processed CSV file. If None, uses
              `settings.data.processed_with_targets_file`.
        **read_csv_kwargs: Additional keyword arguments passed to pandas.read_csv.

    Returns:
        DataFrame containing the enhanced processed dataset.
    """
    file_path = _resolve_path(path, settings.data.processed_with_targets_file)
    logger.info(f"Loading PROCESSED+TARGETS dataset from: {file_path}")
    df = _load_csv(file_path, **read_csv_kwargs)
    logger.info(f"PROCESSED+TARGETS dataset loaded: shape={df.shape}")
    return df


def load_any(path: PathLike, **read_csv_kwargs) -> pd.DataFrame:
    """
    Generic helper to load any CSV file as a DataFrame with logging.

    Args:
        path: Path to the CSV file.
        **read_csv_kwargs: Additional keyword arguments passed to pandas.read_csv.

    Returns:
        DataFrame loaded from the given path.
    """
    return _load_csv(path, **read_csv_kwargs)


# -----------------------------------------------------------------------------
# Self-test when run directly
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    logger.info("Running load_data self-test...")

    try:
        if settings.data.raw_file.exists():
            df_raw = load_raw_data()
            logger.info(f"RAW head:\n{df_raw.head().to_string(index=False)}")
        else:
            logger.warning(f"Raw data file does not exist: {settings.data.raw_file}")
    except Exception as exc:
        logger.exception(f"Error while loading RAW dataset: {exc}")

    try:
        if settings.data.processed_file.exists():
            df_proc = load_processed_data()
            logger.info(f"PROCESSED head:\n{df_proc.head().to_string(index=False)}")
        else:
            logger.warning(f"Processed data file does not exist: {settings.data.processed_file}")
    except Exception as exc:
        logger.exception(f"Error while loading PROCESSED dataset: {exc}")

    try:
        if settings.data.processed_with_targets_file.exists():
            df_targets = load_processed_with_targets()
            logger.info(
                f"PROCESSED+TARGETS head:\n{df_targets.head().to_string(index=False)}"
            )
        else:
            logger.warning(
                f"Processed-with-targets data file does not exist: "
                f"{settings.data.processed_with_targets_file}"
            )
    except Exception as exc:
        logger.exception(f"Error while loading PROCESSED+TARGETS dataset: {exc}")

    logger.info("load_data self-test completed.")
