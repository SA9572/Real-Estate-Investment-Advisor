"""
Data splitting utilities for the Real Estate Investment Advisor project.

Responsibilities:
    - Load the processed dataset with engineered features & targets
    - Split into train and test sets
    - Optionally stratify on the classification label (Good_Investment)
    - Save the splits into data/interim/

This module is meant to be used after:
    - src.data.preprocess (clean base data)
    - feature & target engineering (notebook or production modules)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

# -----------------------------------------------------------------------------
# Safe imports for project-local utilities
# -----------------------------------------------------------------------------
try:
    from src.config import settings
    from src.utils.logger import get_logger
    from src.utils.io_utils import save_dataframe
    from src.data.load_data import load_processed_with_targets
except ModuleNotFoundError:
    # Allow running directly: python -m src.data.split_data
    import sys

    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]  # .../real_estate_investment_advisor
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.config import settings  # type: ignore
    from src.utils.logger import get_logger  # type: ignore
    from src.utils.io_utils import save_dataframe  # type: ignore
    from src.data.load_data import load_processed_with_targets  # type: ignore


logger = get_logger(__name__)


def split_dataframe(
    df: pd.DataFrame,
    stratify_col: Optional[str] = "Good_Investment",
    test_size: Optional[float] = None,
    random_state: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a DataFrame into train and test sets.

    Args:
        df: Full DataFrame containing features + targets.
        stratify_col: Column name to use for stratification (typically the
                      classification target "Good_Investment"). If None or
                      column not found, no stratification is used.
        test_size: Proportion of test set. If None, uses settings.training.test_size.
        random_state: Random seed. If None, uses settings.training.random_state.

    Returns:
        (train_df, test_df)
    """
    if test_size is None:
        test_size = settings.training.test_size
    if random_state is None:
        random_state = settings.training.random_state

    logger.info(
        f"Splitting DataFrame into train/test with test_size={test_size}, "
        f"random_state={random_state}, stratify_col={stratify_col!r}"
    )

    stratify_values = None
    if stratify_col is not None and stratify_col in df.columns:
        stratify_values = df[stratify_col]
        logger.info(f"Using column '{stratify_col}' for stratified split.")
    else:
        if stratify_col is not None:
            logger.warning(
                f"Requested stratify_col '{stratify_col}' not found in DataFrame. "
                "Proceeding without stratification."
            )

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_values,
    )

    logger.info(
        f"Split completed. Train shape={train_df.shape}, Test shape={test_df.shape}"
    )
    return train_df, test_df


def run_split_and_save(
    stratify_col: Optional[str] = "Good_Investment",
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Orchestrate loading the processed-with-targets dataset, splitting it,
    and optionally saving the result into `data/interim/`.

    Args:
        stratify_col: Column name for stratification (default: "Good_Investment").
        save: If True, saves train/test CSVs to data/interim/.

    Returns:
        (train_df, test_df)
    """
    logger.info("Starting data split pipeline using processed-with-targets dataset.")

    # Load dataset that already has engineered features & targets
    df_full = load_processed_with_targets()
    logger.info(f"Loaded processed-with-targets dataset: shape={df_full.shape}")

    # Perform split
    train_df, test_df = split_dataframe(
        df_full,
        stratify_col=stratify_col,
        test_size=settings.training.test_size,
        random_state=settings.training.random_state,
    )

    if save:
        interim_dir = settings.data.interim_dir
        train_path = interim_dir / "train.csv"
        test_path = interim_dir / "test.csv"

        save_dataframe(train_df, train_path, index=False)
        save_dataframe(test_df, test_path, index=False)

        logger.info(f"Train set saved to: {train_path}")
        logger.info(f"Test set saved to: {test_path}")

    return train_df, test_df


# -----------------------------------------------------------------------------
# Self-test when run directly
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("Running split_data self-test...")

    try:
        train_df, test_df = run_split_and_save(
            stratify_col="Good_Investment",
            save=True,
        )
        logger.info(
            f"Data split self-test completed. "
            f"Train shape={train_df.shape}, Test shape={test_df.shape}"
        )
    except Exception as exc:
        logger.exception(f"Data split self-test failed: {exc}")
