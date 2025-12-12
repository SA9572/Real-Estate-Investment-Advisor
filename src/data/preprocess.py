"""
Data preprocessing utilities for the Real Estate Investment Advisor project.

Responsibilities:
    - Load RAW housing data
    - Remove duplicates
    - Fix obvious data type issues (numeric-like strings -> numbers)
    - Handle missing values (numeric -> median, categorical -> mode)
    - Save a clean, analysis-ready dataset to:
        data/processed/housing_processed.csv

This module is the production counterpart to the
01_data_preprocessing_eda.ipynb notebook.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Safe imports for project-local utilities
# -----------------------------------------------------------------------------
try:
    from src.config import settings
    from src.utils.logger import get_logger
    from src.utils.io_utils import save_dataframe
    from src.data.load_data import load_raw_data
except ModuleNotFoundError:
    # Allow running directly: python src/data/preprocess.py
    import sys

    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]  # .../real_estate_investment_advisor
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.config import settings  # type: ignore
    from src.utils.logger import get_logger  # type: ignore
    from src.utils.io_utils import save_dataframe  # type: ignore
    from src.data.load_data import load_raw_data  # type: ignore


logger = get_logger(__name__)


# -----------------------------------------------------------------------------
# Core preprocessing functions
# -----------------------------------------------------------------------------

def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop fully duplicated rows from the DataFrame.

    Returns a new DataFrame without duplicates.
    """
    before = len(df)
    df_clean = df.drop_duplicates().reset_index(drop=True)
    after = len(df_clean)

    logger.info(f"Removed {before - after} duplicate rows (before={before}, after={after}).")
    return df_clean


def fix_numeric_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attempt to convert object columns that look numeric into actual numeric columns.

    Strategy:
        - For each object column:
            - Strip spaces, remove commas
            - Try pd.to_numeric(errors='coerce')
            - If >70% of non-null values convert to numeric => keep as numeric,
              otherwise revert to original.

    Returns a new DataFrame with updated dtypes where applicable.
    """
    df_fixed = df.copy()
    obj_cols = df_fixed.select_dtypes(include=["object"]).columns.tolist()

    if not obj_cols:
        logger.info("No object columns to attempt numeric conversion on.")
        return df_fixed

    logger.info(f"Attempting numeric conversion for {len(obj_cols)} object columns.")

    for col in obj_cols:
        original = df_fixed[col]

        # Prepare candidate conversion
        try:
            cleaned = (
                original.astype(str)
                .str.replace(",", "", regex=False)
                .str.strip()
                .replace({"": np.nan})
            )
            converted = pd.to_numeric(cleaned, errors="coerce")

            non_null_ratio = converted.notna().mean()

            # If most values are numeric-like, keep conversion
            if non_null_ratio >= 0.7:
                df_fixed[col] = converted
                logger.info(
                    f"Converted column '{col}' to numeric (non-null ratio after conversion = {non_null_ratio:.2f})."
                )
        except Exception as exc:
            logger.warning(f"Failed numeric conversion attempt for column '{col}': {exc}")

    return df_fixed


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values:

        - Numeric columns -> median
        - Categorical columns -> mode

    Returns a DataFrame with imputed values.
    """
    df_imputed = df.copy()

    numeric_cols = df_imputed.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df_imputed.select_dtypes(include=["object", "category"]).columns.tolist()

    logger.info(
        f"Imputing missing values for {len(numeric_cols)} numeric and "
        f"{len(categorical_cols)} categorical columns."
    )

    # Numeric: median
    for col in numeric_cols:
        if df_imputed[col].isna().any():
            median_val = df_imputed[col].median()
            df_imputed[col].fillna(median_val, inplace=True)
            logger.debug(f"Filled NaNs in numeric column '{col}' with median={median_val:.3f}")

    # Categorical: mode
    for col in categorical_cols:
        if df_imputed[col].isna().any():
            mode_series = df_imputed[col].mode()
            if not mode_series.empty:
                mode_val = mode_series.iloc[0]
                df_imputed[col].fillna(mode_val, inplace=True)
                logger.debug(f"Filled NaNs in categorical column '{col}' with mode='{mode_val}'")

    total_missing_after = df_imputed.isna().sum().sum()
    if total_missing_after == 0:
        logger.info("All missing values have been imputed.")
    else:
        logger.warning(f"{total_missing_after} missing values remain after imputation.")

    return df_imputed


def summarize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a summary DataFrame of missing value counts and percentages.

    Returns:
        DataFrame with columns: ['column', 'missing_count', 'missing_percent'].
    """
    missing_counts = df.isna().sum()
    missing_percent = (missing_counts / len(df)) * 100

    summary = (
        pd.DataFrame(
            {
                "column": missing_counts.index,
                "missing_count": missing_counts.values,
                "missing_percent": missing_percent.values,
            }
        )
        .sort_values("missing_percent", ascending=False)
        .reset_index(drop=True)
    )

    return summary


def preprocess_raw_dataframe(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply full preprocessing to a raw DataFrame:

        1. Drop duplicates
        2. Fix numeric dtypes where possible
        3. Summarize missing values BEFORE imputation
        4. Impute missing values (numeric -> median, categorical -> mode)

    Args:
        df_raw: Raw DataFrame loaded from the housing CSV.

    Returns:
        A tuple of:
            (df_processed, missing_summary_before_imputation)
    """
    logger.info("Starting raw DataFrame preprocessing pipeline.")
    logger.info(f"Initial shape: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns.")

    # Step 1: Remove duplicates
    df = drop_duplicates(df_raw)

    # Step 2: Fix numeric-looking object columns
    df = fix_numeric_types(df)

    # Step 3: Summarize missing values before imputation
    missing_summary = summarize_missing_values(df)
    missing_any = missing_summary[missing_summary["missing_count"] > 0]

    if not missing_any.empty:
        logger.info("Missing values BEFORE imputation:")
        for _, row in missing_any.iterrows():
            logger.info(
                f"  - {row['column']}: {int(row['missing_count'])} "
                f"({row['missing_percent']:.2f}%)"
            )
    else:
        logger.info("No missing values found BEFORE imputation.")

    # Step 4: Impute missing values
    df_processed = impute_missing_values(df)

    logger.info(
        f"Finished preprocessing. Final shape: {df_processed.shape[0]} rows, "
        f"{df_processed.shape[1]} columns."
    )
    return df_processed, missing_summary


# -----------------------------------------------------------------------------
# Orchestration function
# -----------------------------------------------------------------------------

def run_preprocessing(save: bool = True) -> pd.DataFrame:
    """
    Run the full preprocessing pipeline:

        - Load raw data from settings.data.raw_file
        - Apply preprocessing transforms
        - Optionally save to settings.data.processed_file

    Args:
        save: If True, saves the processed dataset as CSV.

    Returns:
        The processed DataFrame.
    """
    # Load raw dataset
    logger.info("Running full preprocessing pipeline on RAW dataset.")
    df_raw = load_raw_data()

    # Run pipeline
    df_processed, missing_summary = preprocess_raw_dataframe(df_raw)

    # Optionally save results
    if save:
        output_path = settings.data.processed_file
        save_dataframe(df_processed, output_path, index=False)
        logger.info(f"Processed dataset saved to: {output_path}")

        # Optionally also save missing summary report
        summary_path = settings.artifacts.reports_dir / "missing_values_summary.csv"
        save_dataframe(missing_summary, summary_path, index=False)
        logger.info(f"Missing values summary saved to: {summary_path}")

    return df_processed


# -----------------------------------------------------------------------------
# Self-test when run directly
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("Starting preprocess.py self-test...")

    try:
        df_processed = run_preprocessing(save=True)
        logger.info("Preprocessing self-test completed successfully.")
        logger.info(f"Processed dataset shape: {df_processed.shape}")
    except Exception as exc:
        logger.exception(f"Preprocessing self-test failed: {exc}")
