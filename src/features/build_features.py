"""
Feature engineering utilities for the Real Estate Investment Advisor project.

This module transforms a cleaned housing dataset into a richer
feature space for modeling.

Engineered features include:
    - Price_per_SqFt    : price per square foot
    - Amenity_Count     : count of amenities listed
    - Infra_Score       : proxy for local infrastructure (schools + hospitals)
    - Age_of_Property   : current year - year built (if not already available)

This is the production counterpart to part of the
02_feature_engineering_and_modeling.ipynb notebook.

Typical flow:
    - Input:  data/processed/housing_processed.csv
    - Output: DataFrame with extra feature columns (returned to caller)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Safe imports for project-local utilities
# -----------------------------------------------------------------------------
try:
    from src.config import settings
    from src.utils.logger import get_logger
    from src.data.load_data import load_processed_data
except ModuleNotFoundError:
    # Allow running directly: python -m src.features.build_features
    import sys

    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]  # .../real_estate_investment_advisor
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.config import settings  # type: ignore
    from src.utils.logger import get_logger  # type: ignore
    from src.data.load_data import load_processed_data  # type: ignore


logger = get_logger(__name__)


# -----------------------------------------------------------------------------
# Individual feature engineering helpers
# -----------------------------------------------------------------------------

def add_price_per_sqft(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add 'Price_per_SqFt' to the DataFrame if possible.

    Uses:
        - Price_in_Lakhs or Price (in whatever unit you use)
        - Size_in_SqFt / Area_in_SqFt / Carpet_Area

    Rules:
        - If 'Price_per_SqFt' already exists, it is left unchanged.
        - Avoid division by zero by replacing 0 size with NaN.
    """
    df_fe = df.copy()

    if "Price_per_SqFt" in df_fe.columns:
        logger.info("'Price_per_SqFt' already exists. Skipping creation.")
        return df_fe

    price_col: Optional[str] = None
    size_col: Optional[str] = None

    # Identify price column
    for candidate in ["Price_in_Lakhs", "Price"]:
        if candidate in df_fe.columns:
            price_col = candidate
            break

    # Identify size/area column
    for candidate in ["Size_in_SqFt", "Area_in_SqFt", "Carpet_Area"]:
        if candidate in df_fe.columns:
            size_col = candidate
            break

    if not price_col or not size_col:
        logger.warning(
            "Could not create 'Price_per_SqFt' (price_col=%r, size_col=%r).",
            price_col,
            size_col,
        )
        return df_fe

    logger.info(
        "Creating 'Price_per_SqFt' using price_col=%r and size_col=%r.",
        price_col,
        size_col,
    )

    size_nonzero = df_fe[size_col].replace(0, np.nan)
    # If price_in_lakhs is in lakhs, convert to absolute if you wish:
    # here we simply keep unit-consistent (per lakh per sqft or per currency unit)
    df_fe["Price_per_SqFt"] = df_fe[price_col] / size_nonzero

    return df_fe


def add_amenity_count(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add 'Amenity_Count' based on comma-separated 'Amenities' column.

    If 'Amenities' is not present, this step is skipped.
    If 'Amenity_Count' already exists, it is left unchanged.
    """
    df_fe = df.copy()

    if "Amenity_Count" in df_fe.columns:
        logger.info("'Amenity_Count' already exists. Skipping creation.")
        return df_fe

    if "Amenities" not in df_fe.columns:
        logger.warning(
            "Column 'Amenities' not found. Skipping 'Amenity_Count' feature."
        )
        return df_fe

    logger.info("Creating 'Amenity_Count' from 'Amenities' column.")

    df_fe["Amenity_Count"] = (
        df_fe["Amenities"]
        .fillna("")
        .astype(str)
        .apply(
            lambda x: len(
                [a for a in x.split(",") if a.strip() != ""]
            )
        )
    )

    return df_fe


def add_infra_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add 'Infra_Score' as the average of Nearby_Schools and Nearby_Hospitals.

    If either column is missing, this step is skipped.
    If 'Infra_Score' already exists, it is left unchanged.
    """
    df_fe = df.copy()

    if "Infra_Score" in df_fe.columns:
        logger.info("'Infra_Score' already exists. Skipping creation.")
        return df_fe

    required_cols = {"Nearby_Schools", "Nearby_Hospitals"}
    if not required_cols.issubset(df_fe.columns):
        logger.warning(
            "Columns %r not fully present. Skipping 'Infra_Score' feature.",
            required_cols,
        )
        return df_fe

    logger.info("Creating 'Infra_Score' from 'Nearby_Schools' and 'Nearby_Hospitals'.")

    df_fe["Infra_Score"] = (df_fe["Nearby_Schools"] + df_fe["Nearby_Hospitals"]) / 2.0

    return df_fe


def add_age_of_property(df: pd.DataFrame, current_year: int = 2025) -> pd.DataFrame:
    """
    Add 'Age_of_Property' as (current_year - Year_Built) if not already present.

    If 'Year_Built' is missing and 'Age_of_Property' is also missing,
    this step is skipped.
    """
    df_fe = df.copy()

    if "Age_of_Property" in df_fe.columns:
        logger.info("'Age_of_Property' already exists. Skipping creation.")
        return df_fe

    if "Year_Built" not in df_fe.columns:
        logger.warning(
            "Column 'Year_Built' not found. Skipping 'Age_of_Property' feature."
        )
        return df_fe

    logger.info(
        "Creating 'Age_of_Property' from 'Year_Built' with current_year=%d.",
        current_year,
    )

    df_fe["Age_of_Property"] = current_year - df_fe["Year_Built"]

    return df_fe


# -----------------------------------------------------------------------------
# Composite feature engineering pipeline
# -----------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame, current_year: int = 2025) -> pd.DataFrame:
    """
    Apply all feature engineering steps to the given DataFrame.

    Steps:
        - add_price_per_sqft
        - add_amenity_count
        - add_infra_score
        - add_age_of_property

    The function is idempotent: running it multiple times will not
    duplicate or re-break existing engineered columns.

    Args:
        df: Input DataFrame (cleaned housing data).
        current_year: Reference year for computing Age_of_Property.

    Returns:
        New DataFrame with engineered feature columns added.
    """
    logger.info("Starting feature engineering pipeline on DataFrame.")
    logger.info(f"Initial shape: {df.shape[0]} rows, {df.shape[1]} columns.")

    df_fe = df.copy()

    df_fe = add_price_per_sqft(df_fe)
    df_fe = add_amenity_count(df_fe)
    df_fe = add_infra_score(df_fe)
    df_fe = add_age_of_property(df_fe, current_year=current_year)

    logger.info(
        "Feature engineering completed. Final shape: %d rows, %d columns.",
        df_fe.shape[0],
        df_fe.shape[1],
    )

    return df_fe


def run_feature_engineering(
    current_year: int = 2025,
) -> pd.DataFrame:
    """
    Orchestrate loading the processed dataset, applying feature engineering,
    and returning the enhanced DataFrame.

    NOTE:
        This function does NOT save the result by default. Saving
        (e.g., to housing_with_targets.csv) should be done by a higher-level
        pipeline that also performs target engineering.

    Args:
        current_year: Reference year for computing Age_of_Property.

    Returns:
        DataFrame with engineered features.
    """
    logger.info("Running feature engineering orchestration on processed dataset.")

    df_processed = load_processed_data()
    logger.info(
        "Loaded processed dataset for feature engineering: shape=%s",
        df_processed.shape,
    )

    df_fe = engineer_features(df_processed, current_year=current_year)
    return df_fe


# -----------------------------------------------------------------------------
# Self-test when run directly
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("Running build_features self-test...")

    try:
        df_features = run_feature_engineering(current_year=2025)
        logger.info(
            "Feature engineering self-test completed. "
            "Resulting shape: %s, columns: %s",
            df_features.shape,
            list(df_features.columns),
        )
    except Exception as exc:
        logger.exception(f"Feature engineering self-test failed: {exc}")
