"""
Target engineering utilities for the Real Estate Investment Advisor project.

This module creates modeling targets and related helper fields:

    Regression target:
        - Future_Price_5Y

    Classification target:
        - Good_Investment

    Supporting fields:
        - Annual_Growth_Rate
        - Undervalued
        - Investment_Score

This is the production counterpart to the target logic
from 02_feature_engineering_and_modeling.ipynb.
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
    from src.utils.io_utils import save_dataframe
    from src.data.load_data import load_processed_data
    from src.features.build_features import engineer_features
except ModuleNotFoundError:
    # Allow running directly: python -m src.features.target_engineering
    import sys

    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]  # .../real_estate_investment_advisor
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.config import settings  # type: ignore
    from src.utils.logger import get_logger  # type: ignore
    from src.utils.io_utils import save_dataframe  # type: ignore
    from src.data.load_data import load_processed_data  # type: ignore
    from src.features.build_features import engineer_features  # type: ignore


logger = get_logger(__name__)


# -----------------------------------------------------------------------------
# Growth rate logic for Future_Price_5Y
# -----------------------------------------------------------------------------

def compute_growth_rate(row: pd.Series,
                        city_col: str = "City",
                        property_type_col: str = "Property_Type") -> float:
    """
    Determine annual growth rate based on city and/or property type.

    Basic rule-based logic:
        - Metro cities: higher base growth
        - Tier-2 cities: moderate base growth
        - Others: slightly lower base growth
        - Villas / bungalows slightly higher adjustment

    Returns:
        Annual growth rate as a float (e.g., 0.08 for 8%).
    """
    metro_cities = {
        "Mumbai", "Delhi", "New Delhi", "Bengaluru", "Bangalore",
        "Chennai", "Hyderabad", "Pune", "Kolkata"
    }
    tier2_cities = {
        "Jaipur", "Lucknow", "Surat", "Ahmedabad", "Chandigarh",
        "Indore", "Nagpur"
    }

    city = str(row.get(city_col, "")).strip()
    prop_type = str(row.get(property_type_col, "")).strip().lower()

    # Base rate by city type
    if city in metro_cities:
        base_rate = 0.09
    elif city in tier2_cities:
        base_rate = 0.075
    else:
        base_rate = 0.06

    # Adjust by property type
    if "villa" in prop_type or "bungalow" in prop_type:
        adj = 0.005
    else:
        adj = 0.0

    return base_rate + adj


def add_regression_target_future_price(df: pd.DataFrame,
                                       years: int = 5) -> pd.DataFrame:
    """
    Add regression target 'Future_Price_5Y' and 'Annual_Growth_Rate'.

    Uses:
        - Price_in_Lakhs or Price
        - City (or similar) and Property_Type for growth rate rules.

    Args:
        df: DataFrame with at least a price column.
        years: Number of years into the future for price projection.

    Returns:
        DataFrame with 'Annual_Growth_Rate' and 'Future_Price_5Y' added.
    """
    df_t = df.copy()

    # Identify price column
    price_col: Optional[str] = None
    for candidate in ["Price_in_Lakhs", "Price"]:
        if candidate in df_t.columns:
            price_col = candidate
            break

    if price_col is None:
        raise ValueError("No price column found to compute Future_Price_5Y target.")

    # Determine columns for city property type if present
    city_col = "City" if "City" in df_t.columns else None
    if city_col is None:
        # Fallbacks if city is named differently
        for candidate in ["city", "Location", "location"]:
            if candidate in df_t.columns:
                city_col = candidate
                break
    if city_col is None:
        city_col = "City"  # will just be empty string in compute_growth_rate

    prop_type_col = "Property_Type" if "Property_Type" in df_t.columns else None
    if prop_type_col is None:
        for candidate in ["PropertyType", "property_type", "Type"]:
            if candidate in df_t.columns:
                prop_type_col = candidate
                break
    if prop_type_col is None:
        prop_type_col = "Property_Type"

    logger.info(
        "Creating regression target 'Future_Price_5Y' using price_col=%r, "
        "city_col=%r, property_type_col=%r.",
        price_col,
        city_col,
        prop_type_col,
    )

    # Compute annual growth rates per row
    df_t["Annual_Growth_Rate"] = df_t.apply(
        compute_growth_rate,
        axis=1,
        city_col=city_col,
        property_type_col=prop_type_col,
    )

    df_t["Future_Price_5Y"] = df_t[price_col] * (1 + df_t["Annual_Growth_Rate"]) ** years

    return df_t


# -----------------------------------------------------------------------------
# Classification target: Good_Investment
# -----------------------------------------------------------------------------

def add_classification_target_good_investment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the classification target 'Good_Investment' along with:
        - Undervalued (boolean)
        - Investment_Score (integer)

    Logic (high-level):
        1. Undervalued if Price_per_SqFt <= 0.9 * city median (or global median
           if city info not available).
        2. Investment_Score increments for:
            - BHK >= 3
            - Ready to move status
            - Parking available
            - Security available
            - Infra_Score >= median
        3. Good_Investment = 1 if Undervalued AND Investment_Score >= 2
    """
    df_t = df.copy()

    if "Price_per_SqFt" not in df_t.columns:
        raise ValueError(
            "Price_per_SqFt is required for Good_Investment but was not found. "
            "Make sure feature engineering has been run first."
        )

    # --- Step 1: Undervalued flag ---
    city_col = None
    for candidate in ["City", "city", "Location", "location"]:
        if candidate in df_t.columns:
            city_col = candidate
            break

    logger.info("Creating 'Undervalued' flag for Good_Investment target.")

    if city_col:
        city_median = df_t.groupby(city_col)["Price_per_SqFt"].transform("median")
        df_t["Undervalued"] = df_t["Price_per_SqFt"] <= 0.9 * city_median
    else:
        global_median = df_t["Price_per_SqFt"].median()
        logger.warning(
            "City/Location column not found. Using global median for undervaluation."
        )
        df_t["Undervalued"] = df_t["Price_per_SqFt"] <= 0.9 * global_median

    # --- Step 2: Investment_Score ---
    score = np.zeros(len(df_t), dtype=int)

    # BHK >= 3
    for bhk_col in ["BHK", "Bedrooms", "bedrooms"]:
        if bhk_col in df_t.columns:
            score += (df_t[bhk_col] >= 3).astype(int)
            break

    # Ready to move
    for avail_col in ["Availability_Status", "Status"]:
        if avail_col in df_t.columns:
            score += df_t[avail_col].astype(str).str.lower().str.contains("ready").astype(int)
            break

    # Parking available
    for park_col in ["Parking_Space", "Parking"]:
        if park_col in df_t.columns:
            score += df_t[park_col].astype(str).str.lower().isin(
                ["yes", "available", "covered"]
            ).astype(int)
            break

    # Security available
    if "Security" in df_t.columns:
        score += df_t["Security"].astype(str).str.lower().isin(
            ["yes", "gated", "guarded"]
        ).astype(int)

    # Infra_Score good
    if "Infra_Score" in df_t.columns:
        median_infra = df_t["Infra_Score"].median()
        score += (df_t["Infra_Score"] >= median_infra).astype(int)

    df_t["Investment_Score"] = score

    # --- Step 3: Good_Investment label ---
    logger.info("Creating 'Good_Investment' label based on undervaluation and score.")
    df_t["Good_Investment"] = (
        df_t["Undervalued"] & (df_t["Investment_Score"] >= 2)
    ).astype(int)

    return df_t


# -----------------------------------------------------------------------------
# Composite target engineering pipeline
# -----------------------------------------------------------------------------

def engineer_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all target engineering steps to the given DataFrame.

    Steps:
        - add_regression_target_future_price
        - add_classification_target_good_investment

    The function is idempotent: if target columns already exist,
    they will be overwritten with current logic.

    Args:
        df: Input DataFrame with engineered features.

    Returns:
        New DataFrame with target columns added.
    """
    logger.info("Starting target engineering pipeline on DataFrame.")
    logger.info(f"Initial shape: {df.shape[0]} rows, {df.shape[1]} columns.")

    df_t = df.copy()

    # Regression target
    df_t = add_regression_target_future_price(df_t, years=5)

    # Classification target
    df_t = add_classification_target_good_investment(df_t)

    logger.info(
        "Target engineering completed. Final shape: %d rows, %d columns.",
        df_t.shape[0],
        df_t.shape[1],
    )

    return df_t


def run_target_engineering(save: bool = True) -> pd.DataFrame:
    """
    Orchestrate:
        - Load processed (clean) dataset.
        - Apply feature engineering.
        - Apply target engineering.
        - Optionally save to processed_with_targets_file.

    Input:
        data/processed/housing_processed.csv

    Output (if save=True):
        data/processed/housing_with_targets.csv

    Returns:
        DataFrame with features + targets.
    """
    logger.info("Running full feature + target engineering pipeline.")

    # 1. Load cleaned processed data
    df_processed = load_processed_data()
    logger.info(
        "Loaded processed dataset for target engineering: shape=%s",
        df_processed.shape,
    )

    # 2. Feature engineering
    df_features = engineer_features(df_processed)
    logger.info(
        "Feature engineering completed for target pipeline: shape=%s",
        df_features.shape,
    )

    # 3. Target engineering
    df_targets = engineer_targets(df_features)
    logger.info(
        "Target engineering completed for pipeline: shape=%s",
        df_targets.shape,
    )

    # 4. Save if requested
    if save:
        output_path = settings.data.processed_with_targets_file
        save_dataframe(df_targets, output_path, index=False)
        logger.info(f"Dataset with targets saved to: {output_path}")

    return df_targets


# -----------------------------------------------------------------------------
# Self-test when run directly
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("Running target_engineering self-test...")

    try:
        df_with_targets = run_target_engineering(save=True)
        logger.info(
            "Target engineering self-test completed. "
            "Resulting shape: %s, columns: %s",
            df_with_targets.shape,
            list(df_with_targets.columns),
        )
    except Exception as exc:
        logger.exception(f"Target engineering self-test failed: {exc}")
