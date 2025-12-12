"""
Prediction utilities for Real Estate Investment Advisor.

Provides:
- load_models(...) -> loads classifier & regressor (prefers local registry then artifacts)
- predict_single(input_dict, return_feature_importance=True) -> single-row prediction
- predict_batch(df, return_proba=True, return_feature_importance=False) -> batch predictions (DataFrame)

The code assumes the classifier/regressor pipelines were saved as sklearn Pipelines
(e.g. preprocessor + estimator) and can be used directly with .predict / .predict_proba.
Feature importance extraction is best-effort: it will attempt to recover feature names
and the underlying estimator's importances/coefficients.

Example:
    from src.models.predict import predict_single
    inp = {"City": "Mumbai", "Price_in_Lakhs": 120.0, "Size_in_SqFt": 1000, "BHK": 3, ...}
    out = predict_single(inp)
    print(out)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import numpy as np
import pandas as pd

# Safe project imports (works when run as a script)
try:
    from src.config import settings
    from src.utils.logger import get_logger
    from src.models import registry
    from src.utils.io_utils import load_pickle
except Exception:
    import sys

    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.config import settings  # type: ignore
    from src.utils.logger import get_logger  # type: ignore
    from src.models import registry  # type: ignore
    from src.utils.io_utils import load_pickle  # type: ignore

logger = get_logger(__name__)


@dataclass
class PredictionResult:
    good_investment: int
    good_investment_proba: Optional[float]
    future_price_5y: Optional[float]
    model_used_classifier: str
    model_used_regressor: str
    top_feature_importances: Optional[Dict[str, float]] = None


# ---------------------------
# Model loading helpers
# ---------------------------

def _load_pipeline_from_artifact(path: Path) -> Any:
    """Load a joblib/pickle pipeline from a given artifact path."""
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    try:
        # use joblib via load_pickle (joblib wrapper)
        model = load_pickle(path)
        logger.info("Loaded pipeline from artifact: %s", path)
        return model
    except Exception as exc:
        logger.exception("Failed to load model from path %s: %s", path, exc)
        raise


def load_models(
    classifier_name: str = "good_investment_classifier",
    regressor_name: str = "future_price_regressor",
    prefer_registry: bool = True,
) -> Tuple[Any, Any, str, str]:
    """
    Load classifier and regressor pipelines.

    Strategy:
      - If prefer_registry: try registry.load_model(name) for each (may return mlflow model or local)
      - If that fails or registry not populated: fallback to settings.artifacts.classifier_model_file
        and settings.artifacts.regressor_model_file.

    Returns:
        (classifier_pipeline, regressor_pipeline, classifier_source, regressor_source)
    """
    classifier = None
    regressor = None
    classifier_source = ""
    regressor_source = ""

    # Try registry first if preferred
    if prefer_registry:
        try:
            mod = registry.load_model(classifier_name, preferred="local")
            classifier = mod
            classifier_source = f"registry:{classifier_name}"
            logger.info("Loaded classifier from registry: %s", classifier_name)
        except Exception as exc:
            logger.debug("Could not load classifier from registry: %s", exc)

        try:
            mod = registry.load_model(regressor_name, preferred="local")
            regressor = mod
            regressor_source = f"registry:{regressor_name}"
            logger.info("Loaded regressor from registry: %s", regressor_name)
        except Exception as exc:
            logger.debug("Could not load regressor from registry: %s", exc)

    # Fallback to artifacts paths if any missing
    if classifier is None:
        try:
            classifier_path = settings.artifacts.classifier_model_file
            classifier = _load_pipeline_from_artifact(classifier_path)
            classifier_source = f"artifact:{classifier_path}"
        except Exception as exc:
            logger.exception("Failed to load classifier from artifact path: %s", exc)
            raise

    if regressor is None:
        try:
            regressor_path = settings.artifacts.regressor_model_file
            regressor = _load_pipeline_from_artifact(regressor_path)
            regressor_source = f"artifact:{regressor_path}"
        except Exception as exc:
            logger.exception("Failed to load regressor from artifact path: %s", exc)
            # regression is optional: return classifier-only if regressor not found
            regressor = None
            regressor_source = "none"

    return classifier, regressor, classifier_source, regressor_source


# ---------------------------
# Feature importance helpers
# ---------------------------

def _get_feature_names_from_pipeline(pipeline) -> List[str]:
    """
    Attempt to extract feature names after preprocessing from a pipeline that
    has a ColumnTransformer as 'preprocessor' step.
    """
    try:
        # Pipeline with named steps
        if hasattr(pipeline, "named_steps") and "preprocessor" in pipeline.named_steps:
            preproc = pipeline.named_steps["preprocessor"]
            # sklearn >=1.0 ColumnTransformer has get_feature_names_out
            if hasattr(preproc, "get_feature_names_out"):
                names = list(preproc.get_feature_names_out())
                return names
            # fallback: try transformers_
            if hasattr(preproc, "transformers_"):
                names: List[str] = []
                for name, trans, cols in preproc.transformers_:
                    try:
                        if hasattr(trans, "get_feature_names_out"):
                            sub = list(trans.get_feature_names_out(cols))
                            names.extend(sub)
                        else:
                            # if cols is list-like of column names, add as-is
                            if isinstance(cols, (list, tuple, np.ndarray)):
                                names.extend([str(c) for c in cols])
                            else:
                                names.extend([str(cols)])
                    except Exception:
                        # best-effort continue
                        if isinstance(cols, (list, tuple, np.ndarray)):
                            names.extend([str(c) for c in cols])
                        else:
                            names.extend([str(cols)])
                return names
    except Exception:
        logger.debug("Failed to extract feature names from pipeline.", exc_info=True)
    # As a fallback, return an empty list
    return []


def _get_importances_from_pipeline(pipeline, top_n: int = 10) -> Dict[str, float]:
    """
    Best-effort extraction of feature importances.

    Works for:
      - RandomForest-based models with feature_importances_
      - Linear models with coef_
    Returns top_n features sorted by absolute importance.
    """
    try:
        # If pipeline has final estimator under named_steps 'model' or last step
        est = None
        if hasattr(pipeline, "named_steps") and "model" in pipeline.named_steps:
            est = pipeline.named_steps["model"]
        else:
            # try last step of pipeline
            if hasattr(pipeline, "steps") and pipeline.steps:
                est = pipeline.steps[-1][1]

        if est is None:
            return {}

        feature_names = _get_feature_names_from_pipeline(pipeline)

        importances = None
        if hasattr(est, "feature_importances_"):
            importances = np.array(est.feature_importances_)
        elif hasattr(est, "coef_"):
            coef = getattr(est, "coef_")
            # handle multi-output
            if coef.ndim == 1:
                importances = np.abs(np.array(coef))
            else:
                importances = np.abs(np.mean(coef, axis=0))
        else:
            return {}

        # If feature_names length mismatches importances, try to handle it
        if feature_names and len(feature_names) == len(importances):
            pairs = list(zip(feature_names, importances))
        else:
            # fallback: enumerate generic feature indices
            pairs = [(f"f{i}", float(v)) for i, v in enumerate(importances)]

        # Sort by importance desc and keep top_n
        pairs_sorted = sorted(pairs, key=lambda x: float(x[1]), reverse=True)[:top_n]
        return {str(k): float(v) for k, v in pairs_sorted}
    except Exception:
        logger.debug("Failed to extract/importances from pipeline.", exc_info=True)
        return {}


# ---------------------------
# Prediction functions
# ---------------------------

def _to_dataframe(input_data: Any) -> pd.DataFrame:
    """Convert dict or DataFrame to a pandas DataFrame with single row if needed."""
    if isinstance(input_data, pd.DataFrame):
        return input_data.copy()
    if isinstance(input_data, dict):
        return pd.DataFrame([input_data])
    # try coercion
    return pd.DataFrame(input_data)


def predict_batch(
    df: pd.DataFrame,
    classifier_pipeline: Any,
    regressor_pipeline: Optional[Any] = None,
    return_proba: bool = True,
    return_feature_importance: bool = False,
) -> pd.DataFrame:
    """
    Predict for a batch DataFrame and return results with appended columns.

    Columns appended:
      - Good_Investment (int)
      - Good_Investment_Proba (float) if return_proba else NaN
      - Future_Price_5Y (float) if regressor present else NaN

    If return_feature_importance is True, will compute best-effort top feature importances
    and include them in a 'Feature_Importances' column (dict).
    """
    X = df.copy()
    results = {}

    # Classification predictions
    try:
        y_pred = classifier_pipeline.predict(X)
        results["Good_Investment"] = y_pred.astype(int)
        if return_proba:
            try:
                proba = classifier_pipeline.predict_proba(X)[:, 1]
                results["Good_Investment_Proba"] = proba
            except Exception:
                # some classifiers may not support predict_proba
                results["Good_Investment_Proba"] = np.array([None] * len(X), dtype=object)
    except Exception as exc:
        logger.exception("Classification prediction failed: %s", exc)
        results["Good_Investment"] = np.array([None] * len(X), dtype=object)
        results["Good_Investment_Proba"] = np.array([None] * len(X), dtype=object)

    # Regression predictions
    if regressor_pipeline is not None:
        try:
            y_reg = regressor_pipeline.predict(X)
            results["Future_Price_5Y"] = y_reg.astype(float)
        except Exception as exc:
            logger.exception("Regression prediction failed: %s", exc)
            results["Future_Price_5Y"] = np.array([None] * len(X), dtype=object)
    else:
        results["Future_Price_5Y"] = np.array([None] * len(X), dtype=object)

    # Build output DataFrame
    out = X.reset_index(drop=True).copy()
    for k, v in results.items():
        out[k] = v

    # Feature importances (best-effort) - only compute once and add same dict for all rows
    if return_feature_importance:
        fi = _get_importances_from_pipeline(classifier_pipeline)
        if not fi and regressor_pipeline is not None:
            fi = _get_importances_from_pipeline(regressor_pipeline)
        out["Feature_Importances"] = [fi] * len(out)

    return out


def predict_single(
    input_data: dict,
    classifier_name: str = "good_investment_classifier",
    regressor_name: str = "future_price_regressor",
    prefer_registry: bool = True,
    return_feature_importance: bool = True,
) -> PredictionResult:
    """
    Predict for a single input dict.

    Returns a PredictionResult dataclass.
    """
    df = _to_dataframe(input_data)

    classifier, regressor, cls_source, reg_source = load_models(
        classifier_name=classifier_name,
        regressor_name=regressor_name,
        prefer_registry=prefer_registry,
    )

    # run batch predict on single-row df
    out_df = predict_batch(
        df,
        classifier_pipeline=classifier,
        regressor_pipeline=regressor,
        return_proba=True,
        return_feature_importance=return_feature_importance,
    )

    row = out_df.iloc[0]

    top_fi = None
    if return_feature_importance:
        top_fi = row.get("Feature_Importances", None)

    result = PredictionResult(
        good_investment=int(row.get("Good_Investment")) if pd.notna(row.get("Good_Investment")) else 0,
        good_investment_proba=(float(row.get("Good_Investment_Proba")) if pd.notna(row.get("Good_Investment_Proba")) and row.get("Good_Investment_Proba") is not None else None),
        future_price_5y=(float(row.get("Future_Price_5Y")) if pd.notna(row.get("Future_Price_5Y")) and row.get("Future_Price_5Y") is not None else None),
        model_used_classifier=cls_source,
        model_used_regressor=reg_source,
        top_feature_importances=top_fi,
    )

    logger.info(
        "Prediction result -- good_investment=%s proba=%s future_price_5y=%s (models: %s, %s)",
        result.good_investment,
        result.good_investment_proba,
        result.future_price_5y,
        cls_source,
        reg_source,
    )

    return result


# ---------------------------
# CLI self-test
# ---------------------------

if __name__ == "__main__":
    logger.info("Running predict.py self-test...")

    # minimal synthetic input (adapt keys to your dataset)
    sample_input = {
        "City": "Mumbai",
        "Price_in_Lakhs": 120.0,
        "Size_in_SqFt": 1000,
        "BHK": 3,
        "Amenities": "Gym,Pool,Park",
        "Nearby_Schools": 4,
        "Nearby_Hospitals": 2,
        "Year_Built": 2015,
        # add more keys depending on your processed dataset
    }

    try:
        pred = predict_single(sample_input)
        logger.info("Sample prediction: %s", asdict(pred))
    except Exception as exc:
        logger.exception("predict.py self-test failed: %s", exc)
