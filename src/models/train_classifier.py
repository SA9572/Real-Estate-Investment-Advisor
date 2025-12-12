"""
Training script for the classification task:
    - Target: Good_Investment (0/1)

This module:
    - Loads the processed+features+targets dataset
    - Prepares X (features) and y (Good_Investment)
    - Builds preprocessing (ColumnTransformer) for numeric + categorical features
    - Trains multiple classifiers (LogisticRegression, RandomForestClassifier)
    - Evaluates using accuracy, precision, recall, f1, roc_auc
    - Logs runs, params, metrics, and models to MLflow
    - Selects the best model by F1 score
    - Refits the best model on all data and saves it to artifacts

The resulting classifier pipeline is saved to:
    artifacts/models/classifier_good_investment.pkl
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import joblib

# -----------------------------------------------------------------------------
# Safe imports for project-local utilities
# -----------------------------------------------------------------------------
try:
    from src.config import settings
    from src.utils.logger import get_logger
    from src.utils.io_utils import save_json
    from src.utils.mlflow_utils import (
        init_mlflow_for_classification,
        start_run,
        log_params_dict,
        log_metrics_dict,
        log_sklearn_model,
    )
    from src.data.load_data import load_processed_with_targets
    from src.features.target_engineering import run_target_engineering
except ModuleNotFoundError:
    # Allow running directly: python -m src.models.train_classifier
    import sys

    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]  # .../real_estate_investment_advisor
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.config import settings  # type: ignore
    from src.utils.logger import get_logger  # type: ignore
    from src.utils.io_utils import save_json  # type: ignore
    from src.utils.mlflow_utils import (  # type: ignore
        init_mlflow_for_classification,
        start_run,
        log_params_dict,
        log_metrics_dict,
        log_sklearn_model,
    )
    from src.data.load_data import load_processed_with_targets  # type: ignore
    from src.features.target_engineering import run_target_engineering  # type: ignore


logger = get_logger(__name__)


# -----------------------------------------------------------------------------
# Evaluation helper
# -----------------------------------------------------------------------------

def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Compute standard classification metrics.

    Metrics:
        - accuracy
        - precision
        - recall
        - f1
        - roc_auc (if probabilities provided, else NaN)
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    metrics: Dict[str, float] = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }

    if y_proba is not None:
        try:
            auc = roc_auc_score(y_true, y_proba)
        except ValueError:
            auc = float("nan")
        metrics["roc_auc"] = auc
    else:
        metrics["roc_auc"] = float("nan")

    if verbose:
        logger.info("Classification metrics:")
        for k, v in metrics.items():
            logger.info("  %s: %.4f", k, v)
        logger.info("Classification report:\n%s", classification_report(y_true, y_pred, zero_division=0))

    return metrics


# -----------------------------------------------------------------------------
# Data preparation
# -----------------------------------------------------------------------------

def ensure_dataset_with_targets() -> pd.DataFrame:
    """
    Ensure that the processed dataset with targets exists.

    - If housing_with_targets.csv exists, load it.
    - Otherwise, run full feature + target engineering pipeline and return the result.
    """
    path = settings.data.processed_with_targets_file

    if path.exists():
        logger.info("Found existing processed-with-targets dataset at: %s", path)
        df = load_processed_with_targets()
    else:
        logger.warning(
            "Processed-with-targets dataset not found at: %s. "
            "Running full target engineering pipeline to create it.",
            path,
        )
        df = run_target_engineering(save=True)

    logger.info("Dataset with targets ready: shape=%s", df.shape)
    return df


def prepare_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split the dataset into X (features) and y (target = Good_Investment).

    Drops helper/target columns from features:
        - Good_Investment
        - Future_Price_5Y
        - Annual_Growth_Rate
        - Undervalued
        - Investment_Score
    """
    target_col = "Good_Investment"
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    drop_cols = {
        target_col,
        "Future_Price_5Y",
        "Annual_Growth_Rate",
        "Undervalued",
        "Investment_Score",
    }

    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols].copy()
    y = df[target_col].astype(int)

    logger.info(
        "Prepared features and target for classification. "
        "X shape=%s, y shape=%s, num_features=%d",
        X.shape,
        y.shape,
        len(feature_cols),
    )

    return X, y


# -----------------------------------------------------------------------------
# Preprocessing & model building
# -----------------------------------------------------------------------------

def build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """
    Build a ColumnTransformer that:
        - scales numeric features with StandardScaler
        - one-hot encodes categorical features with OneHotEncoder

    Returns:
        (preprocessor, numeric_columns, categorical_columns)
    """
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    logger.info(
        "Building preprocessor. Numeric features=%d, Categorical features=%d",
        len(numeric_cols),
        len(categorical_cols),
    )

    numeric_transformer = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    return preprocessor, numeric_cols, categorical_cols


def get_candidate_models(random_state: int) -> Dict[str, Any]:
    """
    Define candidate classification models.

    Returns:
        dict of model_name -> sklearn estimator
    """
    models: Dict[str, Any] = {
        "log_reg": LogisticRegression(
            max_iter=1000,
            n_jobs=-1,
            random_state=random_state,
        ),
        "rf_classifier": RandomForestClassifier(
            n_estimators=settings.training.rf_n_estimators_cls,
            max_depth=settings.training.rf_max_depth,
            random_state=random_state,
            n_jobs=-1,
        ),
    }
    return models


# -----------------------------------------------------------------------------
# Training logic
# -----------------------------------------------------------------------------

def train_and_select_best_classifier(
    save_metrics_summary: bool = True,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Train candidate classification models, evaluate, and select the best one.

    Steps:
        - Ensure dataset with targets exists
        - Prepare X, y
        - Split train/test (stratified)
        - Build preprocessor
        - For each candidate model:
            - Build pipeline (preprocessor + model)
            - Train, evaluate on test set
            - Log to MLflow
        - Select best model by F1 score
        - Refit best pipeline on full dataset (X, y)
        - Save final pipeline to artifacts/models/classifier_good_investment.pkl

    Args:
        save_metrics_summary: If True, saves a JSON metrics summary to artifacts.

    Returns:
        (best_pipeline, best_run_info)
    """
    logger.info("Starting training process for Good_Investment classifier.")

    # Ensure dataset with targets is available
    df = ensure_dataset_with_targets()

    # Prepare features and target
    X, y = prepare_features_and_target(df)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=settings.training.test_size,
        random_state=settings.training.random_state,
        stratify=y,
    )
    logger.info(
        "Train/test split completed. X_train=%s, X_test=%s",
        X_train.shape,
        X_test.shape,
    )

    # Build and fit preprocessor on training data
    preprocessor, numeric_cols, categorical_cols = build_preprocessor(X_train)
    preprocessor.fit(X_train)

    # Initialize MLflow for classification
    init_mlflow_for_classification()

    # Candidate models
    models = get_candidate_models(random_state=settings.training.random_state)
    results: List[Dict[str, Any]] = []

    # Train each model with MLflow tracking
    for model_name, model in models.items():
        logger.info("Training classification model: %s", model_name)

        with start_run(run_name=model_name, tags={"task": "classification"}) as run:
            # Build pipeline: preprocessor + model
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", model),
                ]
            )

            # Fit on training data
            pipeline.fit(X_train, y_train)

            # Predict on test data
            y_pred = pipeline.predict(X_test)
            try:
                y_proba = pipeline.predict_proba(X_test)[:, 1]
            except Exception:
                y_proba = None

            metrics = evaluate_classification(
                y_true=y_test,
                y_pred=y_pred,
                y_proba=y_proba,
                verbose=True,
            )

            # Log params and metrics to MLflow
            log_params_dict({"model_name": model_name, **model.get_params()})
            log_metrics_dict(metrics)

            # Log model to MLflow
            log_sklearn_model(
                model=pipeline,
                artifact_path="model",
                registered_model_name=None,
            )

            # Collect result row
            run_id = run.info.run_id
            result_row: Dict[str, Any] = {
                "model_name": model_name,
                "run_id": run_id,
                **metrics,
            }
            results.append(result_row)
            logger.info("Completed MLflow run for model: %s (run_id=%s)", model_name, run_id)

    if not results:
        raise RuntimeError("No models were trained; results list is empty.")

    # Select best model by F1 score
    results_df = pd.DataFrame(results)
    best_idx = results_df["f1"].idxmax()
    best_row = results_df.iloc[best_idx]

    best_model_name = best_row["model_name"]
    best_run_id = best_row["run_id"]

    logger.info("Best classification model: %s (run_id=%s)", best_model_name, best_run_id)
    logger.info("Best model metrics:\n%s", best_row.to_string())

    # Refit best model on full dataset
    best_model = models[best_model_name]
    best_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", best_model),
        ]
    )
    best_pipeline.fit(X, y)
    logger.info("Best classifier pipeline refitted on full dataset.")

    # Save final pipeline to artifacts
    model_path = settings.artifacts.classifier_model_file
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)
    logger.info("Saved best classifier pipeline to: %s", model_path)

    # Optionally save metrics summary
    if save_metrics_summary:
        metrics_summary_path = settings.artifacts.metrics_summary_file
        metrics_summary = {
            "task": "classification",
            "target": "Good_Investment",
            "models": results_df.to_dict(orient="records"),
            "best_model": {
                "model_name": best_model_name,
                "run_id": best_run_id,
            },
        }
        save_json(metrics_summary, metrics_summary_path)
        logger.info("Classification metrics summary saved to: %s", metrics_summary_path)

    best_run_info = {
        "model_name": best_model_name,
        "run_id": best_run_id,
        "metrics": best_row.to_dict(),
    }

    return best_pipeline, best_run_info


# -----------------------------------------------------------------------------
# Self-test when run directly
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("Running train_classifier self-test...")

    try:
        pipeline, best_info = train_and_select_best_classifier(save_metrics_summary=True)
        logger.info(
            "train_classifier self-test completed. Best model: %s (run_id=%s)",
            best_info["model_name"],
            best_info["run_id"],
        )
    except Exception as exc:
        logger.exception("train_classifier self-test failed: %s", exc)
