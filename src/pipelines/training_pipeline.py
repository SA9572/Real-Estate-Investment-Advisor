"""
Training pipeline orchestration for Real Estate Investment Advisor.

This module runs the full training pipeline end-to-end:

1. Data preprocessing (src.data.preprocess.run_preprocessing)
2. Feature engineering & target engineering (src.features.target_engineering.run_target_engineering)
3. Optional train/test split (src.data.split_data.run_split_and_save)
4. Train classification model (src.models.train_classifier.train_and_select_best_classifier)
5. Train regression model (src.models.train_regressor.train_and_select_best_regressor)
6. Register trained models into local registry (src.models.registry.register_local_model)
7. Save a small training summary (metrics) to artifacts/reports

Usage:
    python -m src.pipelines.training_pipeline
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Optional

# Defensive imports allowing the module to be run as script
try:
    # core utilities
    from src.utils.logger import get_logger
    from src.config import settings

    # pipeline pieces
    from src.data.preprocess import run_preprocessing
    from src.features.target_engineering import run_target_engineering
    from src.data.split_data import run_split_and_save
    from src.models.train_classifier import train_and_select_best_classifier
    from src.models.train_regressor import train_and_select_best_regressor
    from src.models.registry import register_local_model
    from src.utils.io_utils import save_json
except Exception:
    import sys

    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.utils.logger import get_logger  # type: ignore
    from src.config import settings  # type: ignore

    from src.data.preprocess import run_preprocessing  # type: ignore
    from src.features.target_engineering import run_target_engineering  # type: ignore
    from src.data.split_data import run_split_and_save  # type: ignore
    from src.models.train_classifier import train_and_select_best_classifier  # type: ignore
    from src.models.train_regressor import train_and_select_best_regressor  # type: ignore
    from src.models.registry import register_local_model  # type: ignore
    from src.utils.io_utils import save_json  # type: ignore

logger = get_logger(__name__)


def _resolve_reports_dir() -> Path:
    art = getattr(settings, "artifacts", None)
    if art is not None:
        rep = getattr(art, "reports_dir", None)
        if rep:
            p = Path(rep)
            p.mkdir(parents=True, exist_ok=True)
            return p
        base = getattr(art, "base_dir", None)
        if base:
            p = Path(base) / "reports"
            p.mkdir(parents=True, exist_ok=True)
            return p
    project_root = Path(__file__).resolve().parents[2]
    p = project_root / "artifacts" / "reports"
    p.mkdir(parents=True, exist_ok=True)
    return p


def run_training_pipeline(
    *,
    do_preprocessing: bool = True,
    do_target_engineering: bool = True,
    do_split: bool = True,
    train_classifier: bool = True,
    train_regressor: bool = True,
    register_models: bool = True,
) -> Dict[str, Any]:
    """
    Orchestrate the full training pipeline.

    Returns a dictionary summarizing produced artifacts and metrics.

    Args:
        do_preprocessing: If True, run preprocessing step.
        do_target_engineering: If True, run feature + target engineering.
        do_split: If True, run train/test split.
        train_classifier: If True, train classification model.
        train_regressor: If True, train regression model.
        register_models: If True, register trained models into local registry.
    """
    logger.info("Starting training pipeline with config: preprocessing=%s, targets=%s, split=%s, classifier=%s, regressor=%s, register=%s",
                do_preprocessing, do_target_engineering, do_split, train_classifier, train_regressor, register_models)

    results: Dict[str, Any] = {"steps": {}, "models": {}, "artifacts": {}}
    reports_dir = _resolve_reports_dir()

    # 1. Preprocessing
    try:
        if do_preprocessing:
            logger.info("Step 1/6: Running data preprocessing...")
            df_processed = run_preprocessing(save=True)
            results["steps"]["preprocessing"] = {"status": "completed", "processed_rows": int(df_processed.shape[0]), "processed_cols": int(df_processed.shape[1])}
        else:
            logger.info("Skipping preprocessing as requested.")
            results["steps"]["preprocessing"] = {"status": "skipped"}
    except Exception as exc:
        logger.exception("Preprocessing failed: %s", exc)
        results["steps"]["preprocessing"] = {"status": "failed", "error": str(exc)}
        # fail fast - preprocessing is required for downstream steps
        return results

    # 2. Feature & Target Engineering
    try:
        if do_target_engineering:
            logger.info("Step 2/6: Running feature & target engineering...")
            df_with_targets = run_target_engineering(save=True)
            results["steps"]["feature_target_engineering"] = {"status": "completed", "rows": int(df_with_targets.shape[0]), "cols": int(df_with_targets.shape[1])}
        else:
            logger.info("Skipping feature & target engineering as requested.")
            results["steps"]["feature_target_engineering"] = {"status": "skipped"}
    except Exception as exc:
        logger.exception("Feature/Target engineering failed: %s", exc)
        results["steps"]["feature_target_engineering"] = {"status": "failed", "error": str(exc)}
        return results

    # 3. Data split
    try:
        if do_split:
            logger.info("Step 3/6: Creating train/test split...")
            train_df, test_df = run_split_and_save(save=True)  # uses settings for test_size
            results["steps"]["split"] = {"status": "completed", "train_rows": int(train_df.shape[0]), "test_rows": int(test_df.shape[0])}
        else:
            logger.info("Skipping train/test split as requested.")
            results["steps"]["split"] = {"status": "skipped"}
    except Exception as exc:
        logger.exception("Data splitting failed: %s", exc)
        results["steps"]["split"] = {"status": "failed", "error": str(exc)}
        return results

    # 4. Train classifier
    classifier_info = None
    try:
        if train_classifier:
            logger.info("Step 4/6: Training classifier...")
            classifier_pipeline, classifier_best_info = train_and_select_best_classifier(save_metrics_summary=True)
            results["models"]["classifier"] = {"status": "trained", "model_name": classifier_best_info.get("model_name"), "run_id": classifier_best_info.get("run_id"), "metrics": classifier_best_info.get("metrics")}
            classifier_info = classifier_best_info
        else:
            logger.info("Skipping classifier training as requested.")
            results["models"]["classifier"] = {"status": "skipped"}
    except Exception as exc:
        logger.exception("Classifier training failed: %s", exc)
        results["models"]["classifier"] = {"status": "failed", "error": str(exc)}
        # continue to try regressor optionally
        classifier_pipeline = None

    # 5. Train regressor
    regressor_info = None
    try:
        if train_regressor:
            logger.info("Step 5/6: Training regressor...")
            regressor_pipeline, regressor_best_info = train_and_select_best_regressor(save_metrics_summary=True)
            results["models"]["regressor"] = {"status": "trained", "model_name": regressor_best_info.get("model_name"), "run_id": regressor_best_info.get("run_id"), "metrics": regressor_best_info.get("metrics")}
            regressor_info = regressor_best_info
        else:
            logger.info("Skipping regressor training as requested.")
            results["models"]["regressor"] = {"status": "skipped"}
    except Exception as exc:
        logger.exception("Regressor training failed: %s", exc)
        results["models"]["regressor"] = {"status": "failed", "error": str(exc)}
        regressor_pipeline = None

    # 6. Register models in local registry
    try:
        if register_models:
            logger.info("Step 6/6: Registering trained models into local registry (if available)...")
            # Classifier registration
            try:
                if classifier_info and getattr(settings, "artifacts", None):
                    cls_path = settings.artifacts.classifier_model_file
                    run_id = classifier_info.get("run_id")
                    metrics = classifier_info.get("metrics")
                    register_local_model(source_model_path=cls_path, model_name="good_investment_classifier", run_id=run_id, metrics=metrics, notes="Auto-registered by training_pipeline")
                    results["models"]["classifier"]["registered"] = True
                    results["models"]["classifier"]["registered_path"] = str(cls_path)
                else:
                    results["models"]["classifier"]["registered"] = False
            except Exception as exc:
                logger.exception("Failed to register classifier: %s", exc)
                results["models"]["classifier"]["registered"] = False
                results["models"]["classifier"].setdefault("registered_error", str(exc))

            # Regressor registration
            try:
                if regressor_info and getattr(settings, "artifacts", None):
                    reg_path = settings.artifacts.regressor_model_file
                    run_id = regressor_info.get("run_id")
                    metrics = regressor_info.get("metrics")
                    register_local_model(source_model_path=reg_path, model_name="future_price_regressor", run_id=run_id, metrics=metrics, notes="Auto-registered by training_pipeline")
                    results["models"]["regressor"]["registered"] = True
                    results["models"]["regressor"]["registered_path"] = str(reg_path)
                else:
                    results["models"]["regressor"]["registered"] = False
            except Exception as exc:
                logger.exception("Failed to register regressor: %s", exc)
                results["models"]["regressor"]["registered"] = False
                results["models"]["regressor"].setdefault("registered_error", str(exc))
        else:
            logger.info("Skipping model registration as requested.")
            results["models"]["classifier"]["registered"] = False
            results["models"]["regressor"]["registered"] = False
    except Exception as exc:
        logger.exception("Model registration step failed: %s", exc)

    # Save a final training report summary
    try:
        summary_path = _resolve_reports_dir() / "training_pipeline_summary.json"
        save_json = save_json  # already imported
        save_json(results, summary_path)
        results["artifacts"]["training_summary"] = str(summary_path)
        logger.info("Saved training pipeline summary to %s", summary_path)
    except Exception as exc:
        logger.exception("Failed to save training summary: %s", exc)

    logger.info("Training pipeline finished.")
    return results


# CLI runner
if __name__ == "__main__":
    logger.info("Running training pipeline as script...")

    # Quick CLI-style toggles could be added here by parsing env or argv; keep simple for now.
    out = run_training_pipeline(
        do_preprocessing=True,
        do_target_engineering=True,
        do_split=True,
        train_classifier=True,
        train_regressor=True,
        register_models=True,
    )

    logger.info("Pipeline output summary: %s", out)
    print("Training pipeline finished. Summary written to:", out.get("artifacts", {}).get("training_summary"))
