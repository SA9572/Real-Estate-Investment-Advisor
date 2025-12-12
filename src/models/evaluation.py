"""
Evaluation utilities for Real Estate Investment Advisor.

Provides:
- classification_metrics: accuracy, precision, recall, f1, roc_auc
- regression_metrics: mae, rmse, r2
- plot_confusion_matrix: diagnostic plot for classification
- save_metrics_report: persist metrics (uses src.utils.io_utils.save_json)
- to_serializable: helper to ensure values are JSON-serializable

Usage:
    from src.models.evaluation import classification_metrics, regression_metrics
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

import numpy as np

# Safe imports (works when run as script)
try:
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        confusion_matrix,
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )
    import matplotlib.pyplot as plt

    from src.utils.logger import get_logger
    from src.utils.io_utils import save_json
    from src.config import settings
except Exception:
    import sys

    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        confusion_matrix,
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )
    import matplotlib.pyplot as plt

    from src.utils.logger import get_logger  # type: ignore
    from src.utils.io_utils import save_json  # type: ignore
    from src.config import settings  # type: ignore

logger = get_logger(__name__)


@dataclass
class ClassificationResult:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: Optional[float] = None
    support_pos: Optional[int] = None
    support_neg: Optional[int] = None


@dataclass
class RegressionResult:
    mae: float
    rmse: float
    r2: float


def to_serializable(obj: Any) -> Any:
    """
    Convert basic numpy types to native Python types so results can be JSON serialized.
    """
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    zero_division: int = 0,
) -> Tuple[ClassificationResult, Dict[str, Any]]:
    """
    Compute common classification metrics.

    Returns:
        - ClassificationResult dataclass
        - metrics dict (JSON-serializable)
    """
    # Basic metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=zero_division)
    rec = recall_score(y_true, y_pred, zero_division=zero_division)
    f1 = f1_score(y_true, y_pred, zero_division=zero_division)

    # ROC AUC (if probabilities provided)
    roc_auc = None
    if y_proba is not None:
        try:
            roc_auc = float(roc_auc_score(y_true, y_proba))
        except Exception:
            roc_auc = None

    # confusion matrix and supports
    cm = confusion_matrix(y_true, y_pred)
    # Ensure ravel works even for unexpected shapes
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
    else:
        # fallback: flatten and pad
        flat = cm.flatten().tolist()
        flat = flat + [0] * max(0, 4 - len(flat))
        tn, fp, fn, tp = flat[0], flat[1], flat[2], flat[3]

    support_pos = int(tp + fn)
    support_neg = int(tn + fp)

    result = ClassificationResult(
        accuracy=float(acc),
        precision=float(prec),
        recall=float(rec),
        f1=float(f1),
        roc_auc=float(roc_auc) if roc_auc is not None else None,
        support_pos=support_pos,
        support_neg=support_neg,
    )

    metrics_dict: Dict[str, Any] = {
        "accuracy": to_serializable(acc),
        "precision": to_serializable(prec),
        "recall": to_serializable(rec),
        "f1": to_serializable(f1),
        "roc_auc": to_serializable(roc_auc) if roc_auc is not None else None,
        "support_pos": support_pos,
        "support_neg": support_neg,
    }

    logger.info(
        "Classification metrics -- acc: %.4f, prec: %.4f, rec: %.4f, f1: %.4f, roc_auc: %s",
        acc,
        prec,
        rec,
        f1,
        f"{roc_auc:.4f}" if roc_auc is not None else "N/A",
    )

    return result, metrics_dict


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[RegressionResult, Dict[str, Any]]:
    """
    Compute regression metrics: MAE, RMSE, R^2.

    Note: uses a version-safe RMSE computation (sqrt of MSE) so it works
    with sklearn versions that don't support `squared=` argument.
    """
    mae = mean_absolute_error(y_true, y_pred)

    # Compute MSE then RMSE in a way that works for all sklearn versions
    try:
        # preferred: mean_squared_error might accept squared=False on newer versions
        mse = mean_squared_error(y_true, y_pred)
    except TypeError:
        # fallback - though mean_squared_error without squared should still work;
        # keep fallback for robustness
        mse = float(np.mean((np.array(y_true) - np.array(y_pred)) ** 2))

    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)

    result = RegressionResult(mae=float(mae), rmse=rmse, r2=float(r2))

    metrics_dict: Dict[str, Any] = {
        "mae": to_serializable(mae),
        "rmse": to_serializable(rmse),
        "r2": to_serializable(r2),
    }

    logger.info(
        "Regression metrics -- mae: %.4f, rmse: %.4f, r2: %.4f",
        mae,
        rmse,
        r2,
    )

    return result, metrics_dict


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[Tuple[str, str]] = ("neg", "pos"),
    figsize: Tuple[int, int] = (6, 4),
    cmap: str = "Blues",
):
    """
    Plot and return a Matplotlib Figure containing the confusion matrix.

    Args:
        y_true: true labels (0/1)
        y_pred: predicted labels (0/1)
        labels: tuple to label rows/cols (index 0 label, index 1 label)
        figsize: size of the returned figure
        cmap: color map name

    Returns:
        matplotlib.figure.Figure
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )

    # Loop over data dimensions and create text annotations.
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    return fig


def save_metrics_report(metrics: Dict[str, Any], task: str = "classification", filename: Optional[Path] = None) -> Path:
    """
    Save metrics dictionary to artifacts/reports JSON file.

    By default the file is saved to settings.artifacts.reports_dir with a
    sensible filename.

    Returns:
        Path to saved JSON file.
    """
    if filename is None:
        fname = f"{task}_metrics_summary.json"
        filename = settings.artifacts.reports_dir / fname

    filename.parent.mkdir(parents=True, exist_ok=True)

    # Make sure metrics are serializable (convert numpy types)
    serializable = {k: to_serializable(v) for k, v in metrics.items()}

    save_json(serializable, filename)
    logger.info("Saved metrics report to: %s", filename)
    return filename


# ---------------------------------------------------------------------------
# Self-test when running this file directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logger.info("Running evaluation.py self-test...")

    # small synthetic test
    y_true_cls = np.array([0, 1, 1, 0, 1, 0, 1, 1])
    y_pred_cls = np.array([0, 1, 0, 0, 1, 0, 0, 1])
    y_proba_cls = np.array([0.1, 0.9, 0.4, 0.2, 0.85, 0.05, 0.3, 0.95])

    cls_result, cls_metrics = classification_metrics(y_true_cls, y_pred_cls, y_proba_cls)
    logger.info("Classification self-test metrics: %s", cls_metrics)

    fig = plot_confusion_matrix(y_true_cls, y_pred_cls, labels=("no", "yes"))
    # Save confusion matrix figure to artifacts/reports for inspection
    fig_path = settings.artifacts.reports_dir / "confusion_matrix_example.png"
    fig.savefig(fig_path)
    logger.info("Saved confusion matrix example to: %s", fig_path)

    # Regression synthetic test
    y_true_reg = np.array([100.0, 200.0, 150.0, 175.0, 300.0])
    y_pred_reg = np.array([110.0, 190.0, 160.0, 170.0, 295.0])

    reg_result, reg_metrics = regression_metrics(y_true_reg, y_pred_reg)
    logger.info("Regression self-test metrics: %s", reg_metrics)

    # Save reports
    save_metrics_report(cls_metrics, task="classification")
    save_metrics_report(reg_metrics, task="regression")

    logger.info("evaluation.py self-test completed.")
