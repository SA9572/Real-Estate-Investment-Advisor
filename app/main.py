# app/main.py
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any

from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for

# Safe imports - allow running the app package from project root
try:
    from src.pipelines.inference_pipeline import load_inference_models, predict_single_input
    from src.visualization.eda_plots import _resolve_plots_dir, plot_price_trend_by_city, plot_area_vs_return_scatter
    from src.utils.logger import get_logger
    from src.config import settings
except Exception:
    import sys
    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from src.pipelines.inference_pipeline import load_inference_models, predict_single_input  # type: ignore
    from src.visualization.eda_plots import _resolve_plots_dir, plot_price_trend_by_city, plot_area_vs_return_scatter  # type: ignore
    from src.utils.logger import get_logger  # type: ignore
    from src.config import settings  # type: ignore

logger = get_logger(__name__)

bp = Blueprint("main", __name__, template_folder="templates")


# Load models at import time (cached in inference pipeline)
try:
    load_inference_models()
except Exception as exc:
    logger.warning("Could not pre-load models at app start: %s", exc)


@bp.route("/", methods=["GET"])
def index():
    """Home page — data input form and quick links."""
    return render_template("index.html")


@bp.route("/predict", methods=["POST"])
def predict():
    """
    Handle form submission from index page.
    We parse the incoming form, coerce types where possible, call prediction,
    then render results.
    """
    # Parse form fields using helper
    from app.forms import parse_property_form  # local import
    form_data, errors = parse_property_form(request.form)
    if errors:
        for e in errors:
            flash(e, "danger")
        return redirect(url_for("main.index"))

    # Call the prediction function
    try:
        out = predict_single_input(form_data)
    except Exception as exc:
        logger.exception("Prediction failed: %s", exc)
        flash("Model prediction failed. See logs for details.", "danger")
        return redirect(url_for("main.index"))

    result: Dict[str, Any] = out.get("result") if out.get("success") else {"error": out.get("error")}
    # Generate a couple of quick plots (best-effort) and save into plots dir for display
    plots_dir = _resolve_plots_dir()
    try:
        # Use small sample plots focused on city/price/area if possible
        # These functions return Matplotlib figures; saving handled inside them when save=True
        # We call with save=True so they persist under artifacts/plots
        plot_price_trend_by_city(save=True)
        plot_area_vs_return_scatter(save=True)
    except Exception as exc:
        logger.debug("Could not create quick EDA plots: %s", exc)

    # Discover plots to show to the user
    plot_files = []
    try:
        plot_dir = Path(plots_dir)
        # find png/jpg files
        for p in sorted(plot_dir.glob("*")):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".svg"):
                # produce a relative path from app.static (we will serve via static route)
                # We'll copy plots to app/static/plots/ so templates can reference them easily
                static_plots_dir = Path(current_app.static_folder) / "plots"
                static_plots_dir.mkdir(parents=True, exist_ok=True)
                dest = static_plots_dir / p.name
                # only copy if missing or source newer
                try:
                    if (not dest.exists()) or (p.stat().st_mtime > dest.stat().st_mtime):
                        import shutil
                        shutil.copy2(p, dest)
                except Exception:
                    logger.exception("Failed to copy plot to static folder: %s", p)
                plot_files.append(url_for("static", filename=f"plots/{p.name}"))
    except Exception:
        logger.exception("Failed to list plot files for results page.")

    return render_template("results.html", input=form_data, result=result, plots=plot_files)


@bp.route("/explore", methods=["GET"])
def explore():
    """
    Show EDA gallery — lists pre-generated plots in artifacts/plots or static/plots.
    """
    plots = []
    try:
        plots_dir = _resolve_plots_dir()
        for p in sorted(Path(plots_dir).glob("*")):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".svg"):
                # Copy into static folder if needed
                static_plots_dir = Path(current_app.static_folder) / "plots"
                static_plots_dir.mkdir(parents=True, exist_ok=True)
                dest = static_plots_dir / p.name
                try:
                    if (not dest.exists()) or (p.stat().st_mtime > dest.stat().st_mtime):
                        import shutil
                        shutil.copy2(p, dest)
                except Exception:
                    logger.exception("Failed to copy plot to static folder: %s", p)
                plots.append(url_for("static", filename=f"plots/{p.name}"))
    except Exception:
        logger.exception("Failed to read plots directory for explore page.")
    return render_template("explore.html", plots=plots)
