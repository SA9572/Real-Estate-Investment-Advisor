"""
Inference pipeline for Real Estate Investment Advisor.

Provides:
 - programmatic API:
     load_inference_models(...)
     predict_single_input(...)
     predict_batch_inputs(...)
 - optional Flask app which exposes HTTP endpoints:
     GET  /health
     POST /predict       -> expects JSON object (single record)
     POST /predict_batch -> expects JSON array (multiple records)

The Flask app will load models once at startup and reuse them.
"""

from __future__ import annotations

from dataclasses import asdict
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Safe imports for project context
try:
    from flask import Flask, request, jsonify
    from flask_cors import CORS
    FLASK_AVAILABLE = True
except Exception:
    FLASK_AVAILABLE = False

try:
    from src.config import settings
    from src.utils.logger import get_logger
    from src.models.predict import load_models, predict_single, predict_batch
    from src.models.registry import load_model
except Exception:
    # allow running as a script from any cwd
    import sys

    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.config import settings  # type: ignore
    from src.utils.logger import get_logger  # type: ignore
    from src.models.predict import load_models, predict_single, predict_batch  # type: ignore
    from src.models.registry import load_model  # type: ignore

logger = get_logger(__name__)

# Globals to cache loaded models
_GLOBAL_MODELS: Dict[str, Any] = {
    "classifier": None,
    "regressor": None,
    "classifier_source": None,
    "regressor_source": None,
}


def load_inference_models(
    classifier_name: str = "good_investment_classifier",
    regressor_name: str = "future_price_regressor",
    prefer_registry: bool = True,
) -> Tuple[Any, Optional[Any], str, str]:
    """
    Load classifier and regressor pipelines and cache them globally for inference.

    Returns:
        (classifier, regressor, classifier_source, regressor_source)
    """
    logger.info("Loading inference models (classifier=%s, regressor=%s, prefer_registry=%s)",
                classifier_name, regressor_name, prefer_registry)

    classifier, regressor, classifier_source, regressor_source = load_models(
        classifier_name=classifier_name,
        regressor_name=regressor_name,
        prefer_registry=prefer_registry,
    )

    _GLOBAL_MODELS["classifier"] = classifier
    _GLOBAL_MODELS["regressor"] = regressor
    _GLOBAL_MODELS["classifier_source"] = classifier_source
    _GLOBAL_MODELS["regressor_source"] = regressor_source

    logger.info("Models loaded: classifier_source=%s regressor_source=%s", classifier_source, regressor_source)
    return classifier, regressor, classifier_source, regressor_source


def _ensure_models_loaded() -> None:
    """
    Ensure that global models are loaded; if not, load with defaults.
    """
    if _GLOBAL_MODELS["classifier"] is None:
        try:
            load_inference_models(
                classifier_name=getattr(settings, "models", {}).get("classifier_name", "good_investment_classifier"),
                regressor_name=getattr(settings, "models", {}).get("regressor_name", "future_price_regressor"),
                prefer_registry=True
            )
        except Exception as exc:
            logger.exception("Failed to load models in _ensure_models_loaded(): %s", exc)
            raise


# ---------------
# Programmatic API
# ---------------

def predict_single_input(input_data: Dict[str, Any], return_feature_importance: bool = True) -> Dict[str, Any]:
    """
    Run prediction for a single input dict.

    Returns a JSON-serializable dict with:
      - good_investment (0/1)
      - good_investment_proba (float)
      - future_price_5y (float or None)
      - model_used_classifier, model_used_regressor
      - top_feature_importances (dict) if available
    """
    _ensure_models_loaded()
    try:
        # We delegate to predict.predict_single which will (re)load models if needed,
        # but since we preloaded we expect it to reuse local artifacts.
        result_obj = predict_single(
            input_data,
            classifier_name=getattr(settings, "models", {}).get("classifier_name", "good_investment_classifier"),
            regressor_name=getattr(settings, "models", {}).get("regressor_name", "future_price_regressor"),
            prefer_registry=True,
            return_feature_importance=return_feature_importance,
        )
        # result_obj is a dataclass PredictionResult — convert to dict safely
        result = asdict(result_obj)
        return {"success": True, "result": result}
    except Exception as exc:
        logger.exception("predict_single_input failed: %s", exc)
        return {"success": False, "error": str(exc)}


def predict_batch_inputs(inputs: List[Dict[str, Any]], return_feature_importance: bool = False) -> Dict[str, Any]:
    """
    Run batch predictions for a list of input dicts.

    Returns:
      - success: bool
      - results: list of per-row outputs (dicts) or an error message
    """
    _ensure_models_loaded()
    classifier = _GLOBAL_MODELS["classifier"]
    regressor = _GLOBAL_MODELS["regressor"]

    try:
        import pandas as pd
        df = pd.DataFrame(inputs)
        out_df = predict_batch(
            df,
            classifier_pipeline=classifier,
            regressor_pipeline=regressor,
            return_proba=True,
            return_feature_importance=return_feature_importance,
        )
        # Convert DataFrame to list of dicts
        results = out_df.to_dict(orient="records")
        return {"success": True, "results": results}
    except Exception as exc:
        logger.exception("predict_batch_inputs failed: %s", exc)
        return {"success": False, "error": str(exc)}


# ---------------
# Flask app
# ---------------

def _json_route(f):
    """
    Decorator for routes that should return JSON and catch exceptions.
    """
    @wraps(f)
    def wrapper(*args, **kwargs):
        try:
            return jsonify(f(*args, **kwargs))
        except Exception as exc:
            logger.exception("Error in route %s: %s", f.__name__, exc)
            return jsonify({"success": False, "error": str(exc)}), 500
    return wrapper


def create_app(
    classifier_name: str = "good_investment_classifier",
    regressor_name: str = "future_price_regressor",
    prefer_registry: bool = True,
    enable_cors: bool = True,
) -> "Flask":
    """
    Create and return a Flask app wired to the inference pipeline.

    The app will load models at startup.
    """
    if not FLASK_AVAILABLE:
        raise RuntimeError("Flask is not available in this environment. Install Flask to use create_app().")

    app = Flask(__name__)
    if enable_cors:
        try:
            CORS(app)
        except Exception:
            logger.warning("flask_cors.CORS not available; continuing without CORS.")

    # Load models once at startup
    try:
        load_inference_models(
            classifier_name=classifier_name,
            regressor_name=regressor_name,
            prefer_registry=prefer_registry,
        )
    except Exception as exc:
        # Log but allow app to start; prediction endpoints will fail until models load properly.
        logger.exception("Failed to load models during app startup: %s", exc)

    @app.route("/health", methods=["GET"])
    @_json_route
    def health():
        """
        Basic health endpoint. Returns model load status.
        """
        loaded = {
            "classifier_loaded": _GLOBAL_MODELS["classifier"] is not None,
            "regressor_loaded": _GLOBAL_MODELS["regressor"] is not None,
            "classifier_source": _GLOBAL_MODELS.get("classifier_source"),
            "regressor_source": _GLOBAL_MODELS.get("regressor_source"),
        }
        return {"success": True, "status": "ok", "models": loaded}

    @app.route("/predict", methods=["POST"])
    @_json_route
    def predict_endpoint():
        """
        Single record prediction.

        Expects JSON body: either a single object (dict) or form data.
        Returns JSON result from predict_single_input.
        """
        if request.is_json:
            payload = request.get_json()
        else:
            # fallback to form
            payload = request.form.to_dict()

        if not payload:
            return {"success": False, "error": "Empty input payload"}, 400

        # payload should be a dict representing one record
        result = predict_single_input(payload, return_feature_importance=True)
        return result

    @app.route("/predict_batch", methods=["POST"])
    @_json_route
    def predict_batch_endpoint():
        """
        Batch prediction.

        Expects JSON array in request body: [ {record1}, {record2}, ... ]
        """
        if not request.is_json:
            return {"success": False, "error": "predict_batch expects JSON body"}, 400

        payload = request.get_json()
        if not isinstance(payload, list):
            return {"success": False, "error": "predict_batch expects a JSON array of records"}, 400

        result = predict_batch_inputs(payload, return_feature_importance=False)
        return result

    return app


# CLI runner for local quick testing
if __name__ == "__main__":
    logger.info("Starting inference_pipeline CLI runner...")

    # Try to load models
    try:
        load_inference_models()
    except Exception as exc:
        logger.exception("Model loading failed at CLI-run: %s", exc)

    # If Flask is available and user wants to run the server, start it.
    if FLASK_AVAILABLE:
        app = create_app(enable_cors=True)
        host = getattr(settings, "server", {}).get("host", "0.0.0.0")
        port = int(getattr(settings, "server", {}).get("port", 8000))
        debug_mode = bool(getattr(settings, "server", {}).get("debug", False))
        logger.info("Starting Flask inference server on %s:%s (debug=%s)", host, port, debug_mode)
        app.run(host=host, port=port, debug=debug_mode)
    else:
        # Provide a simple CLI demo of predict_single_input
        sample = {
            "City": "Mumbai",
            "Price_in_Lakhs": 120.0,
            "Size_in_SqFt": 1000,
            "BHK": 3,
            "Amenities": "Gym,Pool,Park",
            "Nearby_Schools": 4,
            "Nearby_Hospitals": 2,
            "Year_Built": 2015,
        }
        try:
            out = predict_single_input(sample)
            logger.info("CLI sample prediction result: %s", out)
            print(out)
        except Exception as exc:
            logger.exception("CLI prediction failed: %s", exc)
