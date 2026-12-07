"""Flask REST API backend for Water Quality Prediction and Analysis."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ml_utils import (
    FEATURE_COLUMNS,
    FEATURE_SPECS,
    TARGET_COLUMN,
    build_prediction_explanation,
    compute_dashboard_and_eda,
    load_dataset,
    load_evaluation_data,
    load_saved_model_bundle,
)

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIST) if FRONTEND_DIST.exists() else None,
    static_url_path="",
)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# Load model bundle and cached dataset/evaluation on startup (all computed from real data)
MODEL_BUNDLE = load_saved_model_bundle()
EVALUATION_DATA = load_evaluation_data()
EDA_DATA = compute_dashboard_and_eda()


@app.get("/api/health")
def health_check():
    """Return backend service and model readiness status."""
    return jsonify(
        {
            "status": "ok",
            "model_loaded": MODEL_BUNDLE is not None,
            "best_model": MODEL_BUNDLE["model_name"],
            "total_samples": EDA_DATA["overview"]["total_samples"],
        }
    )


@app.get("/api/dashboard")
def get_dashboard():
    """Return dataset overview, water quality statistics, and dashboard charts."""
    best_model_name = EVALUATION_DATA["best_model"]
    best_model_metrics = next(
        (m for m in EVALUATION_DATA["models"] if m["name"] == best_model_name),
        EVALUATION_DATA["models"][0],
    )

    feature_comparison = [
        {
            "feature": stat["feature"],
            "label": stat["label"],
            "unit": stat["unit"],
            "potable_mean": stat["potable_mean"],
            "non_potable_mean": stat["non_potable_mean"],
            "potable_median": stat["potable_median"],
            "non_potable_median": stat["non_potable_median"],
        }
        for stat in EDA_DATA["descriptive_stats"]
    ]

    return jsonify(
        {
            "overview": EDA_DATA["overview"],
            "feature_comparison": feature_comparison,
            "ph_distribution": EDA_DATA["feature_distributions"]["ph"],
            "solids_distribution": EDA_DATA["feature_distributions"]["Solids"],
            "best_model": {
                "name": best_model_name,
                "accuracy": best_model_metrics["accuracy"],
                "f1_score": best_model_metrics["f1_score"],
                "precision": best_model_metrics["precision"],
                "recall": best_model_metrics["recall"],
                "roc_auc": best_model_metrics["roc_auc"],
            },
            "feature_specs": FEATURE_SPECS,
        }
    )


@app.get("/api/analysis")
def get_analysis():
    """Return full exploratory data analysis computed from water_potability.csv."""
    return jsonify(EDA_DATA)


@app.get("/api/models")
def get_models():
    """Return real test-set evaluation metrics and confusion matrices for all 3 models."""
    return jsonify(EVALUATION_DATA)


@app.get("/api/samples")
def get_sample_presets():
    """Return real complete rows from water_potability.csv for quick form testing."""
    df = load_dataset().dropna(subset=FEATURE_COLUMNS)
    potable_row = df[df[TARGET_COLUMN] == 1].iloc[0]
    non_potable_row = df[df[TARGET_COLUMN] == 0].iloc[0]

    def format_row(row: pd.Series) -> dict[str, float]:
        return {col: round(float(row[col]), 3) for col in FEATURE_COLUMNS}

    return jsonify(
        {
            "potable_sample": {
                "title": "Dataset Potable Sample",
                "actual_label": "Potable (1)",
                "values": format_row(potable_row),
            },
            "non_potable_sample": {
                "title": "Dataset Non-Potable Sample",
                "actual_label": "Non-Potable (0)",
                "values": format_row(non_potable_row),
            },
            "median_baseline": {
                "title": "Training Set Median Baseline",
                "actual_label": "Reference Baseline",
                "values": EVALUATION_DATA["train_medians"],
            },
        }
    )


def _validate_prediction_payload(payload: Any) -> tuple[dict[str, float] | None, dict[str, str]]:
    """Validate all 9 water quality parameters against numeric & physical bounds."""
    if not isinstance(payload, dict):
        return None, {"_form": "Request body must be a JSON object."}

    errors: dict[str, str] = {}
    cleaned: dict[str, float] = {}

    for col in FEATURE_COLUMNS:
        spec = FEATURE_SPECS[col]
        raw_val = payload.get(col)

        if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
            errors[col] = f"{spec['label']} is required."
            continue

        try:
            num_val = float(raw_val)
        except (TypeError, ValueError):
            errors[col] = f"{spec['label']} must be a valid number."
            continue

        if not math.isfinite(num_val):
            errors[col] = f"{spec['label']} must be a finite number."
            continue

        if num_val < spec["min"] or num_val > spec["max"]:
            errors[col] = (
                f"{spec['label']} must be between {spec['min']} and {spec['max']} {spec['unit']}."
            )
            continue

        cleaned[col] = num_val

    if errors:
        return None, errors
    return cleaned, {}


@app.post("/api/predict")
def predict_water_quality():
    """Predict Potable (1) or Non-Potable (0) using the trained .pkl ML pipeline."""
    payload = request.get_json(silent=True)
    cleaned, errors = _validate_prediction_payload(payload)
    if errors or cleaned is None:
        return (
            jsonify(
                {
                    "error": "Validation failed. Please correct the highlighted parameters.",
                    "field_errors": errors,
                }
            ),
            400,
        )

    input_df = pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)
    pipeline = MODEL_BUNDLE["pipeline"]
    model_name = MODEL_BUNDLE["model_name"]

    pred_class = int(pipeline.predict(input_df)[0])
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(input_df)[0]
        non_potable_prob = float(probs[0])
        potable_prob = float(probs[1])
    else:
        potable_prob = 1.0 if pred_class == 1 else 0.0
        non_potable_prob = 1.0 - potable_prob

    explanation = build_prediction_explanation(
        sample_dict=cleaned,
        prediction=pred_class,
        potable_prob=potable_prob,
        non_potable_prob=non_potable_prob,
        model_name=model_name,
        class_medians=MODEL_BUNDLE["class_medians"],
    )

    return jsonify(
        {
            "prediction": pred_class,
            "label": "Potable" if pred_class == 1 else "Non-Potable",
            "potable_probability": round(potable_prob, 4),
            "non_potable_probability": round(non_potable_prob, 4),
            "model_used": model_name,
            "input_values": cleaned,
            "explanation": explanation,
        }
    )


@app.errorhandler(404)
def handle_404(err):
    """Serve SPA index.html for frontend routes or JSON 404 for unknown API paths."""
    if request.path.startswith("/api/"):
        return jsonify({"error": f"API endpoint '{request.path}' not found."}), 404
    if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
        return send_from_directory(str(FRONTEND_DIST), "index.html")
    return jsonify({"error": "Frontend build not found. Run React dev server or build frontend."}), 404


@app.get("/")
def serve_root():
    """Serve built React frontend if available, otherwise API status."""
    if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
        return send_from_directory(str(FRONTEND_DIST), "index.html")
    return jsonify(
        {
            "message": "Water Quality Prediction & Analysis Flask API is running.",
            "docs": [
                "/api/health",
                "/api/dashboard",
                "/api/analysis",
                "/api/models",
                "/api/samples",
                "/api/predict (POST)",
            ],
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
