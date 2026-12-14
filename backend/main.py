"""FastAPI backend serving OncoVigil RACE-XGB predictions, SHAP explanations, and artifacts."""

from __future__ import annotations

import json
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from backend.features import CANONICAL_FEATURES, FEATURE_SPEC_MAP, FEATURE_SPECS
from backend.race_xgb import explain_sample_shap, predict_lrc_proba

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
TRAINING_COMMAND = "npm run train  # or: .venv/bin/python -m backend.train"


class AppState:
    def __init__(self) -> None:
        self.model_ready: bool = False
        self.load_error: Optional[str] = None
        self.booster: Optional[xgb.Booster] = None
        self.bundle: Optional[Dict[str, Any]] = None
        self.metrics: Optional[Dict[str, Any]] = None
        self.dataset_insights: Optional[Dict[str, Any]] = None
        self.explainability: Optional[Dict[str, Any]] = None

    def load_artifacts(self) -> None:
        booster_path = ARTIFACTS_DIR / "race_xgb_booster.json"
        bundle_path = ARTIFACTS_DIR / "model_bundle.joblib"
        metrics_path = ARTIFACTS_DIR / "metrics_report.json"
        dataset_path = ARTIFACTS_DIR / "dataset_insights.json"
        explain_path = ARTIFACTS_DIR / "explainability.json"

        required = [booster_path, bundle_path, metrics_path, dataset_path, explain_path]
        missing = [p.name for p in required if not p.exists()]
        if missing:
            self.model_ready = False
            self.load_error = (
                f"Missing trained model artifacts: {', '.join(missing)}. "
                f"Run '{TRAINING_COMMAND}' to generate artifacts."
            )
            return

        try:
            booster = xgb.Booster()
            booster.load_model(str(booster_path))
            self.booster = booster
            self.bundle = joblib.load(bundle_path)
            with open(metrics_path, "r", encoding="utf-8") as f:
                self.metrics = json.load(f)
            with open(dataset_path, "r", encoding="utf-8") as f:
                self.dataset_insights = json.load(f)
            with open(explain_path, "r", encoding="utf-8") as f:
                self.explainability = json.load(f)
            self.model_ready = True
            self.load_error = None
        except Exception as exc:
            self.model_ready = False
            self.load_error = f"Failed to load artifacts: {exc}"


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.load_artifacts()
    yield


app = FastAPI(
    title="OncoVigil RACE-XGB API",
    description=(
        "Uncertainty-aware and explainable breast tumour classification API "
        "powered by RACE-XGB on the WDBC dataset. Experimental research use only."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class MeasurementInput(BaseModel):
    """Accepts either `{ "features": { ...30 features... } }` or direct 30-feature fields."""

    features: Optional[Dict[str, float]] = Field(default=None)

    radius_mean: Optional[float] = None
    texture_mean: Optional[float] = None
    perimeter_mean: Optional[float] = None
    area_mean: Optional[float] = None
    smoothness_mean: Optional[float] = None
    compactness_mean: Optional[float] = None
    concavity_mean: Optional[float] = None
    concave_points_mean: Optional[float] = None
    symmetry_mean: Optional[float] = None
    fractal_dimension_mean: Optional[float] = None

    radius_se: Optional[float] = None
    texture_se: Optional[float] = None
    perimeter_se: Optional[float] = None
    area_se: Optional[float] = None
    smoothness_se: Optional[float] = None
    compactness_se: Optional[float] = None
    concavity_se: Optional[float] = None
    concave_points_se: Optional[float] = None
    symmetry_se: Optional[float] = None
    fractal_dimension_se: Optional[float] = None

    radius_worst: Optional[float] = None
    texture_worst: Optional[float] = None
    perimeter_worst: Optional[float] = None
    area_worst: Optional[float] = None
    smoothness_worst: Optional[float] = None
    compactness_worst: Optional[float] = None
    concavity_worst: Optional[float] = None
    concave_points_worst: Optional[float] = None
    symmetry_worst: Optional[float] = None
    fractal_dimension_worst: Optional[float] = None

    @model_validator(mode="after")
    def validate_all_30_features(self) -> "MeasurementInput":
        raw_map: Dict[str, Any] = {}
        if self.features is not None:
            raw_map.update(self.features)
        for name in CANONICAL_FEATURES:
            val = getattr(self, name)
            if val is not None:
                raw_map[name] = val

        errors: List[str] = []
        validated: Dict[str, float] = {}
        for name in CANONICAL_FEATURES:
            if name not in raw_map or raw_map[name] is None:
                errors.append(f"Missing required feature '{name}'.")
                continue
            try:
                num = float(raw_map[name])
            except (TypeError, ValueError):
                errors.append(f"Feature '{name}' must be a valid number.")
                continue
            if not math.isfinite(num):
                errors.append(f"Feature '{name}' must be finite (no NaN/Inf).")
                continue
            spec = FEATURE_SPEC_MAP[name]
            if num < spec.min_valid or num > spec.max_valid:
                errors.append(
                    f"Feature '{name}'={num} is outside valid physiological bounds "
                    f"[{spec.min_valid}, {spec.max_valid}] {spec.unit}."
                )
                continue
            validated[name] = num

        if errors:
            raise ValueError(" | ".join(errors[:6]))

        self.features = validated
        return self


def require_ready() -> None:
    if not state.model_ready or state.booster is None or state.bundle is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Model artifacts not loaded",
                "message": state.load_error or "Model not ready.",
                "training_command": TRAINING_COMMAND,
            },
        )


def build_selected_vector(feature_dict: Dict[str, float]) -> np.ndarray:
    assert state.bundle is not None
    selected_indices: List[int] = state.bundle["selected_indices"]
    full_vec = np.array([feature_dict[name] for name in CANONICAL_FEATURES], dtype=float)
    return full_vec[selected_indices]


@app.get("/health")
def get_health() -> Dict[str, Any]:
    return {
        "status": "ok" if state.model_ready else "model_not_ready",
        "model_ready": state.model_ready,
        "model_version": state.bundle["model_version"] if state.bundle else None,
        "trained_at": state.bundle["trained_at"] if state.bundle else None,
        "selected_feature_count": (
            len(state.bundle["selected_features"]) if state.bundle else 0
        ),
        "total_feature_count": len(CANONICAL_FEATURES),
        "error": state.load_error,
        "training_command": None if state.model_ready else TRAINING_COMMAND,
        "disclaimer": (
            "Experimental research tool only. This application is not a medical "
            "diagnostic device. Results must not be used for clinical decisions."
        ),
    }


@app.get("/features")
def get_features() -> Dict[str, Any]:
    stats_lookup: Dict[str, Any] = {}
    selected_set = set()
    if state.dataset_insights:
        for st in state.dataset_insights.get("feature_stats", []):
            stats_lookup[st["name"]] = st["overall"]
        selected_set = set(state.dataset_insights.get("selected_features", []))

    items = []
    for idx, spec in enumerate(FEATURE_SPECS):
        items.append(
            {
                "index": idx,
                "name": spec.name,
                "label": spec.label,
                "group": spec.group,
                "unit": spec.unit,
                "description": spec.description,
                "min_valid": spec.min_valid,
                "max_valid": spec.max_valid,
                "selected_by_race_xgb": spec.name in selected_set,
                "dataset_stats": stats_lookup.get(spec.name),
            }
        )

    return {
        "count": len(items),
        "order": CANONICAL_FEATURES,
        "selected_features": list(selected_set),
        "features": items,
    }


@app.get("/metrics")
def get_metrics() -> Dict[str, Any]:
    require_ready()
    assert state.metrics is not None
    return {
        "model_version": state.metrics["model_version"],
        "trained_at": state.metrics["trained_at"],
        "evaluation_protocol": state.metrics["evaluation_protocol"],
        "recall_target": state.metrics["recall_target"],
        "alpha_benign": state.metrics["alpha_benign"],
        "alpha_malignant": state.metrics["alpha_malignant"],
        "random_seed": state.metrics["random_seed"],
        "final_pos_weight": state.metrics["final_pos_weight"],
        "best_hyperparameters": state.metrics["best_hyperparameters"],
        "conformal_quantiles": state.metrics["conformal_quantiles"],
        "race_xgb_summary": state.metrics["race_xgb_summary"],
        "race_xgb_selective": state.metrics["race_xgb_selective"],
        "selected_features": state.metrics["selected_features"],
    }


@app.get("/model/comparison")
def get_model_comparison() -> Dict[str, Any]:
    require_ready()
    assert state.metrics is not None
    return {
        "evaluation_protocol": state.metrics["evaluation_protocol"],
        "models": state.metrics["comparison"],
    }


@app.get("/model/training-history")
def get_training_history() -> Dict[str, Any]:
    require_ready()
    assert state.metrics is not None
    return {
        "model_version": state.metrics["model_version"],
        "recall_target": state.metrics["recall_target"],
        "final_pos_weight": state.metrics["final_pos_weight"],
        "history": state.metrics["training_history"],
    }


@app.get("/model/roc")
def get_model_roc() -> Dict[str, Any]:
    require_ready()
    assert state.metrics is not None
    return {
        "roc_curves": state.metrics["roc_curves"],
        "calibration_curves": state.metrics["calibration_curves"],
        "coverage_abstention_sweep": state.metrics["coverage_abstention_sweep"],
    }


@app.get("/model/confusion-matrix")
def get_confusion_matrix() -> Dict[str, Any]:
    require_ready()
    assert state.metrics is not None
    return {
        "race_xgb_binary": state.metrics["race_xgb_summary"]["confusion_matrix"],
        "race_xgb_3way": state.metrics["race_xgb_3way_confusion"],
        "models": [
            {"model": m["model"], "confusion_matrix": m["confusion_matrix"]}
            for m in state.metrics["comparison"]
        ],
    }


@app.get("/dataset")
def get_dataset() -> Dict[str, Any]:
    require_ready()
    assert state.dataset_insights is not None
    return {
        "summary": state.dataset_insights["summary"],
        "feature_stats": state.dataset_insights["feature_stats"],
        "selected_features": state.dataset_insights["selected_features"],
        "feature_selection_report": state.dataset_insights["feature_selection_report"],
        "sample_cases": state.dataset_insights["sample_cases"],
    }


@app.get("/dataset/distributions")
def get_dataset_distributions() -> Dict[str, Any]:
    require_ready()
    assert state.dataset_insights is not None
    return {
        "distributions": state.dataset_insights["distributions"],
        "selected_features": state.dataset_insights["selected_features"],
        "feature_selection_report": state.dataset_insights["feature_selection_report"],
    }


@app.get("/dataset/correlation")
def get_dataset_correlation() -> Dict[str, Any]:
    require_ready()
    assert state.dataset_insights is not None
    return state.dataset_insights["correlation"]


@app.get("/explain/global")
def get_explain_global() -> Dict[str, Any]:
    require_ready()
    assert state.explainability is not None
    return state.explainability


@app.post("/predict")
def post_predict(payload: MeasurementInput) -> Dict[str, Any]:
    require_ready()
    assert state.booster is not None and state.bundle is not None
    assert payload.features is not None

    x_sel = build_selected_vector(payload.features)
    p_mal = float(predict_lrc_proba(state.booster, x_sel.reshape(1, -1))[0])
    calibrator = state.bundle["calibrator"]
    conformal_res = calibrator.predict_one(p_mal)

    leaf_index = state.bundle["leaf_index"]
    similar_cases = leaf_index.query(state.booster, x_sel, top_k=5)
    shap_exp = explain_sample_shap(
        state.booster, x_sel, state.bundle["selected_features"]
    )

    return {
        "predicted_class": conformal_res["decision"],
        "malignant_probability": p_mal,
        "benign_probability": 1.0 - p_mal,
        "threshold": conformal_res["threshold"],
        "conformal_set": conformal_res["conformal_set"],
        "abstained": conformal_res["abstained"],
        "abstention_reason": conformal_res["abstention_reason"],
        "p_value_benign": conformal_res["p_value_benign"],
        "p_value_malignant": conformal_res["p_value_malignant"],
        "alpha_benign": conformal_res["alpha_benign"],
        "alpha_malignant": conformal_res["alpha_malignant"],
        "model_version": state.bundle["model_version"],
        "trained_at": state.bundle["trained_at"],
        "selected_features": state.bundle["selected_features"],
        "similar_cases": similar_cases,
        "shap": shap_exp,
        "disclaimer": (
            "Experimental research tool only. Not a medical diagnostic device. "
            "Results must not be used for clinical decisions."
        ),
    }


@app.post("/explain")
def post_explain(payload: MeasurementInput) -> Dict[str, Any]:
    require_ready()
    assert state.booster is not None and state.bundle is not None
    assert payload.features is not None

    x_sel = build_selected_vector(payload.features)
    p_mal = float(predict_lrc_proba(state.booster, x_sel.reshape(1, -1))[0])
    conformal_res = state.bundle["calibrator"].predict_one(p_mal)
    shap_exp = explain_sample_shap(
        state.booster, x_sel, state.bundle["selected_features"]
    )
    similar_cases = state.bundle["leaf_index"].query(state.booster, x_sel, top_k=5)

    return {
        "predicted_class": conformal_res["decision"],
        "malignant_probability": p_mal,
        "threshold": conformal_res["threshold"],
        "conformal_set": conformal_res["conformal_set"],
        "abstained": conformal_res["abstained"],
        "model_version": state.bundle["model_version"],
        "shap": shap_exp,
        "similar_cases": similar_cases,
    }
