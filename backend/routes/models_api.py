"""
Machine Learning Model Performance & Next-Day Workload Forecasting API routes.

Reports actual evaluated metrics for XGBoost, LSTM, Transformer, Ridge Regression,
and Multimodal Fusion on next-day workload forecasting, verifies checkpoint
presence/runtime compatibility, and strictly separates workload forecasting from
injury classification (which remains NOT TRAINED).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
import joblib
import pandas as pd
from pydantic import BaseModel, Field

models_router = APIRouter(prefix="/api/capstone/models", tags=["Model Performance"])

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent

RIDGE_DIR = PROJECT_ROOT / "ml" / "models" / "workload_regression"
MODELS_DIR = PROJECT_ROOT / "models"
PHASE1_DIR = MODELS_DIR / "fusion" / "results" / "phase1_final"
ALIGNED_COMP_CSV = MODELS_DIR / "results" / "aligned_model_comparison.csv"
FAIR_COMP_CSV = PHASE1_DIR / "fair_model_comparison.csv"
ABLATION_CSV = PHASE1_DIR / "modality_ablation_results.csv"
RIDGE_TEST_COMP_CSV = RIDGE_DIR / "final_test_comparison.csv"
RIDGE_VAL_COMP_CSV = RIDGE_DIR / "validation_model_comparison.csv"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _load_csv_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        df = pd.read_csv(path)
        records = []
        for row in df.to_dict(orient="records"):
            cleaned = {}
            for k, v in row.items():
                cleaned[k] = round(float(v), 4) if isinstance(v, float) else v
            records.append(cleaned)
        return records
    except Exception:
        return []


def _check_runtime_load(path: Path) -> dict[str, Any]:
    exists = path.exists()
    if not exists:
        return {"exists": False, "loadable_in_backend_venv": False, "detail": "Artifact missing"}

    suffix = path.suffix.lower()
    if suffix == ".joblib":
        try:
            obj = joblib.load(path)
            return {
                "exists": True,
                "loadable_in_backend_venv": True,
                "artifact_type": type(obj).__name__,
                "detail": "Loaded successfully",
            }
        except Exception as exc:
            return {
                "exists": True,
                "loadable_in_backend_venv": False,
                "detail": f"Requires additional runtime package ({exc})",
            }

    if suffix == ".pth":
        try:
            import torch  # noqa: F401

            return {
                "exists": True,
                "loadable_in_backend_venv": True,
                "artifact_type": "PyTorch checkpoint",
                "detail": "PyTorch available",
            }
        except Exception:
            return {
                "exists": True,
                "loadable_in_backend_venv": False,
                "artifact_type": "PyTorch checkpoint",
                "detail": "Artifact exists; PyTorch is installed in video-processing/venv, not backend/venv",
            }

    return {"exists": True, "loadable_in_backend_venv": False, "detail": "Unknown artifact type"}


@models_router.get("/performance")
def get_model_performance():
    ridge_meta = _load_json(RIDGE_DIR / "model_metadata.json")
    xgb_metrics = _load_json(MODELS_DIR / "xgboost" / "metrics.json")
    lstm_metrics = _load_json(MODELS_DIR / "results" / "lstm" / "metrics.json")
    tf_metrics = _load_json(MODELS_DIR / "results" / "transformer" / "metrics.json")
    fusion_metrics = _load_json(MODELS_DIR / "fusion" / "results" / "metrics.json")
    ridge_fusion_metrics = _load_json(MODELS_DIR / "fusion" / "results" / "ridge" / "metrics.json")

    artifacts = [
        {
            "key": "ridge_regression",
            "name": "Ridge Regression (Tabular Workload)",
            "path": "ml/models/workload_regression/best_model.joblib",
            "task": "Next-day total distance forecasting",
            "test_samples": ridge_meta.get("test_samples", 123),
            "test_metrics": {
                k: round(float(v), 4) if isinstance(v, float) else v
                for k, v in ridge_meta.get("test_metrics", {}).items()
                if k in {"MAE", "RMSE", "R2"}
            },
            **_check_runtime_load(RIDGE_DIR / "best_model.joblib"),
        },
        {
            "key": "ridge_fusion",
            "name": "Ridge Stacking Fusion",
            "path": "models/fusion/results/ridge/ridge_fusion_model.joblib",
            "task": "Next-day workload late fusion (LSTM + Transformer + XGBoost)",
            "test_samples": ridge_fusion_metrics.get("test_observations", 23),
            "test_metrics": {
                k: round(float(v), 4)
                for k, v in ridge_fusion_metrics.get("results", {}).get("Ridge Fusion", {}).items()
            },
            **_check_runtime_load(MODELS_DIR / "fusion" / "results" / "ridge" / "ridge_fusion_model.joblib"),
        },
        {
            "key": "transformer",
            "name": "Temporal Transformer",
            "path": "models/results/transformer/best_transformer_model.pth",
            "task": "7-day sequence next-day workload forecasting",
            "test_samples": 123,
            "test_metrics": {
                k: round(float(v), 4)
                for k, v in tf_metrics.get("results", {}).get("test", {}).items()
                if k in {"MAE", "RMSE", "R2"}
            },
            **_check_runtime_load(MODELS_DIR / "results" / "transformer" / "best_transformer_model.pth"),
        },
        {
            "key": "lstm",
            "name": "LSTM Sequence Model",
            "path": "models/results/lstm/best_lstm_model.pth",
            "task": "7-day sequence next-day workload forecasting",
            "test_samples": 123,
            "test_metrics": {
                k: round(float(v), 4)
                for k, v in lstm_metrics.get("results", {}).get("test", {}).items()
                if k in {"MAE", "RMSE", "R2"}
            },
            **_check_runtime_load(MODELS_DIR / "results" / "lstm" / "best_lstm_model.pth"),
        },
        {
            "key": "xgboost",
            "name": "XGBoost Regressor",
            "path": "models/xgboost/xgboost_model.joblib",
            "task": "Tabular 25-feature next-day workload forecasting",
            "test_samples": xgb_metrics.get("test_samples", 123),
            "test_metrics": {
                k: round(float(v), 4)
                for k, v in xgb_metrics.get("xgboost_test", {}).items()
            },
            **_check_runtime_load(MODELS_DIR / "xgboost" / "xgboost_model.joblib"),
        },
        {
            "key": "neural_fusion",
            "name": "Neural Multimodal Late Fusion",
            "path": "models/fusion/results/best_fusion_model.pth",
            "task": "Late fusion over LSTM + Transformer + XGBoost",
            "test_samples": fusion_metrics.get("fusion_holdout_observations", 23),
            "test_metrics": {
                k: round(float(v), 4)
                for k, v in fusion_metrics.get("results", {}).get("Fusion", {}).items()
            },
            **_check_runtime_load(MODELS_DIR / "fusion" / "results" / "best_fusion_model.pth"),
        },
    ]

    return {
        "injury_classifier": {
            "status": "NOT TRAINED",
            "model_trained": False,
            "accuracy": None,
            "probability_calibration": "Not applicable — no validated injury labels aligned with GPS window",
            "risk_classification": "Disabled until validated injury training completes",
        },
        "workload_forecasting": {
            "task": "Next-day GPS total distance forecasting (meters)",
            "not_an_injury_model": True,
            "aligned_123_comparison": _load_csv_records(ALIGNED_COMP_CSV),
            "fair_23_fusion_comparison": _load_csv_records(FAIR_COMP_CSV),
            "modality_ablation_123": _load_csv_records(ABLATION_CSV),
            "tabular_test_comparison": _load_csv_records(RIDGE_TEST_COMP_CSV),
            "tabular_validation_comparison": _load_csv_records(RIDGE_VAL_COMP_CSV),
            "artifacts": artifacts,
        },
        "disclaimer": (
            "All evaluated metrics (MAE, RMSE, R2) are from real held-out test evaluations "
            "for next-day GPS workload forecasting. No injury classification accuracy is claimed."
        ),
    }


class WorkloadForecastRequest(BaseModel):
    player_name: str = Field(min_length=1)
    date: Optional[str] = None


@models_router.post("/workload/predict")
def predict_next_day_workload(payload: WorkloadForecastRequest):
    """
    Run real next-day GPS distance inference using the fitted Ridge Regression pipeline
    on an actual player-day feature vector from quality_filtered_workload_dataset.csv.
    Does NOT predict injury risk.
    """
    model_path = RIDGE_DIR / "best_model.joblib"
    data_path = RIDGE_DIR / "quality_filtered_workload_dataset.csv"
    meta = _load_json(RIDGE_DIR / "model_metadata.json")
    features: list[str] = meta.get("features", [])

    if not model_path.exists() or not data_path.exists() or not features:
        raise HTTPException(status_code=503, detail="Fitted Ridge workload model artifacts unavailable")

    pipeline = joblib.load(model_path)
    df = pd.read_csv(data_path)
    df["date"] = df["date"].astype(str)

    sub = df[df["player_name"] == payload.player_name]
    if sub.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No quality-filtered workload records for player '{payload.player_name}'",
        )

    if payload.date:
        sub_d = sub[sub["date"] == payload.date]
        if sub_d.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No record found for {payload.player_name} on {payload.date}",
            )
        row = sub_d.iloc[0]
    else:
        row = sub.sort_values("date").iloc[-1]

    X = pd.DataFrame([row[features]])
    pred = float(pipeline.predict(X)[0])
    actual = (
        float(row["target_next_day_distance_m"])
        if "target_next_day_distance_m" in row and pd.notna(row["target_next_day_distance_m"])
        else None
    )

    return {
        "model": "Ridge Regression (best_model.joblib)",
        "task": "Next-day GPS total distance forecasting (NOT injury prediction)",
        "player_name": str(row["player_name"]),
        "input_date": str(row["date"]),
        "current_day_distance_m": round(float(row["total_distance_m"]), 1),
        "predicted_next_day_distance_m": round(pred, 1),
        "actual_next_day_distance_m": round(actual, 1) if actual is not None else None,
        "absolute_error_m": round(abs(pred - actual), 1) if actual is not None else None,
        "disclaimer": "Workload distance forecast only — not an injury probability.",
    }
