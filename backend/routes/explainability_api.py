"""
Explainable AI (SHAP) API routes.

Strictly enforces model honesty:
- Injury Risk SHAP is unavailable because no injury prediction model is trained.
- Workload Forecasting SHAP serves real explanations computed from fitted models:
  1) Live shap.LinearExplainer on the fitted Ridge Regression workload model.
  2) Real precomputed SHAP feature importance and sample values from
     models/explainability/ for XGBoost, LSTM, Transformer, and Fusion.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
import shap

explainability_router = APIRouter(prefix="/api/explainability", tags=["Explainable AI"])

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
EXPLAIN_DIR = PROJECT_ROOT / "models" / "explainability"
RIDGE_DIR = PROJECT_ROOT / "ml" / "models" / "workload_regression"
RIDGE_MODEL_PATH = RIDGE_DIR / "best_model.joblib"
RIDGE_DATA_PATH = RIDGE_DIR / "quality_filtered_workload_dataset.csv"
RIDGE_META_PATH = RIDGE_DIR / "model_metadata.json"
ALIGNED_COMP_PATH = PROJECT_ROOT / "models" / "results" / "aligned_model_comparison.csv"
FUSION_METRICS_PATH = PROJECT_ROOT / "models" / "fusion" / "results" / "metrics.json"
SHAP_SUMMARY_PATH = EXPLAIN_DIR / "shap_run_summary.json"

_RIDGE_CACHE: dict[str, Any] = {}


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _get_ridge_explainer_bundle() -> dict[str, Any]:
    if _RIDGE_CACHE.get("ready"):
        return _RIDGE_CACHE

    if not RIDGE_MODEL_PATH.exists() or not RIDGE_DATA_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Fitted Ridge workload model or dataset not found",
        )

    pipeline = joblib.load(RIDGE_MODEL_PATH)
    meta = _load_json(RIDGE_META_PATH)
    features: list[str] = meta.get("features", [])
    df = pd.read_csv(RIDGE_DATA_PATH)
    df["date"] = df["date"].astype(str)

    if not features:
        raise HTTPException(status_code=500, detail="Model metadata missing feature list")

    imputer = pipeline.named_steps["imputer"]
    linear_model = pipeline.named_steps["model"]

    X_all = imputer.transform(df[features])
    # Use a deterministic subsample for background distribution
    bg_idx = np.linspace(0, len(X_all) - 1, min(150, len(X_all)), dtype=int)
    background = X_all[bg_idx]
    explainer = shap.LinearExplainer(linear_model, background)

    eval_idx = np.linspace(0, len(X_all) - 1, min(200, len(X_all)), dtype=int)
    shap_vals = explainer.shap_values(X_all[eval_idx])
    mean_abs = np.mean(np.abs(shap_vals), axis=0)

    importance_df = (
        pd.DataFrame({"feature": features, "mean_absolute_shap": mean_abs})
        .sort_values("mean_absolute_shap", ascending=False)
        .reset_index(drop=True)
    )

    _RIDGE_CACHE.update(
        {
            "ready": True,
            "pipeline": pipeline,
            "imputer": imputer,
            "explainer": explainer,
            "features": features,
            "meta": meta,
            "df": df,
            "importance": importance_df.to_dict(orient="records"),
        }
    )
    return _RIDGE_CACHE


@explainability_router.get("/status")
def explainability_status():
    ridge_meta = _load_json(RIDGE_META_PATH)
    fusion_metrics = _load_json(FUSION_METRICS_PATH)
    shap_summary = _load_json(SHAP_SUMMARY_PATH)

    aligned_metrics: dict[str, dict[str, float]] = {}
    if ALIGNED_COMP_PATH.exists():
        comp_df = pd.read_csv(ALIGNED_COMP_PATH)
        for _, row in comp_df.iterrows():
            aligned_metrics[str(row["Model"])] = {
                "MAE": round(float(row["MAE"]), 2),
                "RMSE": round(float(row["RMSE"]), 2),
                "R2": round(float(row["R2"]), 4),
            }

    models = [
        {
            "key": "ridge",
            "name": "Ridge Regression (Live SHAP)",
            "task": "Next-day distance workload forecasting (NOT injury prediction)",
            "shap_method": "Live shap.LinearExplainer",
            "available": RIDGE_MODEL_PATH.exists() and RIDGE_DATA_PATH.exists(),
            "metrics": {
                k: round(float(v), 4) if isinstance(v, float) else v
                for k, v in ridge_meta.get("test_metrics", {}).items()
                if k in {"MAE", "RMSE", "R2", "test_samples"}
            },
        },
        {
            "key": "xgboost",
            "name": "XGBoost Workload Model",
            "task": "Next-day distance workload forecasting (NOT injury prediction)",
            "shap_method": "TreeSHAP (precomputed from fitted model)",
            "available": (EXPLAIN_DIR / "xgboost_feature_importance.csv").exists(),
            "metrics": aligned_metrics.get("XGBoost", {}),
        },
        {
            "key": "transformer",
            "name": "Temporal Transformer Workload Model",
            "task": "Next-day distance workload forecasting (NOT injury prediction)",
            "shap_method": "Gradient/Kernel SHAP across 7-day sequence",
            "available": (EXPLAIN_DIR / "transformer_aggregated_feature_importance.csv").exists(),
            "metrics": aligned_metrics.get("Transformer", {}),
        },
        {
            "key": "lstm",
            "name": "LSTM Sequence Workload Model",
            "task": "Next-day distance workload forecasting (NOT injury prediction)",
            "shap_method": "Gradient/Kernel SHAP across 7-day sequence",
            "available": (EXPLAIN_DIR / "lstm_aggregated_feature_importance.csv").exists(),
            "metrics": aligned_metrics.get("LSTM", {}),
        },
        {
            "key": "fusion",
            "name": "Multimodal Late Fusion",
            "task": "Next-day distance workload forecasting (NOT injury prediction)",
            "shap_method": shap_summary.get("fusion", {}).get("method", "Kernel SHAP"),
            "available": (EXPLAIN_DIR / "fusion_feature_importance.csv").exists(),
            "metrics": {
                k: round(float(v), 4)
                for k, v in fusion_metrics.get("results", {}).get("Fusion", {}).items()
            },
        },
    ]

    return {
        "injury_risk_shap": {
            "available": False,
            "status": "NOT TRAINED",
            "message": (
                "Injury-risk SHAP explanations are not available because no injury-prediction "
                "model has been trained on validated aligned injury labels."
            ),
        },
        "workload_forecasting_shap": {
            "available": True,
            "disclaimer": (
                "Explanations below come from real fitted next-day workload forecasting models "
                "(predicting next-day total distance), NOT injury prediction or clinical causation."
            ),
            "models": models,
        },
    }


@explainability_router.get("/shap")
def get_shap_explanations(
    model: str = Query(default="ridge", pattern="^(ridge|xgboost|lstm|transformer|fusion)$"),
):
    if model == "ridge":
        bundle = _get_ridge_explainer_bundle()
        df = bundle["df"]
        sample_options = (
            df[["player_name", "date", "total_distance_m"]]
            .sort_values(["date", "player_name"], ascending=[False, True])
            .head(60)
            .to_dict(orient="records")
        )
        return {
            "model": "ridge",
            "model_label": "Ridge Regression (Live SHAP)",
            "task": "Next-day total distance forecasting (NOT injury prediction)",
            "shap_method": "Live shap.LinearExplainer on fitted scikit-learn pipeline",
            "metrics": bundle["meta"].get("test_metrics", {}),
            "feature_importance": bundle["importance"],
            "sample_records": sample_options,
        }

    file_map = {
        "xgboost": (
            EXPLAIN_DIR / "xgboost_feature_importance.csv",
            "XGBoost Workload Model",
            "TreeSHAP (fitted XGBoost regressor)",
        ),
        "lstm": (
            EXPLAIN_DIR / "lstm_aggregated_feature_importance.csv",
            "LSTM Sequence Workload Model",
            "SHAP aggregated across 7-day lookback",
        ),
        "transformer": (
            EXPLAIN_DIR / "transformer_aggregated_feature_importance.csv",
            "Temporal Transformer Workload Model",
            "SHAP aggregated across 7-day lookback",
        ),
        "fusion": (
            EXPLAIN_DIR / "fusion_feature_importance.csv",
            "Multimodal Late Fusion Model",
            "Kernel SHAP over base model predictions",
        ),
    }

    csv_path, label, method = file_map[model]
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail=f"SHAP file not found for model '{model}'")

    imp_df = pd.read_csv(csv_path)
    value_col = [c for c in imp_df.columns if c != "feature"][0]
    items = [
        {
            "feature": str(row["feature"]),
            "mean_absolute_shap": round(float(row[value_col]), 4),
        }
        for _, row in imp_df.sort_values(value_col, ascending=False).iterrows()
    ]

    return {
        "model": model,
        "model_label": label,
        "task": "Next-day total distance forecasting (NOT injury prediction)",
        "shap_method": method,
        "feature_importance": items,
        "sample_records": [],
    }


class ShapExplainRequest(BaseModel):
    player_name: str = Field(min_length=1)
    date: Optional[str] = None


@explainability_router.post("/shap/compute")
def compute_live_ridge_shap(payload: ShapExplainRequest):
    """
    Compute live per-feature SHAP contributions for a real player-day observation
    using the fitted Ridge Regression workload forecasting model.
    """
    bundle = _get_ridge_explainer_bundle()
    df: pd.DataFrame = bundle["df"]
    features: list[str] = bundle["features"]

    sub = df[df["player_name"] == payload.player_name]
    if sub.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No quality-filtered workload record found for player '{payload.player_name}'",
        )

    if payload.date:
        sub_date = sub[sub["date"] == payload.date]
        if sub_date.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No record found for {payload.player_name} on {payload.date}",
            )
        row = sub_date.iloc[0]
    else:
        row = sub.sort_values("date").iloc[-1]

    X_row = bundle["imputer"].transform(pd.DataFrame([row[features]]))
    predicted_next_day = float(bundle["pipeline"].named_steps["model"].predict(X_row)[0])
    shap_row = bundle["explainer"].shap_values(X_row)[0]
    expected_value = float(np.asarray(bundle["explainer"].expected_value).reshape(-1)[0])

    contributions = []
    for feat, val, sv in zip(features, row[features].tolist(), shap_row.tolist()):
        contributions.append(
            {
                "feature": feat,
                "feature_value": None if pd.isna(val) else round(float(val), 3),
                "shap_value": round(float(sv), 2),
                "abs_shap": round(abs(float(sv)), 2),
            }
        )
    contributions.sort(key=lambda c: c["abs_shap"], reverse=True)

    return {
        "model": "ridge",
        "model_label": "Ridge Regression (Live shap.LinearExplainer)",
        "task": "Next-day total distance forecasting (NOT injury prediction)",
        "player_name": str(row["player_name"]),
        "date": str(row["date"]),
        "base_value_distance_m": round(expected_value, 1),
        "predicted_next_day_distance_m": round(predicted_next_day, 1),
        "actual_next_day_distance_m": round(float(row["target_next_day_distance_m"]), 1)
        if "target_next_day_distance_m" in row and pd.notna(row["target_next_day_distance_m"])
        else None,
        "contributions": contributions,
        "disclaimer": (
            "Live SHAP values explain how the fitted Ridge Regression model forecasts next-day "
            "GPS distance from prior workload features. Not an injury prediction."
        ),
    }
