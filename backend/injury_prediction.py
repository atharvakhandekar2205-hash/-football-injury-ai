from pathlib import Path
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

router = APIRouter(prefix="/api/injury", tags=["synthetic injury research"])
DATA_PATH = Path(__file__).parent / "data" / "footballai_synthetic_player_week.csv"
FEATURES = ["age", "height_cm", "weight_kg", "position", "prior_injury_history", "minutes_played", "total_distance_km", "high_speed_running_km", "sprint_distance_km", "acceleration_count", "deceleration_count", "session_rpe_mean", "training_load_au", "acute_chronic_load_ratio", "resting_hr_bpm", "hrv_ms", "sleep_hours_mean", "wellness_score", "days_between_matches", "gps_quality_fraction", "heart_rate_coverage_fraction"]
CATEGORICAL = ["position"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]

class PredictionInput(BaseModel):
    age: int = Field(ge=16, le=50)
    height_cm: float = Field(ge=140, le=220)
    weight_kg: float = Field(ge=40, le=150)
    position: str = "MF"
    prior_injury_history: int = Field(ge=0, le=1)
    minutes_played: float = Field(ge=0, le=600)
    total_distance_km: float = Field(ge=0, le=80)
    high_speed_running_km: float = Field(ge=0, le=20)
    sprint_distance_km: float = Field(ge=0, le=10)
    acceleration_count: int = Field(ge=0, le=500)
    deceleration_count: int = Field(ge=0, le=500)
    session_rpe_mean: float = Field(ge=1, le=10)
    training_load_au: float = Field(ge=0, le=2000)
    acute_chronic_load_ratio: float = Field(ge=0, le=5)
    resting_hr_bpm: float = Field(ge=30, le=120)
    hrv_ms: float = Field(ge=5, le=200)
    sleep_hours_mean: float = Field(ge=0, le=16)
    wellness_score: float = Field(ge=0, le=10)
    days_between_matches: int = Field(ge=0, le=14)
    gps_quality_fraction: float = Field(ge=0, le=1)
    heart_rate_coverage_fraction: float = Field(ge=0, le=1)

def train_model():
    if not DATA_PATH.exists():
        raise RuntimeError(f"Synthetic dataset missing: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    X, y, groups = df[FEATURES], df["injury_next_7d"].astype(int), df["player_id"]
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(split.split(X, y, groups))
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])
    model = Pipeline([("prep", prep), ("classifier", RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", random_state=42, n_jobs=-1))])
    model.fit(X.iloc[train_idx], y.iloc[train_idx], classifier__sample_weight=compute_sample_weight("balanced", y.iloc[train_idx]))
    probs = model.predict_proba(X.iloc[test_idx])[:, 1]
    pred = (probs >= 0.5).astype(int)
    metrics = {"test_players": int(groups.iloc[test_idx].nunique()), "test_rows": int(len(test_idx)), "positive_prevalence": round(float(y.iloc[test_idx].mean()), 4), "auroc": round(float(roc_auc_score(y.iloc[test_idx], probs)), 4), "auprc": round(float(average_precision_score(y.iloc[test_idx], probs)), 4), "accuracy": round(float(accuracy_score(y.iloc[test_idx], pred)), 4), "f1_at_0_5": round(float(f1_score(y.iloc[test_idx], pred, zero_division=0)), 4), "split": "player-grouped holdout (75/25)", "label_source": "synthetic_simulated"}
    examples = df.iloc[test_idx].copy()
    examples["risk_probability"] = probs
    examples["risk_category"] = pd.cut(probs, bins=[-0.001, 0.10, 0.25, 1.0], labels=["Low", "Moderate", "High"]).astype(str)
    return model, metrics, examples.sort_values("risk_probability", ascending=False)

try:
    MODEL, METRICS, EXAMPLES = train_model()
    MODEL_ERROR = None
except Exception as exc:
    MODEL, METRICS, EXAMPLES, MODEL_ERROR = None, {}, None, str(exc)

@router.get("/status")
def status():
    return {"available": MODEL is not None, "model": "Random Forest baseline", "dataset": "Synthetic FOOTBALLAI player-week dataset", "metrics": METRICS, "warning": "Synthetic research prototype only; not clinically validated.", "error": MODEL_ERROR}

@router.get("/demo")
def demo():
    if MODEL is None:
        raise HTTPException(status_code=503, detail=MODEL_ERROR or "Model unavailable")
    cols = ["player_id", "week_start", "position", "acute_chronic_load_ratio", "hrv_ms", "sleep_hours_mean", "prior_injury_history", "risk_probability", "risk_category"]
    records = EXAMPLES[cols].head(20).copy()
    records["risk_probability"] = records["risk_probability"].round(4)
    return {"metrics": METRICS, "records": records.to_dict(orient="records"), "label_source": "synthetic_simulated"}

@router.post("/predict")
def predict(payload: PredictionInput):
    if MODEL is None:
        raise HTTPException(status_code=503, detail=MODEL_ERROR or "Model unavailable")
    row = pd.DataFrame([payload.model_dump()])[FEATURES]
    probability = float(MODEL.predict_proba(row)[0, 1])
    category = "High" if probability >= 0.25 else "Moderate" if probability >= 0.10 else "Low"
    return {"risk_probability": round(probability, 4), "risk_percent": round(probability * 100, 2), "risk_category": category, "model": "Random Forest baseline", "label_source": "synthetic_simulated", "warning": "Research demonstration only; not a medical diagnosis or validated player-risk estimate."}
