import json
import warnings
import sys
import os
from pathlib import Path

# Ensure project root is available for package imports
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import joblib
import numpy as np
import pandas as pd
import shap
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.lstm.dataset import prepare_data
from models.lstm.model import WorkloadLSTM
from models.transformer.model import WorkloadTransformer
from models.fusion.model import MultimodalFusion

warnings.filterwarnings("ignore")

ROOT = Path(".")
OUT = ROOT / "models/explainability"
OUT.mkdir(parents=True, exist_ok=True)

DATA = ROOT / "datasets_80GB/FINAL_MODEL_PREPARATION/final_gps_workload_with_target.csv"
DEVICE = torch.device("cpu")

SEQUENCE_LENGTH = 7
SEQUENCE_FEATURES = [
    "total_distance_m",
    "high_speed_distance_m",
    "sprint_distance_m",
    "player_load",
    "mean_heart_rate",
    "mean_acceleration",
    "mean_gyro",
    "sessions",
    "observations",
    "gps_dropouts",
    "suspicious_acceleration",
    "recording_days_7d",
    "recording_days_28d",
]

MAX_EXPLAIN = 20
MAX_BACKGROUND = 15

print("\n======================================")
print(" FOOTBALLAI — FOUR-MODEL SHAP ANALYSIS")
print("======================================")
print("SHAP version:", shap.__version__)
print("Device:", DEVICE)

def save_summary(name, values, feature_names):
    values = np.asarray(values)
    if values.ndim == 3:
        values = values.reshape(values.shape[0], -1)

    importance = np.mean(np.abs(values), axis=0)
    result = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap": importance
    }).sort_values("mean_absolute_shap", ascending=False)

    result.to_csv(OUT / f"{name}_feature_importance.csv", index=False)

    plt.figure(figsize=(11, 8))
    top = result.head(20).sort_values("mean_absolute_shap")
    plt.barh(top["feature"], top["mean_absolute_shap"])
    plt.xlabel("Mean absolute SHAP value")
    plt.title(f"{name.upper()} — SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(OUT / f"{name}_shap_importance.png", dpi=200)
    plt.close()

    pd.DataFrame(values, columns=feature_names).to_csv(
        OUT / f"{name}_shap_values.csv", index=False
    )

    print(f"Saved {name} SHAP outputs.")

# ==========================================================
# 1. XGBOOST — TREE SHAP
# ==========================================================

print("\n[1/4] XGBOOST")

xgb_dir = ROOT / "models/xgboost"
xgb_pipeline = joblib.load(xgb_dir / "xgboost_model.joblib")

with open(xgb_dir / "metrics.json") as f:
    xgb_metrics = json.load(f)

xgb_features = xgb_metrics["features"]
raw = pd.read_csv(DATA)

if "dataset_split" not in raw.columns:
    raise ValueError("dataset_split column missing from model dataset.")

train_df = raw[raw["dataset_split"].astype(str).str.lower() == "train"]
test_df = raw[raw["dataset_split"].astype(str).str.lower() == "test"]

if len(train_df) == 0 or len(test_df) == 0:
    raise ValueError("Could not identify XGBoost train/test rows.")

imputer = xgb_pipeline.named_steps["imputer"]
xgb_model = xgb_pipeline.named_steps["regressor"]

X_train = imputer.transform(train_df[xgb_features])
X_test = imputer.transform(test_df[xgb_features])

rng = np.random.default_rng(42)
background_idx = rng.choice(
    len(X_train), min(100, len(X_train)), replace=False
)
explain_idx = rng.choice(
    len(X_test), min(100, len(X_test)), replace=False
)

explainer = shap.TreeExplainer(xgb_model)
xgb_shap = explainer.shap_values(X_test[explain_idx])

save_summary("xgboost", xgb_shap, xgb_features)

# ==========================================================
# 2 & 3. LSTM AND TRANSFORMER — PERMUTATION SHAP
# ==========================================================

print("\nPreparing sequence data for LSTM and Transformer...")

sequences, imputer, scaler, y_scaler = prepare_data(
    str(DATA), SEQUENCE_LENGTH
)

def explain_sequence_model(model_name, model, checkpoint):
    print(f"\nExplaining {model_name.upper()}...")

    model.load_state_dict(
        torch.load(checkpoint, map_location=DEVICE, weights_only=True)
    )
    model.to(DEVICE)
    model.eval()

    X_train = np.asarray(sequences["train"]["X"], dtype=np.float32)
    X_test = np.asarray(sequences["test"]["X"], dtype=np.float32)

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError(f"No train/test sequences for {model_name}")

    rng = np.random.default_rng(42)
    bg_idx = rng.choice(
        len(X_train), min(MAX_BACKGROUND, len(X_train)), replace=False
    )
    test_idx = rng.choice(
        len(X_test), min(MAX_EXPLAIN, len(X_test)), replace=False
    )

    background = X_train[bg_idx].reshape(len(bg_idx), -1)
    samples = X_test[test_idx].reshape(len(test_idx), -1)

    def predict_fn(flat):
        flat = np.asarray(flat, dtype=np.float32)
        if flat.ndim == 1:
            flat = flat.reshape(1, -1)

        shaped = flat.reshape(-1, SEQUENCE_LENGTH, len(SEQUENCE_FEATURES))
        tensor = torch.tensor(shaped, dtype=torch.float32, device=DEVICE)

        with torch.no_grad():
            pred = model(tensor).cpu().numpy().reshape(-1, 1)

        return y_scaler.inverse_transform(pred).ravel()

    feature_names = [
        f"day_{day + 1}_{feature}"
        for day in range(SEQUENCE_LENGTH)
        for feature in SEQUENCE_FEATURES
    ]

    masker = shap.maskers.Independent(background)
    explainer = shap.Explainer(
        predict_fn,
        masker,
        algorithm="permutation",
        feature_names=feature_names
    )

    # 2 * number_of_input_features + 1 evaluations per sample.
    max_evals = 2 * samples.shape[1] + 1
    explanation = explainer(samples, max_evals=max_evals)

    values = np.asarray(explanation.values)
    save_summary(model_name, values, feature_names)

    # Also aggregate explanations across all seven sequence days.
    matrix = values.reshape(
        values.shape[0], SEQUENCE_LENGTH, len(SEQUENCE_FEATURES)
    )
    aggregate = np.mean(np.abs(matrix), axis=(0, 1))

    pd.DataFrame({
        "feature": SEQUENCE_FEATURES,
        "mean_absolute_shap_across_7_days": aggregate
    }).sort_values(
        "mean_absolute_shap_across_7_days", ascending=False
    ).to_csv(
        OUT / f"{model_name}_aggregated_feature_importance.csv",
        index=False
    )

    print(f"Completed {model_name.upper()}.")

lstm = WorkloadLSTM(
    input_size=13,
    hidden_size=64,
    num_layers=2,
    dropout=0.2
)

explain_sequence_model(
    "lstm",
    lstm,
    ROOT / "models/results/lstm/best_lstm_model.pth"
)

transformer = WorkloadTransformer(
    input_size=13,
    sequence_length=7,
    d_model=64,
    nhead=4,
    num_layers=2,
    dim_feedforward=128,
    dropout=0.2
)

explain_sequence_model(
    "transformer",
    transformer,
    ROOT / "models/results/transformer/best_transformer_model.pth"
)

# ==========================================================
# 4. FUSION — MODEL-PREDICTION CONTRIBUTIONS
# ==========================================================

print("\n[4/4] FUSION")

fusion_dir = ROOT / "models/fusion/results"

with open(fusion_dir / "metrics.json") as f:
    fusion_metrics = json.load(f)

# Locate the aligned prediction dataset used by Fusion.
fusion_features = fusion_metrics.get("fusion_inputs", [
    "prediction_XGBoost",
    "prediction_LSTM",
    "prediction_Transformer"
])

if isinstance(fusion_features, dict):
    fusion_features = list(fusion_features.keys())

if not all(isinstance(x, str) for x in fusion_features):
    raise ValueError("Could not interpret Fusion input feature names.")

if len(fusion_features) != 3:
    raise ValueError(f"Expected three Fusion inputs, got {fusion_features}")

candidates = []
for folder in [ROOT / "datasets_80GB", ROOT / "models/fusion"]:
    if folder.exists():
        candidates.extend(folder.rglob("*.csv"))

fusion_df = None
fusion_path = None

for path in candidates:
    if path.name == "test_predictions.csv":
        continue
    try:
        cols = pd.read_csv(path, nrows=2).columns
        if all(c in cols for c in fusion_features) and "date" in cols:
            fusion_df = pd.read_csv(path)
            fusion_path = path
            break
    except Exception:
        pass

if fusion_df is None:
    raise FileNotFoundError(
        "Could not locate Fusion aligned-predictions CSV. "
        f"Expected columns: {fusion_features}"
    )

fusion_df["date"] = pd.to_datetime(fusion_df["date"])
fusion_df = fusion_df.sort_values(
    ["date", "player_name"]
).reset_index(drop=True)

dates = np.sort(fusion_df["date"].unique())
train_end = int(len(dates) * 0.70)
val_end = int(len(dates) * 0.85)

fusion_train = fusion_df[
    fusion_df["date"].isin(dates[:train_end])
]
fusion_test = fusion_df[
    fusion_df["date"].isin(dates[val_end:])
]

if len(fusion_train) == 0 or len(fusion_test) == 0:
    raise ValueError("Fusion train/test split is empty.")

fx = joblib.load(fusion_dir / "feature_scaler.joblib")
fy = joblib.load(fusion_dir / "target_scaler.joblib")

fusion_model = MultimodalFusion(
    input_size=3,
    hidden_size=16,
    dropout=0.2
).to(DEVICE)

fusion_checkpoint = fusion_dir / "best_fusion_model.pth"
if not fusion_checkpoint.exists():
    fusion_checkpoint = fusion_dir / "fusion_model.pth"

fusion_model.load_state_dict(
    torch.load(fusion_checkpoint, map_location=DEVICE, weights_only=True)
)
fusion_model.eval()

X_fusion_train = fusion_train[fusion_features].to_numpy(dtype=np.float32)
X_fusion_test = fusion_test[fusion_features].to_numpy(dtype=np.float32)

rng = np.random.default_rng(42)
bg_idx = rng.choice(
    len(X_fusion_train),
    min(20, len(X_fusion_train)),
    replace=False
)
test_idx = rng.choice(
    len(X_fusion_test),
    min(20, len(X_fusion_test)),
    replace=False
)

def fusion_predict(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(1, -1)

    scaled = fx.transform(values).astype(np.float32)
    tensor = torch.tensor(scaled, dtype=torch.float32, device=DEVICE)

    with torch.no_grad():
        pred = fusion_model(tensor).cpu().numpy().reshape(-1, 1)

    return fy.inverse_transform(pred).ravel()

fusion_explainer = shap.KernelExplainer(
    fusion_predict,
    X_fusion_train[bg_idx]
)

fusion_values = fusion_explainer.shap_values(
    X_fusion_test[test_idx],
    nsamples=100
)

save_summary("fusion", fusion_values, fusion_features)

# ==========================================================
# FINAL REPORT
# ==========================================================

summary = {
    "models_explained": ["XGBoost", "LSTM", "Transformer", "Fusion"],
    "explanation_method": {
        "XGBoost": "TreeSHAP",
        "LSTM": "Permutation SHAP on 7-day sequences",
        "Transformer": "Permutation SHAP on 7-day sequences",
        "Fusion": "Kernel SHAP on three base-model predictions"
    },
    "sequence_features": SEQUENCE_FEATURES,
    "sequence_length": SEQUENCE_LENGTH,
    "fusion_inputs": fusion_features,
    "fusion_data_file": str(fusion_path),
    "max_sequence_samples_explained": MAX_EXPLAIN,
    "output_directory": str(OUT)
}

with open(OUT / "shap_run_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\n======================================")
print(" ALL FOUR SHAP ANALYSES COMPLETED")
print("======================================")
print("Output folder:", OUT.resolve())
print("\nGenerated files:")
for path in sorted(OUT.iterdir()):
    if path.is_file():
        print(" -", path.name)
