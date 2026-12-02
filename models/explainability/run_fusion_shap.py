import json
import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import pandas as pd
import shap
import torch
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from models.fusion.model import MultimodalFusion

ROOT = Path(".")
OUT = ROOT / "models/explainability"
FUSION_DIR = ROOT / "models/fusion/results"

FEATURES = [
    "prediction_LSTM",
    "prediction_Transformer",
    "prediction_XGBoost"
]

TARGET = "actual_XGBoost"

DEVICE = torch.device("cpu")

print("\n======================================")
print(" FOOTBALLAI — FUSION SHAP EXPLANATION")
print("======================================")

# 1. Load original Fusion training dataset

DATA_PATH = ROOT / "models/results/aligned_test_predictions.csv"

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["date", "player_name"]
).reset_index(drop=True)

dates = np.sort(df["date"].unique())

train_end = int(len(dates) * 0.70)
val_end = int(len(dates) * 0.85)

train_dates = dates[:train_end]
test_dates = dates[val_end:]

train_df = df[df["date"].isin(train_dates)].copy()
test_df = df[df["date"].isin(test_dates)].copy()

print("Training observations:", len(train_df))
print("Holdout observations:", len(test_df))

# 2. Load existing scalers

x_scaler = joblib.load(
    FUSION_DIR / "feature_scaler.joblib"
)

y_scaler = joblib.load(
    FUSION_DIR / "target_scaler.joblib"
)

X_train = train_df[FEATURES].to_numpy(dtype=np.float32)
X_test = test_df[FEATURES].to_numpy(dtype=np.float32)

# 3. Load existing trained Fusion model

model = MultimodalFusion(
    input_size=3,
    hidden_size=16,
    dropout=0.2
).to(DEVICE)

checkpoint = FUSION_DIR / "best_fusion_model.pth"

model.load_state_dict(
    torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

print("Fusion checkpoint loaded successfully.")

# 4. Prediction function
# Inputs are original, unscaled predictions.
# Output is converted back to original workload units.

def predict_fusion(values):

    values = np.asarray(values, dtype=np.float32)

    if values.ndim == 1:
        values = values.reshape(1, -1)

    scaled = x_scaler.transform(values).astype(np.float32)

    tensor = torch.tensor(
        scaled,
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():
        predictions = model(tensor).cpu().numpy()

    predictions = predictions.reshape(-1, 1)

    return y_scaler.inverse_transform(
        predictions
    ).ravel()


# 5. Kernel SHAP

print("\nCalculating Fusion SHAP values...")

explainer = shap.KernelExplainer(
    predict_fusion,
    X_train
)

shap_values = explainer.shap_values(
    X_test,
    nsamples=100
)

if isinstance(shap_values, list):
    shap_values = shap_values[0]

shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 0]

print("SHAP matrix shape:", shap_values.shape)

# 6. Save SHAP values

pd.DataFrame(
    shap_values,
    columns=FEATURES
).to_csv(
    OUT / "fusion_shap_values.csv",
    index=False
)

# 7. Feature importance

importance = np.mean(
    np.abs(shap_values),
    axis=0
)

importance_df = pd.DataFrame({
    "feature": FEATURES,
    "mean_absolute_shap": importance
}).sort_values(
    "mean_absolute_shap",
    ascending=False
)

importance_df.to_csv(
    OUT / "fusion_feature_importance.csv",
    index=False
)

# 8. Feature importance plot

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["feature"],
    importance_df["mean_absolute_shap"]
)

plt.xlabel("Mean Absolute SHAP Value")

plt.title(
    "FOOTBALLAI — Fusion Model SHAP Importance"
)

plt.tight_layout()

plt.savefig(
    OUT / "fusion_shap_importance.png",
    dpi=200
)

plt.close()

# 9. Save execution summary

summary_path = OUT / "shap_run_summary.json"

if summary_path.exists():
    with open(summary_path) as f:
        summary = json.load(f)
else:
    summary = {}

summary.update({
    "fusion": {
        "status": "completed",
        "method": "Kernel SHAP",
        "inputs": FEATURES,
        "target": TARGET,
        "background_samples": len(X_train),
        "explained_samples": len(X_test),
        "training_observations": len(train_df),
        "holdout_observations": len(test_df),
        "data_file": str(DATA_PATH),
        "checkpoint": str(checkpoint)
    }
})

with open(summary_path, "w") as f:
    json.dump(summary, f, indent=4)

print("\n======================================")
print(" FUSION SHAP COMPLETED SUCCESSFULLY")
print("======================================")

print("\nFeature importance:")
print(importance_df.to_string(index=False))

print("\nGenerated files:")

for path in sorted(OUT.iterdir()):
    if path.is_file():
        print(" -", path.name)

