import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# CONFIGURATION
# ==========================================

DATA_PATH = Path("models/results/aligned_test_predictions.csv")

OUTPUT_DIR = Path("models/fusion/results/ridge")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "prediction_LSTM",
    "prediction_Transformer",
    "prediction_XGBoost"
]

TARGET = "actual_XGBoost"

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["date", "player_name"]
).reset_index(drop=True)

# ==========================================
# CHRONOLOGICAL SPLIT
# ==========================================

dates = np.sort(df["date"].unique())

train_end = int(len(dates) * 0.70)
val_end = int(len(dates) * 0.85)

train_dates = dates[:train_end]
val_dates = dates[train_end:val_end]
test_dates = dates[val_end:]

train_df = df[df["date"].isin(train_dates)].copy()
val_df = df[df["date"].isin(val_dates)].copy()
test_df = df[df["date"].isin(test_dates)].copy()

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

# ==========================================
# TRAIN RIDGE
# ==========================================

X_train = train_df[FEATURES].values
y_train = train_df[TARGET].values

X_val = val_df[FEATURES].values
y_val = val_df[TARGET].values

X_test = test_df[FEATURES].values
y_test = test_df[TARGET].values

# Ridge alpha selection using validation set.

best_model = None
best_alpha = None
best_val_mae = float("inf")

for alpha in [0.01, 0.1, 1, 10, 100, 1000]:

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha))
    ])

    model.fit(X_train, y_train)

    val_predictions = model.predict(X_val)

    val_mae = mean_absolute_error(
        y_val,
        val_predictions
    )

    print(f"Alpha={alpha} | Validation MAE={val_mae:.3f}")

    if val_mae < best_val_mae:

        best_val_mae = val_mae
        best_alpha = alpha
        best_model = model

# ==========================================
# TEST EVALUATION
# ==========================================

predictions = best_model.predict(X_test)

metrics = {
    "MAE": float(mean_absolute_error(y_test, predictions)),
    "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
    "R2": float(r2_score(y_test, predictions))
}

# ==========================================
# BASELINE COMPARISON
# ==========================================

results = {
    "Ridge Fusion": metrics
}

for column, name in [
    ("prediction_LSTM", "LSTM"),
    ("prediction_Transformer", "Transformer"),
    ("prediction_XGBoost", "XGBoost")
]:

    results[name] = {
        "MAE": float(mean_absolute_error(y_test, test_df[column])),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, test_df[column]))),
        "R2": float(r2_score(y_test, test_df[column]))
    }

print("\n========== FINAL RIDGE FUSION RESULTS ==========")

for name, result in results.items():

    print("\n", name)
    print(json.dumps(result, indent=4))

# ==========================================
# SAVE RESULTS
# ==========================================

test_df = test_df.copy()

test_df["ridge_fusion_prediction"] = predictions

test_df.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)

joblib.dump(
    best_model,
    OUTPUT_DIR / "ridge_fusion_model.joblib"
)

with open(OUTPUT_DIR / "metrics.json", "w") as f:

    json.dump({
        "experiment": "Regularized Ridge Stacking Fusion",
        "target": TARGET,
        "features": FEATURES,
        "best_alpha": best_alpha,
        "validation_mae": best_val_mae,
        "train_observations": len(train_df),
        "validation_observations": len(val_df),
        "test_observations": len(test_df),
        "results": results
    }, f, indent=4)

print("\nRidge Fusion completed.")
print("Best alpha:", best_alpha)
print("Saved to:", OUTPUT_DIR)
