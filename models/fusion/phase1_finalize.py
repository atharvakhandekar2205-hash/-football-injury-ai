import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

ROOT = Path(".")
OUT = Path("models/fusion/results/phase1_final")
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "target_next_day"
KEYS = ["player_name", "date"]

def metrics(y, p):
    return {
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": float(r2_score(y, p))
    }

def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=4)

print("\n========== FOOTBALLAI PHASE 1 FINALIZATION ==========\n")

# --------------------------------------------------
# 1. LOAD EXISTING PREDICTIONS
# --------------------------------------------------

aligned_path = Path("models/results/aligned_test_predictions.csv")
ridge_path = Path("models/fusion/results/ridge/test_predictions.csv")

assert aligned_path.exists(), "Aligned predictions missing."
assert ridge_path.exists(), "Ridge predictions missing."

aligned = pd.read_csv(aligned_path)
ridge = pd.read_csv(ridge_path)

print("Aligned observations:", len(aligned))
print("Ridge observations:", len(ridge))

# Check unique player-date keys
assert not aligned.duplicated(KEYS).any(), "Duplicate aligned keys."
assert not ridge.duplicated(KEYS).any(), "Duplicate Ridge keys."

# --------------------------------------------------
# 2. VALIDATE TARGET ALIGNMENT
# --------------------------------------------------

actual_cols = [
    "actual_XGBoost",
    "actual_LSTM",
    "actual_Transformer"
]

for c in actual_cols:
    assert c in aligned.columns, f"Missing {c}"

target_differences = {
    c: float(
        (aligned["actual_XGBoost"] - aligned[c]).abs().max()
    )
    for c in actual_cols
}

print("\nMaximum target discrepancies:")
print(json.dumps(target_differences, indent=4))

assert max(target_differences.values()) < 1.0, \
    "Target discrepancy exceeds tolerance."

# --------------------------------------------------
# 3. COMPARE MODELS ON IDENTICAL RIDGE TEST ROWS
# --------------------------------------------------

common = ridge.merge(
    aligned,
    on=KEYS,
    suffixes=("_ridge", "_aligned"),
    validate="one_to_one"
)

assert len(common) == len(ridge), \
    "Ridge observations do not all match aligned predictions."

y = common["actual_XGBoost_ridge"].values

comparison = []

prediction_map = {
    "Ridge Fusion": "ridge_fusion_prediction",
    "LSTM": "prediction_LSTM_aligned",
    "Transformer": "prediction_Transformer_aligned",
    "XGBoost": "prediction_XGBoost_aligned"
}

for name, col in prediction_map.items():
    assert col in common.columns, f"Missing prediction: {col}"

    result = metrics(y, common[col].values)
    result["Model"] = name
    comparison.append(result)

comparison_df = pd.DataFrame(comparison)

comparison_df = comparison_df[
    ["Model", "MAE", "RMSE", "R2"]
]

comparison_df.to_csv(
    OUT / "fair_model_comparison.csv",
    index=False
)

common.to_csv(
    OUT / "aligned_ridge_test_predictions.csv",
    index=False
)

print("\n========== FAIR MODEL COMPARISON ==========")
print(comparison_df.to_string(index=False))

# --------------------------------------------------
# 4. LOAD FEATURE DATASET
# --------------------------------------------------

data_path = Path(
    "datasets_80GB/FINAL_MODEL_PREPARATION/"
    "final_gps_workload_with_target.csv"
)

assert data_path.exists(), "Final workload dataset missing."

df = pd.read_csv(data_path)

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(KEYS).reset_index(drop=True)

print("\nDataset observations:", len(df))
print("Players:", df["player_name"].nunique())

# --------------------------------------------------
# 5. DEFINE MODALITY GROUPS
# --------------------------------------------------

gps_features = [
    "total_distance_m",
    "high_speed_distance_m",
    "sprint_distance_m",
    "player_load",
    "sessions",
    "observations",
    "gps_dropouts",
    "suspicious_acceleration",
    "recording_days_7d",
    "recording_days_28d",
    "total_distance_m_acute_7d",
    "total_distance_m_chronic_28d",
    "total_distance_m_ACWR",
    "high_speed_distance_m_acute_7d",
    "high_speed_distance_m_chronic_28d",
    "high_speed_distance_m_ACWR",
    "sprint_distance_m_acute_7d",
    "sprint_distance_m_chronic_28d",
    "sprint_distance_m_ACWR",
    "player_load_acute_7d",
    "player_load_chronic_28d",
    "player_load_ACWR"
]

imu_features = [
    "mean_acceleration",
    "mean_gyro"
]

physiological_features = [
    "mean_heart_rate"
]

feature_groups = {
    "GPS only": gps_features,
    "GPS + IMU": gps_features + imu_features,
    "GPS + IMU + Heart Rate":
        gps_features + imu_features + physiological_features
}

# Verify available columns
for name, features in feature_groups.items():
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")

print("\n========== MODALITY AVAILABILITY ==========")

for name, features in feature_groups.items():
    print(f"{name}: {len(features)} features")

print("Wellness modality: NOT independently available.")
print("Heart rate is treated as physiological data, not wellness.")

# --------------------------------------------------
# 6. PREPARE CHRONOLOGICAL SPLITS
# --------------------------------------------------

required = [
    TARGET,
    "dataset_split",
    "player_name",
    "date"
]

df = df.dropna(subset=required).copy()

train = df[df["dataset_split"] == "train"].copy()
val = df[df["dataset_split"] == "validation"].copy()
test = df[df["dataset_split"] == "test"].copy()

print("\n========== DATA SPLITS ==========")
print("Train:", len(train))
print("Validation:", len(val))
print("Test:", len(test))

assert len(train) > 0 and len(test) > 0

# --------------------------------------------------
# 7. CONTROLLED MODALITY ABLATION
# --------------------------------------------------

ablation_results = []
ablation_predictions = {}

for name, features in feature_groups.items():

    print(f"\nTraining: {name}")

    X_train = train[features].replace(
        [np.inf, -np.inf], np.nan
    )

    X_val = val[features].replace(
        [np.inf, -np.inf], np.nan
    )

    X_test = test[features].replace(
        [np.inf, -np.inf], np.nan
    )

    y_train = train[TARGET]
    y_val = val[TARGET]
    y_test = test[TARGET]

    model = XGBRegressor(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    predictions = model.predict(X_test)

    result = metrics(y_test, predictions)
    result["Model"] = name
    result["Features"] = len(features)
    result["Test observations"] = len(y_test)

    ablation_results.append(result)

    ablation_predictions[name] = predictions

    model_dir = OUT / name.lower().replace(" ", "_").replace("+", "plus")
    model_dir.mkdir(exist_ok=True)

    import joblib
    joblib.dump(model, model_dir / "model.joblib")

    pred_df = test[KEYS].copy()
    pred_df["actual"] = y_test.values
    pred_df["predicted"] = predictions

    pred_df.to_csv(
        model_dir / "predictions.csv",
        index=False
    )

    print(
        f"MAE={result['MAE']:.3f} | "
        f"RMSE={result['RMSE']:.3f} | "
        f"R2={result['R2']:.4f}"
    )

# --------------------------------------------------
# 8. SAVE ABLATION RESULTS
# --------------------------------------------------

ablation_df = pd.DataFrame(ablation_results)

ablation_df = ablation_df[
    ["Model", "Features", "Test observations", "MAE", "RMSE", "R2"]
]

ablation_df.to_csv(
    OUT / "modality_ablation_results.csv",
    index=False
)

print("\n========== MODALITY ABLATION ==========")
print(ablation_df.to_string(index=False))

# --------------------------------------------------
# 9. PLOT MODEL COMPARISON
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    comparison_df["Model"],
    comparison_df["MAE"]
)

ax.set_title("Fair Model Comparison - MAE")
ax.set_ylabel("Mean Absolute Error")
ax.tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.savefig(OUT / "fair_model_comparison.png", dpi=200)
plt.close()

# --------------------------------------------------
# 10. PLOT MODALITY ABLATION
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    ablation_df["Model"],
    ablation_df["MAE"]
)

ax.set_title("Modality Ablation - Next-Day Workload")
ax.set_ylabel("Mean Absolute Error")
ax.tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.savefig(OUT / "modality_ablation.png", dpi=200)
plt.close()

# --------------------------------------------------
# 11. SAVE FINAL REPORT
# --------------------------------------------------

best_model = comparison_df.loc[
    comparison_df["MAE"].idxmin()
]

best_ablation = ablation_df.loc[
    ablation_df["MAE"].idxmin()
]

report = f"""
# FOOTBALLAI - PHASE 1 FINAL REPORT

## Research objective

Next-day physical workload forecasting.

This experiment does not establish injury prediction.

## Dataset

- Total usable observations: {len(df)}
- Players: {df['player_name'].nunique()}
- Training observations: {len(train)}
- Validation observations: {len(val)}
- Test observations: {len(test)}

## Prediction alignment

- Ridge test observations: {len(ridge)}
- Successfully aligned observations: {len(common)}
- Maximum target discrepancies: {max(target_differences.values()):.6f}

## Fair model comparison

{comparison_df.to_string(index=False)}

Best model by MAE on the common Ridge test subset:
{best_model['Model']}

MAE: {best_model['MAE']:.4f}
RMSE: {best_model['RMSE']:.4f}
R2: {best_model['R2']:.4f}

## Modality ablation

{ablation_df.to_string(index=False)}

Best ablation configuration by MAE:
{best_ablation['Model']}

## Modality limitations

- GPS: Available.
- IMU: Available through acceleration and gyroscope features.
- Heart rate: Available as a physiological feature.
- Independent wellness modality: Not established in the current dataset.

Heart rate must not be described as a complete wellness modality.

## Research interpretation

The fair model comparison evaluates models on identical test observations.

The ablation experiment evaluates the effect of adding IMU and heart-rate
features to a common GPS feature set using the same XGBoost algorithm.

Ablation results are specific to this experimental configuration.

## Injury prediction limitation

This phase evaluates next-day workload forecasting only.

Future injury-risk classification requires valid injury labels aligned
with the predictor observation period.

## Output files

- fair_model_comparison.csv
- aligned_ridge_test_predictions.csv
- modality_ablation_results.csv
- fair_model_comparison.png
- modality_ablation.png
- Individual ablation model artifacts and predictions.

"""

(OUT / "PHASE1_FINAL_REPORT.md").write_text(report)

save_json({
    "phase": 1,
    "task": "Next-day workload forecasting",
    "aligned_test_observations": len(common),
    "target_max_discrepancy": max(target_differences.values()),
    "fair_model_comparison": comparison,
    "modality_ablation": ablation_results,
    "wellness_available": False,
    "injury_prediction_completed": False
}, OUT / "phase1_summary.json")

print("\n========== PHASE 1 FINALIZATION COMPLETE ==========")
print("Output directory:", OUT)
print("Report:", OUT / "PHASE1_FINAL_REPORT.md")
print("Summary:", OUT / "phase1_summary.json")
print("\nReview all results before declaring Phase 1 complete.")
