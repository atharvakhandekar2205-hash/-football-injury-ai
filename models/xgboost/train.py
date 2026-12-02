import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# =====================================================
# CONFIGURATION
# =====================================================

DATA_PATH = Path(
    "datasets_80GB/FINAL_MODEL_PREPARATION/"
    "final_gps_workload_with_target.csv"
)

OUTPUT_DIR = Path("models/xgboost")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_next_day"

# Columns that must never enter the model
EXCLUDED_COLUMNS = [
    "player_name",
    "date",
    "next_date",
    "dataset_split",
    "target_next_day",
    "injury_event",
    "injury_next_7d"
]

# =====================================================
# LOAD DATA
# =====================================================

print("\n========== LOADING DATA ==========")

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

# Keep observations with valid targets
df = df.dropna(subset=[TARGET]).copy()

# Select numeric predictors only
feature_columns = [
    col for col in df.columns
    if col not in EXCLUDED_COLUMNS
    and pd.api.types.is_numeric_dtype(df[col])
]

print("Dataset shape:", df.shape)
print("Number of features:", len(feature_columns))
print("\nFeatures:")
for col in feature_columns:
    print("-", col)

# =====================================================
# CHRONOLOGICAL SPLIT
# =====================================================

train = df[df["dataset_split"] == "train"].copy()
val = df[df["dataset_split"] == "validation"].copy()
test = df[df["dataset_split"] == "test"].copy()

X_train = train[feature_columns]
y_train = train[TARGET]

X_val = val[feature_columns]
y_val = val[TARGET]

X_test = test[feature_columns]
y_test = test[TARGET]

print("\n========== SPLIT SIZES ==========")
print("Train:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))

# =====================================================
# BASELINE
# Today's distance predicts tomorrow's distance
# =====================================================

def evaluate(y_true, predictions):
    return {
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "RMSE": float(
            np.sqrt(mean_squared_error(y_true, predictions))
        ),
        "R2": float(r2_score(y_true, predictions))
    }

baseline_val = evaluate(
    y_val,
    val["total_distance_m"]
)

baseline_test = evaluate(
    y_test,
    test["total_distance_m"]
)

print("\n========== PERSISTENCE BASELINE ==========")
print("Validation:", baseline_val)
print("Test:", baseline_test)

# =====================================================
# XGBOOST MODEL
# =====================================================

print("\n========== TRAINING XGBOOST ==========")

model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "regressor",
        xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=700,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=2.0,
            random_state=42,
            n_jobs=-1,
            tree_method="hist"
        )
    )
])

model.fit(X_train, y_train)

# =====================================================
# VALIDATION
# =====================================================

val_predictions = model.predict(X_val)

validation_metrics = evaluate(
    y_val,
    val_predictions
)

print("\n========== VALIDATION RESULTS ==========")
print(json.dumps(validation_metrics, indent=4))

# =====================================================
# FINAL TEST
# =====================================================

test_predictions = model.predict(X_test)

test_metrics = evaluate(
    y_test,
    test_predictions
)

print("\n========== TEST RESULTS ==========")
print(json.dumps(test_metrics, indent=4))

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

regressor = model.named_steps["regressor"]

importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": regressor.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

print("\n========== TOP 15 FEATURES ==========")
print(importance.head(15).to_string(index=False))

importance.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

# =====================================================
# SAVE PREDICTIONS
# =====================================================

predictions = test[
    ["player_name", "date", TARGET]
].copy()

predictions["predicted_next_day"] = test_predictions

predictions.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)

# =====================================================
# SAVE MODEL
# =====================================================

joblib.dump(
    model,
    OUTPUT_DIR / "xgboost_model.joblib"
)

# =====================================================
# SAVE METRICS
# =====================================================

results = {
    "experiment": "Next-day total distance forecasting",
    "target": TARGET,
    "features": feature_columns,
    "train_samples": len(train),
    "validation_samples": len(val),
    "test_samples": len(test),
    "baseline_validation": baseline_val,
    "baseline_test": baseline_test,
    "xgboost_validation": validation_metrics,
    "xgboost_test": test_metrics
}

with open(
    OUTPUT_DIR / "metrics.json",
    "w"
) as f:
    json.dump(results, f, indent=4)

print("\n========== MODEL SAVED ==========")
print("Model:", OUTPUT_DIR / "xgboost_model.joblib")
print("Metrics:", OUTPUT_DIR / "metrics.json")
print("Feature importance:", OUTPUT_DIR / "feature_importance.csv")
print("Predictions:", OUTPUT_DIR / "test_predictions.csv")

print("\n========== TRAINING COMPLETE ==========")
