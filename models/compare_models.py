import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# LOAD DATA
# ==========================================

paths = {
    "XGBoost": "models/xgboost/test_predictions.csv",
    "LSTM": "models/results/lstm/test_predictions.csv",
    "Transformer": "models/results/transformer/test_predictions.csv"
}

data = {}

for name, path in paths.items():

    df = pd.read_csv(path)

    actual_col = (
        "actual_next_day"
        if "actual_next_day" in df.columns
        else "target_next_day"
    )

    df = df.rename(columns={
        actual_col: f"actual_{name}",
        "predicted_next_day": f"prediction_{name}"
    })

    data[name] = df[
        [
            "player_name",
            "date",
            f"actual_{name}",
            f"prediction_{name}"
        ]
    ].copy()

    print(f"{name}: {len(df)} observations")


# ==========================================
# DUPLICATE AUDIT
# ==========================================

print("\n========== DUPLICATE AUDIT ==========")

for name, df in data.items():

    duplicates = df.duplicated(
        subset=["player_name", "date"]
    ).sum()

    print(f"{name}: {duplicates}")


# ==========================================
# ALIGNMENT AUDIT
# ==========================================

print("\n========== ALIGNMENT AUDIT ==========")

for name in ["LSTM", "Transformer"]:

    xgb_keys = set(zip(
        data["XGBoost"]["player_name"],
        data["XGBoost"]["date"]
    ))

    model_keys = set(zip(
        data[name]["player_name"],
        data[name]["date"]
    ))

    print(f"\n{name}")

    print("Common:", len(xgb_keys & model_keys))
    print("Missing:", len(xgb_keys - model_keys))
    print("Extra:", len(model_keys - xgb_keys))


# ==========================================
# MERGE DATASETS
# ==========================================

merged = data["XGBoost"].merge(
    data["LSTM"],
    on=["player_name", "date"],
    how="inner",
    validate="one_to_one"
)

merged = merged.merge(
    data["Transformer"],
    on=["player_name", "date"],
    how="inner",
    validate="one_to_one"
)

print("\n========== FINAL DATASET ==========")

print("Observations:", len(merged))

print("\nColumns:")
print(merged.columns.tolist())


# ==========================================
# VERIFY ACTUAL VALUES
# ==========================================

print("\n========== ACTUAL VALUE VERIFICATION ==========")

for name in ["LSTM", "Transformer"]:

    result = np.allclose(
        merged["actual_XGBoost"],
        merged[f"actual_{name}"],
        rtol=1e-5,
        atol=1e-3
    )

    print(f"XGBoost vs {name}: {result}")

    if not result:
        raise ValueError(
            f"Actual workload mismatch: {name}"
        )


# ==========================================
# MODEL EVALUATION
# ==========================================

actual = merged["actual_XGBoost"]

results = []

print("\n========== ALIGNED TEST METRICS ==========")

for name in ["XGBoost", "LSTM", "Transformer"]:

    predicted = merged[f"prediction_{name}"]

    metrics = {
        "Model": name,

        "MAE": mean_absolute_error(
            actual, predicted
        ),

        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),

        "R2": r2_score(
            actual, predicted
        )
    }

    results.append(metrics)

    print(f"\n{name}")

    print(f"MAE:  {metrics['MAE']:.4f}")
    print(f"RMSE: {metrics['RMSE']:.4f}")
    print(f"R2:   {metrics['R2']:.4f}")


# ==========================================
# SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "models/results/aligned_model_comparison.csv",
    index=False
)

merged.to_csv(
    "models/results/aligned_test_predictions.csv",
    index=False
)

print("\n==========================================")
print("MODEL COMPARISON COMPLETED")
print("==========================================")

print("\n", results_df.to_string(index=False))

print("\nSaved:")
print("models/results/aligned_model_comparison.csv")
print("models/results/aligned_test_predictions.csv")
