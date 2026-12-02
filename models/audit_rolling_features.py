import numpy as np
import pandas as pd

PATH = (
    "datasets_80GB/FINAL_MODEL_PREPARATION/"
    "final_gps_workload_with_target.csv"
)

df = pd.read_csv(PATH)
df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(["player_name", "date"]).copy()

metrics = [
    "total_distance_m",
    "high_speed_distance_m",
    "sprint_distance_m",
    "player_load"
]

print("\n========== ROLLING FEATURE AUDIT ==========")

for metric in metrics:
    print(f"\n--- {metric} ---")

    for window, suffix in [(7, "acute_7d"), (28, "chronic_28d")]:
        stored_col = f"{metric}_{suffix}"

        if stored_col not in df.columns:
            print(f"{stored_col}: NOT FOUND")
            continue

        expected = pd.Series(index=df.index, dtype=float)

        for player, group in df.groupby("player_name"):
            group = group.sort_values("date")

            rolling = (
                group.set_index("date")[metric]
                .rolling(f"{window}D", closed="right", min_periods=1)
                .sum()
            )

            expected.loc[group.index] = rolling.values

        valid = df[stored_col].notna() & expected.notna()

        if valid.sum() == 0:
            print(f"{stored_col}: No comparable values")
            continue

        difference = (
            df.loc[valid, stored_col] -
            expected.loc[valid]
        ).abs()

        print(f"\n{stored_col}")
        print("Comparable rows:", valid.sum())
        print("MAE vs trailing window:", difference.mean())
        print("Maximum absolute difference:", difference.max())

        # Compare with a future-looking window as a diagnostic.
        future_expected = pd.Series(index=df.index, dtype=float)

        for player, group in df.groupby("player_name"):
            group = group.sort_values("date")

            reverse_rolling = (
                group.iloc[::-1]
                .set_index("date")[metric]
                .rolling(f"{window}D", closed="right", min_periods=1)
                .sum()
            )

            future_expected.loc[group.index] = (
                reverse_rolling.iloc[::-1].values
            )

        future_valid = (
            df[stored_col].notna() &
            future_expected.notna()
        )

        future_error = (
            df.loc[future_valid, stored_col] -
            future_expected.loc[future_valid]
        ).abs()

        print(
            "MAE vs future-looking diagnostic:",
            future_error.mean()
        )

print("\n========== ACWR AUDIT ==========")

for metric in metrics:
    acute = f"{metric}_acute_7d"
    chronic = f"{metric}_chronic_28d"
    acwr = f"{metric}_ACWR"

    if all(c in df.columns for c in [acute, chronic, acwr]):
        expected_ratio = (
            df[acute] / df[chronic].replace(0, np.nan)
        )

        valid = df[acwr].notna() & expected_ratio.notna()

        if valid.any():
            error = (
                df.loc[valid, acwr] -
                expected_ratio.loc[valid]
            ).abs()

            print(f"\n{metric}")
            print("ACWR rows:", valid.sum())
            print("MAE vs acute/chronic:", error.mean())
            print("Maximum difference:", error.max())

print("\n========== DATE ORDER CHECK ==========")

for player, group in df.groupby("player_name"):
    dates = group.sort_values("date")["date"]
    if not dates.is_monotonic_increasing:
        print("Date ordering problem:", player)

print("Audit complete.")
