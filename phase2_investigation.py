import pandas as pd
from pathlib import Path

base = Path("datasets_80GB/phase2_outputs")

df = pd.read_parquet(
    base / "daily_workload_features.parquet"
)

print("\n========== INJURY EVENT DISTRIBUTION ==========")
print(df["injury_event"].value_counts(dropna=False))

print("\n========== INJURY NEXT 7 DAYS ==========")
print(df["injury_next_7d"].value_counts(dropna=False))

print("\n========== HEART RATE INVESTIGATION ==========")

print("Zero HR rows:", (df["mean_heart_rate"] == 0).sum())
print("Non-zero HR rows:", (df["mean_heart_rate"] > 0).sum())

print("\nHeart rate by player:")
print(
    df.groupby("player_name")["mean_heart_rate"]
    .agg(["count", "mean", "median", "min", "max"])
    .round(2)
    .to_string()
)

print("\n========== ACWR DISTRIBUTION ==========")

acwr_cols = [
    "total_distance_m_ACWR",
    "high_speed_distance_m_ACWR",
    "sprint_distance_m_ACWR",
    "player_load_ACWR"
]

for col in acwr_cols:
    print(f"\n{col}")
    print(df[col].value_counts(dropna=False).head(10))

print("\n========== ACWR VALUES EQUAL TO 4 ==========")

for col in acwr_cols:
    print(
        col,
        "Count:",
        (df[col] == 4).sum()
    )

print("\n========== INJURY EVENTS BY PLAYER ==========")

print(
    df.groupby("player_name")["injury_event"]
    .agg(["count", "sum"])
    .to_string()
)

print("\n========== DATE COVERAGE ==========")

print(
    df.groupby("player_name")["date"]
    .agg(["min", "max", "count"])
    .to_string()
)
