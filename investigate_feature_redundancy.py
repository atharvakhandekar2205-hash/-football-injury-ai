import pandas as pd
import numpy as np
from pathlib import Path

FILE = Path(
    "documentation/multimodal_investigation/"
    "training_load_gps_matched.csv"
)

df = pd.read_csv(FILE)

features = [
    "strain",
    "weekly_load",
    "monotony",
    "ctl28",
    "acwr",
    "daily_load",
    "atl",
    "ctl42"
]

pairs = [
    ("weekly_load", "atl"),
    ("strain", "monotony"),
    ("ctl28", "ctl42"),
    ("strain", "weekly_load"),
    ("daily_load", "weekly_load")
]

print("\n" + "=" * 70)
print("FEATURE REDUNDANCY INVESTIGATION")
print("=" * 70)

for first, second in pairs:

    subset = df[[first, second]].dropna()

    x = subset[first].to_numpy()
    y = subset[second].to_numpy()

    correlation = subset[first].corr(
        subset[second],
        method="spearman"
    )

    pearson = subset[first].corr(
        subset[second],
        method="pearson"
    )

    exact_equal = np.allclose(
        x, y,
        rtol=1e-5,
        atol=1e-5
    )

    slope, intercept = np.polyfit(x, y, 1)

    predicted = slope * x + intercept

    mae = np.mean(np.abs(y - predicted))

    print("\n" + "-" * 60)
    print(f"{first} vs {second}")

    print("Spearman:", round(correlation, 4))
    print("Pearson:", round(pearson, 4))
    print("Exact equality:", exact_equal)
    print("Linear relationship:")
    print("  Slope:", round(slope, 5))
    print("  Intercept:", round(intercept, 5))
    print("  MAE:", round(mae, 5))

    print("\nFirst five paired observations:")
    print(subset.head().to_string(index=False))


# --------------------------------------------------
# PLAYER COVERAGE
# --------------------------------------------------

print("\n" + "=" * 70)
print("PLAYER-LEVEL FEATURE COVERAGE")
print("=" * 70)

coverage = df.groupby("player_name")[features].agg(
    lambda x: x.notna().sum()
)

print(coverage.to_string())

coverage.to_csv(
    "documentation/multimodal_investigation/"
    "training_load_player_coverage.csv"
)

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

print("\nInvestigation complete.")
print("Original datasets were not modified.")
