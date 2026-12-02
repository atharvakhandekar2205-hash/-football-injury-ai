import pandas as pd
import numpy as np

FILE = (
    "documentation/multimodal_investigation/"
    "training_load_gps_matched.csv"
)

df = pd.read_csv(FILE)

print("=" * 70)
print("ACWR DISCREPANCY INVESTIGATION")
print("=" * 70)

# --------------------------------------------------
# 1. Basic information
# --------------------------------------------------

print("\nTOTAL OBSERVATIONS:", len(df))

# --------------------------------------------------
# 2. Investigate CTL28
# --------------------------------------------------

print("\nCTL28 DISTRIBUTION")

print("Zero CTL28:", (df["ctl28"] == 0).sum())
print("Positive CTL28:", (df["ctl28"] > 0).sum())
print("Missing CTL28:", df["ctl28"].isna().sum())

# --------------------------------------------------
# 3. Calculate expected ACWR
# --------------------------------------------------

df["expected_acwr28"] = np.where(
    df["ctl28"] > 0,
    df["atl"] / df["ctl28"],
    np.nan
)

df["absolute_error"] = abs(
    df["acwr"] - df["expected_acwr28"]
)

# --------------------------------------------------
# 4. Separate valid and invalid comparisons
# --------------------------------------------------

valid = df[
    df["expected_acwr28"].notna()
    & df["acwr"].notna()
].copy()

invalid = df[
    df["expected_acwr28"].isna()
].copy()

print("\n" + "=" * 70)
print("VALIDITY ANALYSIS")
print("=" * 70)

print("Total observations:", len(df))
print("Valid comparisons:", len(valid))
print("Invalid comparisons:", len(invalid))

# --------------------------------------------------
# 5. Formula matching
# --------------------------------------------------

valid["matches"] = np.isclose(
    valid["acwr"],
    valid["expected_acwr28"],
    atol=0.01,
    rtol=0
)

matches = valid["matches"].sum()
mismatches = len(valid) - matches

print("\n" + "=" * 70)
print("ACWR FORMULA RESULTS")
print("=" * 70)

print("Matching:", matches)
print("Mismatching:", mismatches)

print(
    "Matching percentage:",
    round(matches / len(valid) * 100, 2)
    if len(valid) else 0
)

print(
    "Maximum absolute error:",
    valid["absolute_error"].max()
)

print(
    "Mean absolute error:",
    valid["absolute_error"].mean()
)

# --------------------------------------------------
# 6. Inspect mismatching observations
# --------------------------------------------------

mismatch_df = valid[~valid["matches"]]

print("\n" + "=" * 70)
print("MISMATCH DETAILS")
print("=" * 70)

columns = [
    col for col in [
        "player_id",
        "date",
        "weekly_load",
        "atl",
        "ctl28",
        "acwr",
        "expected_acwr28",
        "absolute_error"
    ]
    if col in mismatch_df.columns
]

print(
    mismatch_df[columns]
    .head(30)
    .to_string(index=False)
)

# --------------------------------------------------
# 7. Investigate possible ACWR cap
# --------------------------------------------------

print("\n" + "=" * 70)
print("ACWR CAP INVESTIGATION")
print("=" * 70)

print("Maximum recorded ACWR:", df["acwr"].max())
print("Maximum calculated ACWR:", valid["expected_acwr28"].max())

print(
    "Recorded ACWR >= 4:",
    (df["acwr"] >= 4).sum()
)

print(
    "Calculated ACWR >= 4:",
    (valid["expected_acwr28"] >= 4).sum()
)

# --------------------------------------------------
# 8. Save derived diagnostic output
# --------------------------------------------------

output = (
    "documentation/multimodal_investigation/"
    "acwr_mismatch_report.csv"
)

mismatch_df.to_csv(output, index=False)

print("\nMismatch report saved:", output)

print("\nInvestigation completed.")
