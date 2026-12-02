import pandas as pd
import re

from pathlib import Path
from collections import defaultdict

GPS_ROOT = Path("datasets_80GB/gps_tracking")

LOAD_ROOT = Path(
    "datasets_80GB/soccermon/extracted/subjective/training-load"
)

OUTPUT = Path("documentation/multimodal_investigation")
OUTPUT.mkdir(parents=True, exist_ok=True)

FILES = [
    "strain.csv",
    "weekly_load.csv",
    "monotony.csv",
    "ctl28.csv",
    "acwr.csv",
    "daily_load.csv",
    "atl.csv",
    "ctl42.csv"
]

# --------------------------------------------------
# 1. BUILD EXACT GPS PLAYER-DATE REFERENCE
# --------------------------------------------------

gps_dates = defaultdict(set)

pattern = re.compile(
    r"(\d{4}-\d{2}-\d{2})-(Team[A-Z])-([0-9a-fA-F-]{36})\.parquet$"
)

for file in GPS_ROOT.rglob("*.parquet"):

    match = pattern.search(file.name)

    if match:

        date, team, uuid = match.groups()

        player = f"{team}-{uuid}".lower()

        gps_dates[player].add(
            pd.Timestamp(date).normalize()
        )

gps_reference = pd.DataFrame(
    [
        {
            "Date": date,
            "player_name": player
        }
        for player, dates in gps_dates.items()
        for date in dates
    ]
)

gps_reference.drop_duplicates(
    ["Date", "player_name"],
    inplace=True
)

print("\nGPS REFERENCE")
print("GPS players:", gps_reference["player_name"].nunique())
print("GPS player-date combinations:", len(gps_reference))

# --------------------------------------------------
# 2. READ AND TRANSFORM TRAINING-LOAD DATASETS
# --------------------------------------------------

all_data = {}

for filename in FILES:

    metric = filename.replace(".csv", "")

    print("\n" + "=" * 65)
    print("PROCESSING:", metric)
    print("=" * 65)

    df = pd.read_csv(LOAD_ROOT / filename)

    df["Date"] = pd.to_datetime(
        df["Date"],
        dayfirst=True,
        errors="coerce"
    ).dt.normalize()

    player_columns = [
        col for col in df.columns
        if col.lower() in gps_dates
    ]

    long_df = df[
        ["Date"] + player_columns
    ].melt(
        id_vars="Date",
        var_name="player_name",
        value_name=metric
    )

    long_df["player_name"] = (
        long_df["player_name"].str.lower()
    )

    long_df[metric] = pd.to_numeric(
        long_df[metric],
        errors="coerce"
    )

    # Retain only exact GPS player-date combinations

    long_df = long_df.merge(
        gps_reference,
        on=["Date", "player_name"],
        how="inner"
    )

    all_data[metric] = long_df

    values = long_df[metric]

    print("GPS-matched observations:", len(long_df))
    print("Non-null:", values.notna().sum())
    print("Missing:", values.isna().sum())
    print("Zero:", (values == 0).sum())

    print("\nDescriptive statistics:")
    print(values.describe())

# --------------------------------------------------
# 3. MERGE ALL TRAINING-LOAD FEATURES
# --------------------------------------------------

merged = gps_reference.copy()

for metric, df in all_data.items():

    merged = merged.merge(
        df,
        on=["Date", "player_name"],
        how="left",
        validate="one_to_one"
    )

merged.sort_values(
    ["player_name", "Date"],
    inplace=True
)

# --------------------------------------------------
# 4. CORRELATION ANALYSIS
# --------------------------------------------------

features = merged.drop(
    columns=["Date", "player_name"]
)

print("\n" + "=" * 65)
print("SPEARMAN CORRELATION MATRIX")
print("=" * 65)

correlation = features.corr(
    method="spearman",
    min_periods=30
)

print(correlation.round(3).to_string())

# --------------------------------------------------
# 5. SAVE OUTPUTS
# --------------------------------------------------

merged.to_csv(
    OUTPUT / "training_load_gps_matched.csv",
    index=False
)

correlation.to_csv(
    OUTPUT / "training_load_correlation_gps_matched.csv"
)

print("\n" + "=" * 65)
print("TRAINING LOAD AUDIT COMPLETE")
print("=" * 65)

print("Final rows:", len(merged))
print("Unique players:", merged["player_name"].nunique())

print("\nFeature missingness:")
print(merged.isna().sum().to_string())

print("\nSaved:")
print(OUTPUT / "training_load_gps_matched.csv")
print(OUTPUT / "training_load_correlation_gps_matched.csv")

print("\nOriginal datasets were not modified.")
