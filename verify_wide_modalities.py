import pandas as pd
import re
from pathlib import Path
from collections import defaultdict

GPS_ROOT = Path("datasets_80GB/gps_tracking")
SUBJECTIVE_ROOT = Path("datasets_80GB/soccermon/extracted/subjective")

OUTPUT = Path("documentation/multimodal_investigation")
OUTPUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. Extract actual GPS recording dates per player
# --------------------------------------------------

gps_dates_by_player = defaultdict(set)

pattern = re.compile(
    r"(\d{4}-\d{2}-\d{2})-(Team[A-Z])-([0-9a-fA-F-]{36})\.parquet$"
)

for file in GPS_ROOT.rglob("*.parquet"):

    match = pattern.search(file.name)

    if match:
        date, team, uuid = match.groups()

        player_id = f"{team}-{uuid}".lower()

        gps_dates_by_player[player_id].add(
            pd.Timestamp(date).normalize()
        )

gps_players = set(gps_dates_by_player)

print("\nGPS REFERENCE")
print("GPS players:", len(gps_players))

all_dates = [
    date
    for dates in gps_dates_by_player.values()
    for date in dates
]

print("GPS date range:", min(all_dates).date(), "to", max(all_dates).date())

# --------------------------------------------------
# 2. Investigate wide-format datasets
# --------------------------------------------------

results = []

for file in SUBJECTIVE_ROOT.rglob("*.csv"):

    try:

        df = pd.read_csv(file)

        if "Date" not in df.columns:
            continue

        dates = pd.to_datetime(
            df["Date"],
            dayfirst=True,
            errors="coerce"
        ).dt.normalize()

        player_columns = [
            col for col in df.columns
            if col.lower() in gps_players
        ]

        if not player_columns:
            continue

        print("\n" + "=" * 75)
        print("DATASET:", file.name)
        print("=" * 75)

        print("Total records:", len(df))
        print("GPS-matched player columns:", len(player_columns))

        total_matching_dates = 0
        total_nonzero = 0
        total_nonnull = 0

        for col in player_columns:

            player_id = col.lower()

            valid_gps_dates = gps_dates_by_player[player_id]

            matching_rows = dates.isin(valid_gps_dates)

            values = pd.to_numeric(
                df[col],
                errors="coerce"
            )

            matched_values = values[matching_rows]

            nonnull = matched_values.notna().sum()
            nonzero = (matched_values.fillna(0) != 0).sum()

            total_matching_dates += matching_rows.sum()
            total_nonnull += nonnull
            total_nonzero += nonzero

            print(
                f"{col}: "
                f"GPS-date rows={matching_rows.sum()}, "
                f"non-null={nonnull}, "
                f"non-zero={nonzero}"
            )

        print("\nDATASET TOTALS")
        print("Matching player-date rows:", total_matching_dates)
        print("Non-null observations:", total_nonnull)
        print("Non-zero observations:", total_nonzero)

        results.append({
            "dataset": str(file),
            "total_records": len(df),
            "gps_matched_players": len(player_columns),
            "matching_player_date_rows": total_matching_dates,
            "non_null_observations": total_nonnull,
            "non_zero_observations": total_nonzero
        })

    except Exception as e:

        print("ERROR:", file, e)


# --------------------------------------------------
# 3. Save report
# --------------------------------------------------

report = pd.DataFrame(results)

report.to_csv(
    OUTPUT / "wide_modality_overlap_report.csv",
    index=False
)

print("\n" + "=" * 75)
print("WIDE MODALITY INVESTIGATION COMPLETE")
print("=" * 75)

print(report.to_string(index=False))

print("\nReport saved:")
print(OUTPUT / "wide_modality_overlap_report.csv")

print("\nOriginal datasets were not modified.")
