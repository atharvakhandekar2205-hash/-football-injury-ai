import pandas as pd
import re
import json

from pathlib import Path

ROOT = Path(
    "datasets_80GB/soccermon/extracted/subjective"
)

OUTPUT = Path(
    "documentation/multimodal_investigation"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# GPS REFERENCE
# --------------------------------------------------

gps_root = Path("datasets_80GB/gps_tracking")

gps_files = list(gps_root.rglob("*.parquet"))

gps_players = set()
gps_dates = []

for file in gps_files:

    match = re.search(
        r"(\d{4}-\d{2}-\d{2})-(Team[A-Z])-"
        r"([0-9a-fA-F-]{36})\.parquet$",
        file.name
    )

    if match:

        date, team, uuid = match.groups()

        gps_players.add(uuid.lower())
        gps_dates.append(pd.to_datetime(date))

gps_start = min(gps_dates)
gps_end = max(gps_dates)

print("\nGPS REFERENCE")
print("Players:", len(gps_players))
print("Date range:", gps_start.date(), "to", gps_end.date())

# --------------------------------------------------
# INSPECT SUBJECTIVE CSV FILES
# --------------------------------------------------

results = []

for file in ROOT.rglob("*.csv"):

    try:
        df = pd.read_csv(file)

        print("\n" + "=" * 75)
        print("DATASET:", file.name)
        print("=" * 75)

        print("Shape:", df.shape)
        print("Columns:", list(df.columns))

        player_col = next(
            (
                c for c in df.columns
                if c.lower() in [
                    "player_name",
                    "player_id",
                    "player",
                    "subject_id"
                ]
            ),
            None
        )

        date_col = next(
            (
                c for c in df.columns
                if c.lower() in [
                    "timestamp",
                    "date",
                    "datetime",
                    "time"
                ]
            ),
            None
        )

        matched_players = 0
        date_start = None
        date_end = None

        if player_col:

            ids = (
                df[player_col]
                .astype(str)
                .str.extract(
                    r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-"
                    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
                    r"[0-9a-fA-F]{12})"
                )[0]
                .str.lower()
            )

            unique_ids = set(ids.dropna())

            matched_players = len(
                unique_ids.intersection(gps_players)
            )

            print("Unique players:", len(unique_ids))
            print("GPS-matched players:", matched_players)

        else:
            print("Player column: Not identified")

        if date_col:

            dates = pd.to_datetime(
                df[date_col],
                dayfirst=True,
                errors="coerce"
            )

            valid = dates.dropna()

            if len(valid):

                date_start = valid.min()
                date_end = valid.max()

                overlap = (
                    (dates >= gps_start) &
                    (dates <= gps_end)
                ).sum()

                print("Date range:", date_start, "to", date_end)
                print("Records within GPS period:", overlap)

        else:
            print("Date column: Not identified")

        print("\nSample:")
        print(df.head(3).to_string(index=False))

        results.append({

            "dataset": str(file),

            "records": len(df),

            "columns": len(df.columns),

            "player_column": player_col,

            "date_column": date_col,

            "matched_gps_players": matched_players,

            "date_start": str(date_start),

            "date_end": str(date_end)

        })

    except Exception as e:

        print("ERROR:", file, e)

# --------------------------------------------------
# SAVE SUMMARY
# --------------------------------------------------

report = pd.DataFrame(results)

report.to_csv(
    OUTPUT / "multimodal_compatibility_report.csv",
    index=False
)

print("\n" + "=" * 75)
print("MULTIMODAL INVESTIGATION COMPLETE")
print("=" * 75)

print(report.to_string(index=False))

print("\nReport saved:")
print(OUTPUT / "multimodal_compatibility_report.csv")

print("\nNo original datasets modified.")
