import pandas as pd
import json
import re

from pathlib import Path
from collections import defaultdict
from datetime import timedelta

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("datasets_80GB")

INJURY_FILE = (
    ROOT / "soccermon/extracted/subjective/injury/injury.csv"
)

GPS_ROOT = ROOT / "gps_tracking"

OUTPUT = Path("documentation/injury_investigation")

OUTPUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. LOAD INJURY DATA
# ============================================================

print("\nLoading injury dataset...")

inj = pd.read_csv(INJURY_FILE)

inj["injury_date"] = pd.to_datetime(
    inj["timestamp"],
    format="%d.%m.%Y",
    errors="coerce"
)

inj["player_uuid"] = (
    inj["player_name"]
    .astype(str)
    .str.extract(
        r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{12})"
    )[0]
    .str.lower()
)

# ============================================================
# 2. SCAN GPS FILES
# ============================================================

print("Scanning GPS files...")

gps_files = list(GPS_ROOT.rglob("*.parquet"))

gps_records = []

player_dates = defaultdict(set)

uuid_to_player = {}

for file in gps_files:

    match = re.search(
        r"(\d{4}-\d{2}-\d{2})-"
        r"(Team[A-Z])-"
        r"([0-9a-fA-F-]{36})\.parquet$",
        file.name
    )

    if not match:
        continue

    date_str, team, uuid = match.groups()

    date = pd.to_datetime(
        date_str,
        errors="coerce"
    )

    if pd.isna(date):
        continue

    uuid = uuid.lower()

    player_id = f"{team}-{uuid}"

    player_dates[uuid].add(date.date())

    uuid_to_player[uuid] = player_id

    gps_records.append({
        "date": date.date(),
        "team": team,
        "uuid": uuid,
        "player_id": player_id,
        "file": str(file)
    })

gps = pd.DataFrame(gps_records)

# ============================================================
# 3. PLAYER MATCHING
# ============================================================

print("Investigating player matching...")

inj["matched_player_id"] = (
    inj["player_uuid"].map(uuid_to_player)
)

inj["player_matched"] = (
    inj["matched_player_id"].notna()
)

inj["exact_date_match"] = False

inj["gps_days_previous_7"] = 0
inj["gps_days_previous_14"] = 0
inj["gps_days_previous_28"] = 0

# ============================================================
# 4. DATE ALIGNMENT
# ============================================================

for idx, row in inj.iterrows():

    uuid = row["player_uuid"]
    date = row["injury_date"]

    if pd.isna(uuid) or pd.isna(date):
        continue

    available_dates = player_dates.get(uuid, set())

    injury_date = date.date()

    inj.at[idx, "exact_date_match"] = (
        injury_date in available_dates
    )

    for window in [7, 14, 28]:

        start = injury_date - timedelta(days=window)

        coverage = sum(
            1 for d in available_dates
            if start < d < injury_date
        )

        inj.at[
            idx, f"gps_days_previous_{window}"
        ] = coverage

# ============================================================
# 5. INJURY PLAYER REPORT
# ============================================================

player_report = (
    inj.groupby(
        ["player_name", "player_uuid"],
        dropna=False
    )
    .agg(
        injury_records=("timestamp", "count"),
        first_injury=("injury_date", "min"),
        last_injury=("injury_date", "max"),
        matched=("player_matched", "max"),
        exact_date_matches=("exact_date_match", "sum")
    )
    .reset_index()
)

player_report.to_csv(
    OUTPUT / "injury_player_matching_report.csv",
    index=False
)

# ============================================================
# 6. INJURY DATE ALIGNMENT REPORT
# ============================================================

inj.to_csv(
    OUTPUT / "injury_date_alignment_report.csv",
    index=False
)

# ============================================================
# 7. INJURY EVENT SUMMARY
# ============================================================

event_summary = (
    inj.groupby(
        ["type"],
        dropna=False
    )
    .agg(
        total_records=("timestamp", "count"),
        unique_players=("player_uuid", "nunique"),
        first_date=("injury_date", "min"),
        last_date=("injury_date", "max")
    )
    .reset_index()
)

event_summary.to_csv(
    OUTPUT / "injury_event_summary.csv",
    index=False
)

# ============================================================
# 8. FEASIBILITY REPORT
# ============================================================

matched = inj["player_matched"].sum()

exact = inj["exact_date_match"].sum()

prior_7 = (
    inj["gps_days_previous_7"] > 0
).sum()

prior_14 = (
    inj["gps_days_previous_14"] > 0
).sum()

prior_28 = (
    inj["gps_days_previous_28"] > 0
).sum()

summary = {

    "injury_records": len(inj),

    "unique_injured_players": int(
        inj["player_uuid"].nunique()
    ),

    "gps_files": len(gps),

    "gps_players": int(
        gps["uuid"].nunique()
    ),

    "gps_date_range": {
        "start": str(gps["date"].min()),
        "end": str(gps["date"].max())
    },

    "injury_date_range": {
        "start": str(inj["injury_date"].min()),
        "end": str(inj["injury_date"].max())
    },

    "matched_injury_records": int(matched),

    "unmatched_injury_records": int(
        len(inj) - matched
    ),

    "exact_date_matches": int(exact),

    "injuries_with_previous_7_day_gps": int(
        prior_7
    ),

    "injuries_with_previous_14_day_gps": int(
        prior_14
    ),

    "injuries_with_previous_28_day_gps": int(
        prior_28
    ),

    "injury_team_distribution": (
        inj["player_name"]
        .astype(str)
        .str.extract(r"^(Team[A-Z])")[0]
        .value_counts()
        .to_dict()
    ),

    "gps_team_distribution": (
        gps["team"].value_counts().to_dict()
    )
}

with open(
    OUTPUT / "injury_label_feasibility_report.json",
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        default=str
    )

# ============================================================
# 9. PRINT RESULTS
# ============================================================

print("\n" + "=" * 65)
print("INJURY DATASET INVESTIGATION")
print("=" * 65)

for key, value in summary.items():

    print(f"\n{key}: {value}")

print("\n" + "=" * 65)

print("OUTPUT FILES")

for file in OUTPUT.iterdir():

    print(file)

print("\nInvestigation completed.")
print("No original datasets modified.")
