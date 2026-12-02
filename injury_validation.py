from pathlib import Path
import pandas as pd
import re
import json
from collections import Counter

ROOT = Path.cwd()
GPS = ROOT / "datasets_80GB/gps_tracking"
INJURY = ROOT / "datasets_80GB/soccermon/extracted/subjective/injury/injury.csv"

print("\n" + "="*75)
print("FOOTBALLAI — INJURY LABEL VALIDATION")
print("="*75)

# 1. Load genuine injury records
inj = pd.read_csv(INJURY)
inj["timestamp"] = pd.to_datetime(
    inj["timestamp"], dayfirst=True, errors="coerce"
)
inj["team"] = inj["player_name"].str.extract(r"^(Team[A-Z])")

print("\n1. INJURY DATASET")
print("Total injury records:", len(inj))
print("Unique injured players:", inj["player_name"].nunique())
print("Invalid dates:", inj["timestamp"].isna().sum())
print("Date range:", inj["timestamp"].min(), "to", inj["timestamp"].max())

print("\nInjuries by team:")
print(inj["team"].value_counts(dropna=False))

print("\nInjuries by date:")
print(inj.groupby(inj["timestamp"].dt.to_period("M")).size().to_string())

print("\nInjury types:")
for value, count in inj["type"].value_counts().items():
    print(count, value)

print("\nInjuries per player:")
print(inj.groupby("player_name").size().sort_values(ascending=False).to_string())

# 2. Discover raw GPS files using filename pattern
pattern = re.compile(
    r"(\d{4}-\d{2}-\d{2})-(Team[A-Z])-([0-9a-fA-F-]{36})\.parquet$"
)

gps_records = []

for p in GPS.rglob("*.parquet"):
    match = pattern.search(p.name)
    if match:
        date, team, player_id = match.groups()
        gps_records.append({
            "date": pd.Timestamp(date),
            "team": team,
            "player_name": f"{team}-{player_id}",
            "file": str(p)
        })

gps = pd.DataFrame(gps_records)

print("\n2. RAW GPS COVERAGE")
print("Raw GPS files:", len(gps))

if len(gps):
    print("GPS date range:", gps["date"].min(), "to", gps["date"].max())
    print("GPS players:", gps["player_name"].nunique())
    print("GPS files by team:")
    print(gps["team"].value_counts().to_string())

# 3. Match injury players against GPS players
gps_players = set(gps["player_name"]) if len(gps) else set()
inj["has_gps"] = inj["player_name"].isin(gps_players)

print("\n3. PLAYER MATCHING")
print("Injury records belonging to GPS players:", int(inj["has_gps"].sum()))
print("Injury records without GPS player match:", int((~inj["has_gps"]).sum()))
print("Unique injured players with GPS:", inj.loc[inj["has_gps"], "player_name"].nunique())

team_b_inj = inj[inj["team"] == "TeamB"]
print("\nTeam B injury records:", len(team_b_inj))
print("Team B injury records with GPS player match:", int(team_b_inj["has_gps"].sum()))

# 4. Match exact injury dates against GPS recording dates
gps_days = set(zip(gps["player_name"], gps["date"])) if len(gps) else set()

inj["exact_gps_date"] = [
    (r.player_name, r.timestamp) in gps_days
    if pd.notna(r.timestamp) else False
    for r in inj.itertuples()
]
team_b_inj = inj[inj["team"] == "TeamB"].copy()

print("\n4. EXACT DATE OVERLAP")
print("Injury records on a GPS recording date:", int(inj["exact_gps_date"].sum()))
print("Team B injury records on a GPS recording date:",
      int(team_b_inj["exact_gps_date"].sum()))

# 5. Check GPS coverage before each injury
def gps_days_before(row, window):
    if pd.isna(row.timestamp):
        return 0
    dates = gps.loc[
        (gps["player_name"] == row.player_name) &
        (gps["date"] < row.timestamp) &
        (gps["date"] >= row.timestamp - pd.Timedelta(days=window)),
        "date"
    ]
    return dates.nunique()

for window in [7, 14, 28]:
    inj[f"gps_days_before_{window}d"] = inj.apply(
        lambda r: gps_days_before(r, window), axis=1
    )

print("\n5. GPS COVERAGE BEFORE INJURY")
for window in [7, 14, 28]:
    col = f"gps_days_before_{window}d"
    print(f"Injury records with at least one GPS day in previous {window} days:",
          int((inj[col] > 0).sum()))

team_b_inj = inj[inj["team"] == "TeamB"].copy()

print("\nTeam B detailed injury records:")
cols = [
    "player_name", "type", "timestamp", "has_gps",
    "exact_gps_date", "gps_days_before_7d",
    "gps_days_before_14d", "gps_days_before_28d"
]
print(team_b_inj[cols].sort_values("timestamp").to_string(index=False))

# 6. Save compact validation report
report = ROOT / "documentation"
report.mkdir(exist_ok=True)

out = report / "injury_validation_report.csv"
inj.to_csv(out, index=False)

print("\nReport saved:", out)
print("\nVALIDATION FINISHED")
