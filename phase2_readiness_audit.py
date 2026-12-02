
import os
import json
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path.home() / "football-injury-ai"
DATA = ROOT / "datasets_80GB"

report = []

def log(*args):
    x = " ".join(str(a) for a in args)
    print(x)
    report.append(x)

log("=" * 75)
log("FOOTBALLAI - PHASE 2 READINESS AUDIT")
log("=" * 75)

# ------------------------------------------------
# 1. PARQUET INVENTORY
# ------------------------------------------------

log("\n[1] PARQUET INVENTORY")

gps = DATA / "gps_tracking"

all_files = list(gps.rglob("*.parquet"))

raw_files = [
    f for f in all_files
    if "2020" in f.relative_to(gps).parts
]

processed_files = [
    f for f in all_files
    if f not in raw_files
]

log("Total Parquet:", len(all_files))
log("Raw candidate files:", len(raw_files))
log("Other/processed files:", len(processed_files))

log("\n[2] PROCESSED FILE INSPECTION")

for f in processed_files:
    log("\nFILE: " + str(f.relative_to(ROOT)))

    try:
        pf = pq.ParquetFile(f)

        log("Rows: " + str(pf.metadata.num_rows))
        log("Columns: " + str(pf.schema.names))

    except Exception as e:
        log("ERROR: " + str(e))

# ------------------------------------------------
# 2. RAW SCHEMA CHECK
# ------------------------------------------------

log("\n[3] RAW FILE SCHEMA CHECK")

for f in raw_files[:5]:

    log("\nFILE: " + str(f.name))

    try:
        pf = pq.ParquetFile(f)

        log("Rows: " + str(pf.metadata.num_rows))
        log("Columns: " + str(pf.schema.names))

        log("Date from filename: " + f.name[:10])

    except Exception as e:
        log("ERROR: " + str(e))

# ------------------------------------------------
# 3. INJURY DATA
# ------------------------------------------------

log("\n[4] INJURY DATA DIRECTORY")

for folder_name in [
    "injury_data",
    "training",
    "validation",
    "soccermon",
    "processed"
]:

    folder = DATA / folder_name

    log("\nFOLDER: " + folder_name)

    if not folder.exists():
        log("NOT FOUND")
        continue

    files = list(folder.rglob("*"))

    files = [
        f for f in files
        if f.is_file()
    ]

    log("File count: " + str(len(files)))

    for f in files[:25]:

        log(
            str(f.relative_to(ROOT))
            + " | "
            + str(round(f.stat().st_size / (1024**2), 2))
            + " MB"
        )

# ------------------------------------------------
# 4. EXISTING ML CODE
# ------------------------------------------------

log("\n[5] EXISTING MACHINE LEARNING CODE")

for f in [
    ROOT / "backend/ml/train.py",
    ROOT / "backend/services/prediction_service.py",
    ROOT / "backend/main.py",
    ROOT / "backend/requirements.txt"
]:

    log("\nFILE: " + str(f.relative_to(ROOT)))

    if f.exists():

        try:
            content = f.read_text(errors="replace")

            log(content[:7000])

        except Exception as e:
            log("READ ERROR: " + str(e))

    else:
        log("NOT FOUND")

# ------------------------------------------------
# 5. FEATURE FILE VALIDATION
# ------------------------------------------------

log("\n[6] EXISTING FEATURE FILE VALIDATION")

feature_files = [
    gps / "2020-07-22-TeamB-IMU-Aggregated.parquet",
    gps / "multimodal_engineered_features.parquet",
    gps / "multimodal_gps_imu.parquet",
    gps / "derived_features" / "teamB_movement_features.parquet"
]

for f in feature_files:

    if not f.exists():
        continue

    log("\nFEATURE: " + f.name)

    try:

        pf = pq.ParquetFile(f)

        log("Rows: " + str(pf.metadata.num_rows))
        log("Schema: " + str(pf.schema.names))

        sample = pd.read_parquet(f).head(3)

        log("Sample:")
        log(sample.to_string(index=False))

    except Exception as e:
        log("ERROR: " + str(e))

# ------------------------------------------------
# 6. SAVE REPORT
# ------------------------------------------------

output = ROOT / "documentation"
output.mkdir(exist_ok=True)

report_file = output / "phase2_readiness_audit.txt"

report_file.write_text("\n".join(report))

log("\n" + "=" * 75)
log("AUDIT FINISHED")
log("REPORT: " + str(report_file))
log("=" * 75)

