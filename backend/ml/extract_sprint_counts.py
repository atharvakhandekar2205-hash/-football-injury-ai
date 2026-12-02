"""
Stream-extract provisional sprint bout counts from raw GPS parquet files.

Reads only ['time', 'speed'] one file at a time (never loading the 26 GB dataset
into memory) and outputs a derived summary CSV at backend/data/derived_sprint_counts.csv
without modifying any raw datasets or existing preprocessing outputs.
"""

from __future__ import annotations

import concurrent.futures
import glob
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BASE_DIR = Path(__file__).resolve().parents[2]
PARQUET_ROOT = BASE_DIR / "datasets_80GB" / "gps_tracking" / "2020"
OUT_CSV = BASE_DIR / "backend" / "data" / "derived_sprint_counts.csv"

FILENAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})-(TeamB-[0-9a-f-]+)\.parquet$")


def count_sustained_bouts(mask: np.ndarray, min_len: int = 10) -> int:
    """Count contiguous True runs in a boolean array with length >= min_len."""
    if len(mask) == 0 or not np.any(mask):
        return 0
    padded = np.concatenate(([False], mask, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    lengths = ends - starts
    return int(np.sum(lengths >= min_len))


def process_one_file(file_path_str: str) -> dict | None:
    path = Path(file_path_str)
    match = FILENAME_RE.match(path.name)
    if not match:
        return None
    date_str, player_name = match.group(1), match.group(2)

    table = pq.read_table(path, columns=["time", "speed"])
    df = table.to_pandas()
    if df.empty:
        return {
            "player_name": player_name,
            "date": date_str,
            "sprint_count": 0,
            "sprint_entries": 0,
            "hsr_bout_count": 0,
            "sprint_samples_10hz": 0,
        }

    # Average repeated samples at identical timestamps, matching pipeline QC notes
    speeds = df.groupby("time", sort=False)["speed"].mean().to_numpy(dtype=np.float64)
    speeds = np.nan_to_num(speeds, nan=0.0)

    sprint_mask = speeds >= 7.0
    hsr_mask = speeds >= 5.5

    return {
        "player_name": player_name,
        "date": date_str,
        "sprint_count": count_sustained_bouts(sprint_mask, min_len=10),
        "sprint_entries": count_sustained_bouts(sprint_mask, min_len=1),
        "hsr_bout_count": count_sustained_bouts(hsr_mask, min_len=10),
        "sprint_samples_10hz": int(np.sum(sprint_mask)),
    }


def main() -> None:
    files = sorted(glob.glob(str(PARQUET_ROOT / "**" / "*.parquet"), recursive=True))
    print(f"Discovered {len(files)} parquet files for streaming sprint extraction...")
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        for res in executor.map(process_one_file, files):
            if res is not None:
                rows.append(res)

    out_df = pd.DataFrame(rows).sort_values(["player_name", "date"]).reset_index(drop=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)
    print(
        f"Saved {len(out_df)} rows to {OUT_CSV} | "
        f"Total sustained sprints (>=1s): {int(out_df['sprint_count'].sum())} | "
        f"Total sprint entries: {int(out_df['sprint_entries'].sum())}"
    )


if __name__ == "__main__":
    main()
