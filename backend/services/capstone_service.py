"""
Capstone dataset aggregation, streaming parquet inspection, and quality service.

Never loads the 26 GB raw parquet dataset into memory. Uses pre-aggregated daily
player features plus mtime-cached derived summaries and single-file pyarrow
streaming for session telemetry inspection.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Optional

from fastapi import HTTPException
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
DATA_DIR = BACKEND_DIR / "data"

FEATURE_FILE = DATA_DIR / "daily_player_features.csv"
SPRINT_FILE = DATA_DIR / "derived_sprint_counts.csv"
QUALITY_FILE = DATA_DIR / "data_quality_report.json"
SUMMARY_FILE = DATA_DIR / "pipeline_summary.json"

GPS_DIR = PROJECT_ROOT / "datasets_80GB" / "gps_tracking"
GPS_2020_DIR = GPS_DIR / "2020"
COMPLETENESS_FILE = GPS_DIR / "player_completeness_summary.csv"
PLAYER_QUALITY_FILE = GPS_DIR / "player_quality_report.csv"
IMU_QUALITY_FILE = GPS_DIR / "imu_quality_summary.csv"
PHASE2_SUMMARY_FILE = (
    PROJECT_ROOT / "datasets_80GB" / "phase2_outputs" / "player_workload_summary.csv"
)
INJURY_ALIGNMENT_FILE = (
    PROJECT_ROOT
    / "datasets_80GB"
    / "phase5_injury_alignment"
    / "player_injury_alignment_summary.csv"
)

PLAYER_NAME_RE = re.compile(r"^TeamB-[0-9a-f-]+$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

WORKLOAD_METHODOLOGY_NOTE = (
    "Distance, speed zones (provisional >=5.5 m/s high-speed, >=7.0 m/s sprint), "
    "7-day/28-day rolling distance ratios, and IMU/gyro magnitudes are GPS/IMU-derived "
    "external workload proxies. They are not clinically validated internal training-load "
    "measurements (such as validated session-RPE or physiological strain) and are not "
    "injury risk predictions."
)

_CACHE: dict[str, Any] = {
    "features_mtime": None,
    "sprint_mtime": None,
    "features_df": None,
}


def _clean_float(val: Any, digits: Optional[int] = None) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, digits) if digits is not None else f


def _short_player_label(player_name: str, index: int) -> str:
    uuid_part = player_name.replace("TeamB-", "")
    return f"Player {index:02d} · {uuid_part[:8]}"


def _player_index_map(player_names: list[str]) -> dict[str, int]:
    return {name: idx + 1 for idx, name in enumerate(sorted(player_names))}


def load_features_df() -> pd.DataFrame:
    if not FEATURE_FILE.exists():
        raise HTTPException(
            status_code=503,
            detail="Dataset features (daily_player_features.csv) have not been generated",
        )

    f_mtime = FEATURE_FILE.stat().st_mtime
    s_mtime = SPRINT_FILE.stat().st_mtime if SPRINT_FILE.exists() else None

    if (
        _CACHE["features_df"] is not None
        and _CACHE["features_mtime"] == f_mtime
        and _CACHE["sprint_mtime"] == s_mtime
    ):
        return _CACHE["features_df"].copy()

    try:
        df = pd.read_csv(FEATURE_FILE)
        df["date"] = df["date"].astype(str)
        df["player_uuid"] = df["player_name"].astype(str).str.replace("TeamB-", "", regex=False)

        if SPRINT_FILE.exists():
            sprint_df = pd.read_csv(SPRINT_FILE)
            sprint_df["date"] = sprint_df["date"].astype(str)
            df = df.merge(
                sprint_df[
                    [
                        "player_name",
                        "date",
                        "sprint_count",
                        "sprint_entries",
                        "hsr_bout_count",
                        "sprint_samples_10hz",
                    ]
                ],
                on=["player_name", "date"],
                how="left",
            )
        else:
            df["sprint_count"] = None
            df["sprint_entries"] = None
            df["hsr_bout_count"] = None
            df["sprint_samples_10hz"] = None

        _CACHE["features_df"] = df
        _CACHE["features_mtime"] = f_mtime
        _CACHE["sprint_mtime"] = s_mtime
        return df.copy()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not read feature data: {exc}") from exc


def load_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def load_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def get_summary_payload() -> dict[str, Any]:
    df = load_features_df()
    pipeline = load_json_safe(SUMMARY_FILE)
    quality = load_json_safe(QUALITY_FILE)

    return {
        "status": "connected",
        "records": int(len(df)),
        "daily_player_records": int(len(df)),
        "players": int(df["player_name"].nunique()) if "player_name" in df else 0,
        "total_players": int(df["player_name"].nunique()) if "player_name" in df else 0,
        "parquet_files_found": quality.get("parquet_files_found", int(len(df))),
        "raw_rows_read": quality.get("raw_rows_read"),
        "timestamp_level_rows": quality.get("timestamp_level_rows"),
        "gps_dropout_fraction": quality.get("gps_dropout_fraction"),
        "gps_dropout_rows": quality.get("gps_dropout_rows"),
        "date_min": str(df["date"].min()) if "date" in df else None,
        "date_max": str(df["date"].max()) if "date" in df else None,
        "date_range": {
            "start": str(df["date"].min()) if "date" in df else None,
            "end": str(df["date"].max()) if "date" in df else None,
        },
        "columns": list(df.columns),
        "sprint_counts_available": bool(SPRINT_FILE.exists()),
        "pipeline": pipeline,
        "active_model": "NOT TRAINED — validated injury labels required",
        "model_status": "NOT TRAINED — validated injury labels required",
        "model_trained": False,
        "model_accuracy": None,
        "risk_categories_available": False,
        "workload_forecasting_models_available": True,
    }


def _build_player_records() -> list[dict[str, Any]]:
    df = load_features_df()
    if df.empty or "player_name" not in df:
        return []

    comp_df = load_csv_safe(COMPLETENESS_FILE)
    comp_map = (
        comp_df.set_index("player_id").to_dict(orient="index")
        if not comp_df.empty and "player_id" in comp_df
        else {}
    )

    pqual_df = load_csv_safe(PLAYER_QUALITY_FILE)
    pqual_map = (
        pqual_df.set_index("player_id").to_dict(orient="index")
        if not pqual_df.empty and "player_id" in pqual_df
        else {}
    )

    p2_df = load_csv_safe(PHASE2_SUMMARY_FILE)
    p2_map = (
        p2_df.set_index("player_name").to_dict(orient="index")
        if not p2_df.empty and "player_name" in p2_df
        else {}
    )

    player_names = sorted(df["player_name"].astype(str).unique().tolist())
    index_map = _player_index_map(player_names)

    results = []
    for name in player_names:
        group = df[df["player_name"].astype(str) == name].sort_values("date")
        uuid_part = name.replace("TeamB-", "")
        comp = comp_map.get(uuid_part, {})
        pqual = pqual_map.get(uuid_part, {})
        p2 = p2_map.get(name, {})

        hr_valid_mask = (group["heart_rate_valid_fraction"] > 0) & (group["mean_heart_rate"] > 0)
        hr_valid_days = int(hr_valid_mask.sum())
        mean_hr_valid = (
            _clean_float(group.loc[hr_valid_mask, "mean_heart_rate"].mean(), 1)
            if hr_valid_days > 0
            else None
        )

        sprint_days = int((group["sprint_distance_m"].fillna(0) > 0).sum())
        has_sprint_count = "sprint_count" in group and group["sprint_count"].notna().any()
        total_sprint_count = (
            int(group["sprint_count"].fillna(0).sum()) if has_sprint_count else None
        )
        total_sprint_entries = (
            int(group["sprint_entries"].fillna(0).sum())
            if "sprint_entries" in group and group["sprint_entries"].notna().any()
            else None
        )

        latest = group.iloc[-1]
        recording_days = int(len(group))
        active_period_days = int(comp["active_period_days"]) if "active_period_days" in comp else None
        missing_days = int(comp["missing_days"]) if "missing_days" in comp else None
        active_cov = (
            _clean_float(comp.get("active_coverage_percentage"), 2)
            if comp
            else None
        )
        global_cov = (
            _clean_float(comp.get("global_coverage_percentage"), 2)
            if comp
            else None
        )

        idx = index_map[name]
        results.append(
            {
                "player_index": idx,
                "player_name": name,
                "player_uuid": uuid_part,
                "short_label": _short_player_label(name, idx),
                "team": "TeamB",
                "recording_days": recording_days,
                "total_sessions": int(comp.get("total_sessions", recording_days)) if comp else recording_days,
                "first_recording": str(comp.get("first_recording", group["date"].min())),
                "last_recording": str(comp.get("last_recording", group["date"].max())),
                "active_period_days": active_period_days,
                "missing_days": missing_days,
                "active_coverage_percentage": active_cov,
                "global_coverage_percentage": global_cov,
                "availability_tier": (
                    "High (>=55%)"
                    if (active_cov or 0) >= 55
                    else "Moderate (45-54%)"
                    if (active_cov or 0) >= 45
                    else "Lower (<45%)"
                ),
                "total_observations": int(pqual["total_records"]) if "total_records" in pqual else int(group["observations"].sum()),
                "gps_missing_percentage": _clean_float(
                    pqual.get("gps_missing_percentage", group["gps_dropout_fraction"].mean() * 100), 2
                ),
                "hr_valid_percentage": _clean_float(
                    pqual.get("hr_percentage", group["heart_rate_valid_fraction"].mean() * 100), 2
                ),
                "hr_valid_days": hr_valid_days,
                "mean_heart_rate": mean_hr_valid,
                "total_distance_m": _clean_float(group["total_distance_m"].fillna(0).sum(), 1),
                "mean_daily_distance_m": _clean_float(group["total_distance_m"].mean(), 1),
                "high_speed_distance_m": _clean_float(group["high_speed_distance_m"].fillna(0).sum(), 1),
                "sprint_distance_m": _clean_float(group["sprint_distance_m"].fillna(0).sum(), 1),
                "sprint_days": sprint_days,
                "sprint_count": total_sprint_count,
                "sprint_entries": total_sprint_entries,
                "mean_speed_m_s": _clean_float(group["mean_speed_m_s"].mean(), 3),
                "max_speed_m_s": _clean_float(group["max_speed_m_s"].max(), 3),
                "mean_session_duration_min": _clean_float(group["session_duration_min"].mean(), 1),
                "total_duration_min": _clean_float(group["session_duration_min"].fillna(0).sum(), 1),
                "total_player_load_proxy": _clean_float(p2.get("player_load"), 1) if p2 else None,
                "mean_daily_player_load_proxy": _clean_float(p2.get("mean_daily_player_load"), 1) if p2 else None,
                "mean_imu_magnitude": _clean_float(group["mean_imu_magnitude"].mean(), 4),
                "mean_gyro_magnitude": _clean_float(group["mean_gyro_magnitude"].mean(), 4),
                "latest_session_date": str(latest["date"]),
                "latest_acute_7d_distance_m": _clean_float(latest.get("acute_7d_distance_m"), 1),
                "latest_chronic_28d_distance_m": _clean_float(latest.get("chronic_28d_distance_m"), 1),
                "latest_acwr": _clean_float(latest.get("acute_chronic_ratio"), 3),
            }
        )

    return results


def get_players_filtered(
    search: Optional[str] = None,
    availability: Optional[str] = None,
    min_recording_days: Optional[int] = None,
    sort_by: str = "recording_days",
    order: str = "desc",
) -> dict[str, Any]:
    players = _build_player_records()

    if search:
        q = search.strip().lower()
        players = [
            p
            for p in players
            if q in p["player_name"].lower()
            or q in p["short_label"].lower()
            or q in p["player_uuid"].lower()
        ]

    if availability and availability != "all":
        avail_lower = availability.lower()
        if avail_lower == "high":
            players = [p for p in players if (p["active_coverage_percentage"] or 0) >= 55]
        elif avail_lower == "moderate":
            players = [p for p in players if 45 <= (p["active_coverage_percentage"] or 0) < 55]
        elif avail_lower == "lower":
            players = [p for p in players if (p["active_coverage_percentage"] or 0) < 45]

    if min_recording_days is not None:
        players = [p for p in players if p["recording_days"] >= min_recording_days]

    valid_sort_keys = {
        "recording_days",
        "total_distance_m",
        "mean_daily_distance_m",
        "high_speed_distance_m",
        "sprint_distance_m",
        "sprint_count",
        "max_speed_m_s",
        "mean_speed_m_s",
        "active_coverage_percentage",
        "player_index",
    }
    key = sort_by if sort_by in valid_sort_keys else "recording_days"
    reverse = order.lower() != "asc"
    players.sort(key=lambda p: (p.get(key) is not None, p.get(key) or 0), reverse=reverse)

    return {
        "players": players,
        "count": len(players),
        "total_squad_players": 20,
        "methodology_note": WORKLOAD_METHODOLOGY_NOTE,
    }


def get_player_detail(player_name: str) -> dict[str, Any]:
    players = _build_player_records()
    player = next(
        (
            p
            for p in players
            if p["player_name"] == player_name or p["player_uuid"] == player_name
        ),
        None,
    )
    if not player:
        raise HTTPException(status_code=404, detail=f"Player '{player_name}' not found")

    df = load_features_df()
    pdf = df[df["player_name"] == player["player_name"]].sort_values("date").copy()

    # Weekly summary for this player
    pdf["dt"] = pd.to_datetime(pdf["date"])
    iso = pdf["dt"].dt.isocalendar()
    pdf["week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)

    weekly_rows = []
    for week, wg in pdf.groupby("week", sort=True):
        hr_mask = (wg["heart_rate_valid_fraction"] > 0) & (wg["mean_heart_rate"] > 0)
        weekly_rows.append(
            {
                "week": str(week),
                "week_start": str(wg["date"].min()),
                "sessions": int(len(wg)),
                "total_distance_m": _clean_float(wg["total_distance_m"].sum(), 1),
                "high_speed_distance_m": _clean_float(wg["high_speed_distance_m"].sum(), 1),
                "sprint_distance_m": _clean_float(wg["sprint_distance_m"].sum(), 1),
                "sprint_count": int(wg["sprint_count"].fillna(0).sum())
                if "sprint_count" in wg and wg["sprint_count"].notna().any()
                else None,
                "max_speed_m_s": _clean_float(wg["max_speed_m_s"].max(), 3),
                "mean_speed_m_s": _clean_float(wg["mean_speed_m_s"].mean(), 3),
                "duration_min": _clean_float(wg["session_duration_min"].sum(), 1),
                "mean_heart_rate": _clean_float(wg.loc[hr_mask, "mean_heart_rate"].mean(), 1)
                if hr_mask.any()
                else None,
            }
        )

    sessions = pdf.drop(columns=["dt", "week"]).replace({np.nan: None}).to_dict(orient="records")

    return {
        "profile": player,
        "weekly_summary": weekly_rows,
        "sessions": sessions,
        "session_count": len(sessions),
        "methodology_note": WORKLOAD_METHODOLOGY_NOTE,
    }


def get_performance_overview() -> dict[str, Any]:
    players = _build_player_records()
    df = load_features_df()
    hr_valid = df[(df["heart_rate_valid_fraction"] > 0) & (df["mean_heart_rate"] > 0)]

    return {
        "squad_totals": {
            "players_tracked": len(players),
            "sessions_recorded": int(len(df)),
            "total_distance_km": _clean_float(df["total_distance_m"].sum() / 1000.0, 2),
            "mean_session_distance_m": _clean_float(df["total_distance_m"].mean(), 1),
            "total_high_speed_distance_km": _clean_float(df["high_speed_distance_m"].sum() / 1000.0, 2),
            "total_sprint_distance_km": _clean_float(df["sprint_distance_m"].sum() / 1000.0, 2),
            "total_sprint_count": int(df["sprint_count"].fillna(0).sum())
            if "sprint_count" in df and df["sprint_count"].notna().any()
            else None,
            "squad_mean_speed_m_s": _clean_float(df["mean_speed_m_s"].mean(), 3),
            "squad_max_speed_m_s": _clean_float(df["max_speed_m_s"].max(), 3),
            "squad_mean_heart_rate_valid_only": _clean_float(hr_valid["mean_heart_rate"].mean(), 1)
            if not hr_valid.empty
            else None,
            "hr_valid_session_count": int(len(hr_valid)),
            "hr_valid_session_percent": _clean_float(len(hr_valid) / max(len(df), 1) * 100, 1),
        },
        "players": sorted(players, key=lambda p: p["total_distance_m"] or 0, reverse=True),
        "cutoffs_note": {
            "high_speed_threshold_m_s": 5.5,
            "sprint_threshold_m_s": 7.0,
            "sprint_min_duration_s": 1.0,
            "status": "Provisional GPS thresholds; heart rate excludes values outside 40-230 bpm or zero-filled sessions.",
        },
    }


def get_workload_records(
    player_name: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    limit: Optional[int] = None,
) -> dict[str, Any]:
    df = load_features_df()
    if player_name and "player_name" in df:
        df = df[
            (df["player_name"].astype(str) == player_name)
            | (df["player_uuid"].astype(str) == player_name)
        ]
    if date_from:
        df = df[df["date"] >= date_from]
    if date_to:
        df = df[df["date"] <= date_to]
    df = df.sort_values(["date", "player_name"])
    if limit and limit > 0:
        df = df.tail(limit)
    return {
        "count": int(len(df)),
        "records": df.replace({np.nan: None}).to_dict(orient="records"),
        "methodology_note": WORKLOAD_METHODOLOGY_NOTE,
    }


def get_workload_analytics(
    player_names: Optional[list[str]] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> dict[str, Any]:
    df = load_features_df()
    all_players = _build_player_records()
    label_map = {p["player_name"]: p["short_label"] for p in all_players}

    if date_from:
        df = df[df["date"] >= date_from]
    if date_to:
        df = df[df["date"] <= date_to]

    if player_names:
        norm = {
            pn if pn.startswith("TeamB-") else f"TeamB-{pn}"
            for pn in player_names
            if pn.strip()
        }
        if norm:
            df = df[df["player_name"].isin(norm)]

    if df.empty:
        return {
            "daily_summary": [],
            "weekly_summary": [],
            "player_comparison": [],
            "methodology_note": WORKLOAD_METHODOLOGY_NOTE,
            "proxy_vs_validated": {
                "gps_derived_proxies": [
                    "Total GPS distance (m)",
                    "High-speed running distance (>=5.5 m/s, provisional)",
                    "Sprint distance & bout count (>=7.0 m/s, provisional)",
                    "7d / 28d rolling distance ratio (external ACWR proxy)",
                    "IMU & gyroscope mean magnitudes",
                ],
                "validated_clinical_measurements_missing": [
                    "Validated session-RPE / internal training load",
                    "Aligned medical injury outcomes during GPS collection window",
                    "Clinical/physiological fatigue biomarkers",
                ],
            },
        }

    df = df.sort_values(["date", "player_name"]).copy()
    df["dt"] = pd.to_datetime(df["date"])
    iso = df["dt"].dt.isocalendar()
    df["week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)

    daily_summary = []
    for dt_str, dg in df.groupby("date", sort=True):
        has_sc = "sprint_count" in dg and dg["sprint_count"].notna().any()
        daily_summary.append(
            {
                "date": str(dt_str),
                "active_players": int(dg["player_name"].nunique()),
                "mean_distance_m": _clean_float(dg["total_distance_m"].mean(), 1),
                "total_distance_m": _clean_float(dg["total_distance_m"].sum(), 1),
                "mean_hsr_m": _clean_float(dg["high_speed_distance_m"].mean(), 1),
                "mean_sprint_distance_m": _clean_float(dg["sprint_distance_m"].mean(), 1),
                "total_sprint_count": int(dg["sprint_count"].fillna(0).sum()) if has_sc else None,
                "mean_sprint_count": _clean_float(dg["sprint_count"].mean(), 2) if has_sc else None,
                "mean_acwr_proxy": _clean_float(dg["acute_chronic_ratio"].mean(), 3),
                "mean_duration_min": _clean_float(dg["session_duration_min"].mean(), 1),
            }
        )

    weekly_summary = []
    for week, wg in df.groupby("week", sort=True):
        has_sc = "sprint_count" in wg and wg["sprint_count"].notna().any()
        weekly_summary.append(
            {
                "week": str(week),
                "week_start": str(wg["date"].min()),
                "sessions": int(len(wg)),
                "active_players": int(wg["player_name"].nunique()),
                "total_distance_km": _clean_float(wg["total_distance_m"].sum() / 1000.0, 2),
                "mean_session_distance_m": _clean_float(wg["total_distance_m"].mean(), 1),
                "total_hsr_km": _clean_float(wg["high_speed_distance_m"].sum() / 1000.0, 2),
                "total_sprint_m": _clean_float(wg["sprint_distance_m"].sum(), 1),
                "total_sprint_count": int(wg["sprint_count"].fillna(0).sum()) if has_sc else None,
                "mean_acwr_proxy": _clean_float(wg["acute_chronic_ratio"].mean(), 3),
                "mean_duration_min": _clean_float(wg["session_duration_min"].mean(), 1),
            }
        )

    player_comparison = []
    for pname, pg in df.groupby("player_name", sort=True):
        has_sc = "sprint_count" in pg and pg["sprint_count"].notna().any()
        hr_mask = (pg["heart_rate_valid_fraction"] > 0) & (pg["mean_heart_rate"] > 0)
        player_comparison.append(
            {
                "player_name": str(pname),
                "short_label": label_map.get(str(pname), str(pname)),
                "sessions": int(len(pg)),
                "total_distance_km": _clean_float(pg["total_distance_m"].sum() / 1000.0, 2),
                "mean_daily_distance_m": _clean_float(pg["total_distance_m"].mean(), 1),
                "total_hsr_m": _clean_float(pg["high_speed_distance_m"].sum(), 1),
                "total_sprint_m": _clean_float(pg["sprint_distance_m"].sum(), 1),
                "total_sprint_count": int(pg["sprint_count"].fillna(0).sum()) if has_sc else None,
                "mean_speed_m_s": _clean_float(pg["mean_speed_m_s"].mean(), 3),
                "max_speed_m_s": _clean_float(pg["max_speed_m_s"].max(), 3),
                "mean_duration_min": _clean_float(pg["session_duration_min"].mean(), 1),
                "mean_heart_rate": _clean_float(pg.loc[hr_mask, "mean_heart_rate"].mean(), 1)
                if hr_mask.any()
                else None,
                "latest_acwr_proxy": _clean_float(pg["acute_chronic_ratio"].iloc[-1], 3),
            }
        )

    player_comparison.sort(key=lambda r: r["total_distance_km"] or 0, reverse=True)

    return {
        "daily_summary": daily_summary,
        "weekly_summary": weekly_summary,
        "player_comparison": player_comparison,
        "methodology_note": WORKLOAD_METHODOLOGY_NOTE,
        "proxy_vs_validated": {
            "gps_derived_proxies": [
                "Total GPS distance (m)",
                "High-speed running distance (>=5.5 m/s, provisional)",
                "Sprint distance & bout count (>=7.0 m/s, provisional)",
                "7d / 28d rolling distance ratio (external ACWR proxy)",
                "IMU & gyroscope mean magnitudes",
            ],
            "validated_clinical_measurements_missing": [
                "Validated session-RPE / internal training load",
                "Aligned medical injury outcomes during GPS collection window",
                "Clinical/physiological fatigue biomarkers",
            ],
        },
    }


def get_data_quality_payload() -> dict[str, Any]:
    if not QUALITY_FILE.exists():
        raise HTTPException(status_code=404, detail="Quality report not found")

    quality = load_json_safe(QUALITY_FILE)
    pipeline = load_json_safe(SUMMARY_FILE)
    df = load_features_df()

    imu_df = load_csv_safe(IMU_QUALITY_FILE)
    imu_summary = imu_df.iloc[0].to_dict() if not imu_df.empty else {}

    comp_df = load_csv_safe(COMPLETENESS_FILE)
    pqual_df = load_csv_safe(PLAYER_QUALITY_FILE)
    align_df = load_csv_safe(INJURY_ALIGNMENT_FILE)

    player_quality_rows = []
    if not comp_df.empty and not pqual_df.empty:
        merged = comp_df.merge(pqual_df, on="player_id", how="outer")
        for _, row in merged.sort_values("active_coverage_percentage", ascending=False).iterrows():
            player_quality_rows.append(
                {
                    "player_id": str(row.get("player_id")),
                    "player_name": f"TeamB-{row.get('player_id')}",
                    "recorded_days": int(row["recorded_days"]) if pd.notna(row.get("recorded_days")) else None,
                    "active_period_days": int(row["active_period_days"]) if pd.notna(row.get("active_period_days")) else None,
                    "missing_days": int(row["missing_days"]) if pd.notna(row.get("missing_days")) else None,
                    "active_coverage_percentage": _clean_float(row.get("active_coverage_percentage"), 2),
                    "total_records": int(row["total_records"]) if pd.notna(row.get("total_records")) else None,
                    "gps_missing_percentage": _clean_float(row.get("gps_missing_percentage"), 2),
                    "hr_percentage": _clean_float(row.get("hr_percentage"), 2),
                    "maximum_speed": _clean_float(row.get("maximum_speed"), 3),
                }
            )

    return {
        **quality,
        "dataset_info": {
            "dataset_name": "SoccerMon / TeamB GPS + IMU 2020 Dataset",
            "dataset_status": pipeline.get("dataset_status", "processed"),
            "parquet_files_found": quality.get("parquet_files_found", 1837),
            "raw_rows_read": quality.get("raw_rows_read"),
            "timestamp_level_rows": quality.get("timestamp_level_rows"),
            "daily_player_records": quality.get("daily_player_records", int(len(df))),
            "players": quality.get("players", 20),
            "date_min": quality.get("date_min"),
            "date_max": quality.get("date_max"),
        },
        "imu_statistics": {
            "sample_audit": {
                k: (_clean_float(v, 3) if isinstance(v, float) else int(v) if isinstance(v, (int, np.integer)) else v)
                for k, v in imu_summary.items()
            },
            "squad_mean_imu_magnitude": _clean_float(df["mean_imu_magnitude"].mean(), 4),
            "squad_mean_gyro_magnitude": _clean_float(df["mean_gyro_magnitude"].mean(), 4),
            "squad_mean_inst_acc_impulse": _clean_float(df["mean_inst_acc_impulse"].mean(), 4),
            "mean_suspicious_acceleration_fraction": _clean_float(
                df["suspicious_acceleration_fraction"].mean(), 4
            ),
        },
        "preprocessing_status": {
            "gps_aggregation_complete": True,
            "derived_sprint_counts_complete": SPRINT_FILE.exists(),
            "duplicate_timestamps_averaged": True,
            "gps_jump_filtering_applied": True,
            "hr_outlier_filtering_applied": True,
            "raw_files_preserved": True,
        },
        "injury_alignment_audit": {
            "aligned_players_checked": int(len(align_df)) if not align_df.empty else 0,
            "total_overlapping_gps_injury_dates": int(
                align_df["injury_dates_with_prior_gps"].sum()
                + align_df["injury_dates_with_future_gps"].sum()
                + align_df["injury_dates_with_same_day_gps"].sum()
            )
            if not align_df.empty
            else 0,
            "records": align_df.to_dict(orient="records") if not align_df.empty else [],
            "conclusion": (
                "No TeamB injury records overlap the 2020-06-01 to 2020-12-13 GPS window "
                "(recorded TeamB injuries occurred in Jan–Feb 2020 prior to GPS collection)."
            ),
        },
        "player_quality_breakdown": player_quality_rows,
    }


def stream_session_telemetry(player_name: str, date: str, bin_seconds: int = 10) -> dict[str, Any]:
    """
    Safely stream a single parquet file in batches using pyarrow without loading
    the 26 GB dataset into memory, returning downsampled telemetry bins.
    """
    if not PLAYER_NAME_RE.match(player_name):
        raise HTTPException(status_code=400, detail="Invalid player_name format")
    if not DATE_RE.match(date):
        raise HTTPException(status_code=400, detail="Invalid date format (expected YYYY-MM-DD)")

    month_dir = date[:7]
    filename = f"{date}-{player_name}.parquet"
    parquet_path = GPS_2020_DIR / month_dir / date / filename
    if not parquet_path.exists():
        parquet_path = GPS_2020_DIR / month_dir / filename
    if not parquet_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Parquet session file not found for {player_name} on {date}",
        )

    bin_seconds = max(1, min(int(bin_seconds), 60))
    pf = pq.ParquetFile(parquet_path)
    columns = ["time", "lat", "lon", "speed", "heart_rate", "signal_quality", "inst_acc_impulse"]
    available_cols = [c for c in columns if c in pf.schema_arrow.names]

    total_raw_rows = pf.metadata.num_rows
    bins: dict[int, dict[str, Any]] = {}

    for batch in pf.iter_batches(batch_size=100_000, columns=available_cols):
        bdf = batch.to_pandas()
        if bdf.empty:
            continue
        # Parse HH:MM:SS(.f) into seconds since midnight
        parts = bdf["time"].astype(str).str.split(":", expand=True)
        if parts.shape[1] < 3:
            continue
        sec = (
            parts[0].astype(float) * 3600.0
            + parts[1].astype(float) * 60.0
            + parts[2].astype(float)
        )
        bdf["bin_sec"] = (sec // bin_seconds).astype(int) * bin_seconds

        for bin_id, grp in bdf.groupby("bin_sec", sort=True):
            entry = bins.setdefault(
                int(bin_id),
                {
                    "time": str(grp["time"].iloc[0]),
                    "speed_sum": 0.0,
                    "speed_max": 0.0,
                    "hr_sum": 0.0,
                    "hr_cnt": 0,
                    "imp_sum": 0.0,
                    "lat_sum": 0.0,
                    "lon_sum": 0.0,
                    "gps_cnt": 0,
                    "cnt": 0,
                },
            )
            sp = grp["speed"].fillna(0.0).to_numpy(dtype=np.float64)
            entry["speed_sum"] += float(np.sum(sp))
            entry["speed_max"] = max(entry["speed_max"], float(np.max(sp)))
            entry["cnt"] += len(grp)

            if "lat" in grp and "lon" in grp:
                lat_arr = grp["lat"].to_numpy(dtype=np.float64)
                lon_arr = grp["lon"].to_numpy(dtype=np.float64)
                valid_gps = (
                    np.isfinite(lat_arr)
                    & np.isfinite(lon_arr)
                    & (np.abs(lat_arr) > 0.1)
                    & (np.abs(lon_arr) > 0.1)
                )
                if np.any(valid_gps):
                    entry["lat_sum"] += float(np.sum(lat_arr[valid_gps]))
                    entry["lon_sum"] += float(np.sum(lon_arr[valid_gps]))
                    entry["gps_cnt"] += int(np.sum(valid_gps))

            if "heart_rate" in grp:
                hr = grp["heart_rate"].to_numpy(dtype=np.float64)
                valid_hr = hr[(hr >= 40.0) & (hr <= 230.0)]
                if len(valid_hr):
                    entry["hr_sum"] += float(np.sum(valid_hr))
                    entry["hr_cnt"] += len(valid_hr)

            if "inst_acc_impulse" in grp:
                imp = grp["inst_acc_impulse"].fillna(0.0).to_numpy(dtype=np.float64)
                entry["imp_sum"] += float(np.sum(imp))

    telemetry = []
    gps_track = []
    for bin_id in sorted(bins.keys()):
        b = bins[bin_id]
        cnt = max(b["cnt"], 1)
        mean_speed = round(b["speed_sum"] / cnt, 3)
        lat_val = round(b["lat_sum"] / b["gps_cnt"], 6) if b["gps_cnt"] > 0 else None
        lon_val = round(b["lon_sum"] / b["gps_cnt"], 6) if b["gps_cnt"] > 0 else None
        telemetry.append(
            {
                "time": b["time"],
                "mean_speed_m_s": mean_speed,
                "max_speed_m_s": round(b["speed_max"], 3),
                "mean_heart_rate": round(b["hr_sum"] / b["hr_cnt"], 1) if b["hr_cnt"] > 0 else None,
                "mean_inst_acc_impulse": round(b["imp_sum"] / cnt, 4),
                "lat": lat_val,
                "lon": lon_val,
                "samples": b["cnt"],
            }
        )
        if lat_val is not None and lon_val is not None:
            gps_track.append(
                {
                    "time": b["time"],
                    "lat": lat_val,
                    "lon": lon_val,
                    "speed": mean_speed,
                }
            )

    # Cap returned timeline points to keep payload lightweight
    if len(telemetry) > 360:
        step = max(1, len(telemetry) // 360)
        telemetry = telemetry[::step]
    if len(gps_track) > 360:
        step = max(1, len(gps_track) // 360)
        gps_track = gps_track[::step]

    return {
        "player_name": player_name,
        "date": date,
        "parquet_file": parquet_path.name,
        "raw_rows": total_raw_rows,
        "bin_seconds": bin_seconds,
        "points": len(telemetry),
        "gps_points": len(gps_track),
        "telemetry": telemetry,
        "gps_track": gps_track,
    }
