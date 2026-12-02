"""
Risk Intelligence API routes.

Strictly enforces model integrity:
- Never generates injury predictions using an untrained model.
- Displays NOT TRAINED status until validated training on aligned injury labels is completed.
- Exposes real GPS/IMU player feature vectors ready for future validated training.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from services.capstone_service import (
    INJURY_ALIGNMENT_FILE,
    _build_player_records,
    load_csv_safe,
    load_features_df,
)

risk_router = APIRouter(prefix="/api/capstone/risk", tags=["Risk Intelligence"])


def _injury_alignment_summary() -> dict:
    align_df = load_csv_safe(INJURY_ALIGNMENT_FILE)
    if align_df.empty:
        return {
            "aligned_players_checked": 0,
            "overlapping_injury_gps_dates": 0,
            "reason": "No validated injury labels aligned with the GPS monitoring window.",
        }
    overlap = int(
        align_df["injury_dates_with_prior_gps"].sum()
        + align_df["injury_dates_with_future_gps"].sum()
        + align_df["injury_dates_with_same_day_gps"].sum()
    )
    return {
        "aligned_players_checked": int(len(align_df)),
        "overlapping_injury_gps_dates": overlap,
        "records": align_df.to_dict(orient="records"),
        "reason": (
            "TeamB injury records exist only for Jan–Feb 2020 (0 overlapping dates with "
            "the 2020-06-01 to 2020-12-13 GPS dataset). Supervised injury training is blocked "
            "until validated aligned injury labels are supplied."
        ),
    }


@risk_router.get("")
def get_risk_overview():
    players = _build_player_records()
    df = load_features_df()
    alignment = _injury_alignment_summary()

    player_features = []
    for p in players:
        pname = p["player_name"]
        pdf = df[df["player_name"] == pname].sort_values("date")
        latest = pdf.iloc[-1] if not pdf.empty else None
        player_features.append(
            {
                "player_name": pname,
                "short_label": p["short_label"],
                "recording_days": p["recording_days"],
                "latest_session_date": p["latest_session_date"],
                "risk_score": None,
                "risk_level": "NOT TRAINED",
                "prediction_available": False,
                "features": {
                    "total_distance_m": round(float(latest["total_distance_m"]), 1)
                    if latest is not None
                    else None,
                    "high_speed_distance_m": round(float(latest["high_speed_distance_m"]), 1)
                    if latest is not None
                    else None,
                    "sprint_distance_m": round(float(latest["sprint_distance_m"]), 1)
                    if latest is not None
                    else None,
                    "sprint_count": int(latest["sprint_count"])
                    if latest is not None and latest.get("sprint_count") is not None
                    and str(latest.get("sprint_count")) != "nan"
                    else None,
                    "acute_7d_distance_m": p["latest_acute_7d_distance_m"],
                    "chronic_28d_distance_m": p["latest_chronic_28d_distance_m"],
                    "acute_chronic_ratio": p["latest_acwr"],
                    "mean_imu_magnitude": p["mean_imu_magnitude"],
                    "gps_missing_percentage": p["gps_missing_percentage"],
                    "hr_valid_percentage": p["hr_valid_percentage"],
                },
            }
        )

    return {
        "model_status": "NOT TRAINED",
        "model_trained": False,
        "predictions_available": False,
        "clinical_prediction_supported": False,
        "active_model": "NOT TRAINED — validated injury labels required",
        "risk_distribution": {
            "high": None,
            "moderate": None,
            "low": None,
        },
        "alignment_audit": alignment,
        "required_for_training": [
            "Clinically validated injury event dates overlapping the GPS/IMU collection period",
            "Player-grouped temporal cross-validation split (no random row leakage)",
            "Calibrated probability thresholds validated with sports medicine domain experts",
        ],
        "players": player_features,
        "disclaimer": (
            "NOT TRAINED: No injury predictions are generated because no validated injury-risk "
            "model has been trained on aligned injury labels. Displayed values are actual "
            "GPS/IMU workload features only."
        ),
    }


@risk_router.get("/{player_name}")
def get_player_risk(player_name: str):
    overview = get_risk_overview()
    match = next(
        (
            p
            for p in overview["players"]
            if p["player_name"] == player_name
            or p["player_name"].replace("TeamB-", "") == player_name
        ),
        None,
    )
    if not match:
        raise HTTPException(status_code=404, detail=f"Player '{player_name}' not found")
    return {
        "model_status": overview["model_status"],
        "model_trained": False,
        "predictions_available": False,
        "player": match,
        "disclaimer": overview["disclaimer"],
    }
