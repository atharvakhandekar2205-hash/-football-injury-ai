"""
Capstone Reports API routes.

Compiles auditable summary reports and downloadable CSV/JSON exports from real
dataset metrics, model evaluations, quality reports, and video status.
"""

from __future__ import annotations

import io
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
import pandas as pd

from routes.explainability_api import explainability_status
from routes.models_api import get_model_performance
from routes.risk_api import get_risk_overview
from routes.video_api import video_pipeline_status
from services.capstone_service import (
    _build_player_records,
    get_data_quality_payload,
    get_performance_overview,
    get_summary_payload,
)

reports_router = APIRouter(prefix="/api/capstone/reports", tags=["Reports"])


@reports_router.get("")
def get_capstone_report():
    summary = get_summary_payload()
    perf = get_performance_overview()
    quality = get_data_quality_payload()
    models_perf = get_model_performance()
    risk = get_risk_overview()
    video = video_pipeline_status()
    explain = explainability_status()

    return {
        "project": "FootballAI — Injury Intelligence (MIT-WPU Capstone 2026-27)",
        "dataset_summary": {
            "players": summary["total_players"],
            "parquet_files": summary["parquet_files_found"],
            "daily_player_records": summary["daily_player_records"],
            "raw_observations": summary["raw_rows_read"],
            "timestamp_level_rows": summary["timestamp_level_rows"],
            "gps_dropout_percent": round((summary["gps_dropout_fraction"] or 0) * 100, 2),
            "date_min": summary["date_min"],
            "date_max": summary["date_max"],
        },
        "squad_performance": perf["squad_totals"],
        "injury_model_status": {
            "status": risk["model_status"],
            "overlapping_gps_injury_dates": risk["alignment_audit"]["overlapping_injury_gps_dates"],
            "disclaimer": risk["disclaimer"],
        },
        "workload_models_summary": {
            "aligned_123_comparison": models_perf["workload_forecasting"]["aligned_123_comparison"],
            "tabular_test_comparison": models_perf["workload_forecasting"]["tabular_test_comparison"],
        },
        "video_pipeline_status": {
            "upload_infrastructure": video["upload_infrastructure"],
            "pose_estimation_status": video["pose_estimation_status"],
            "uploaded_videos_count": video["uploaded_videos_count"],
            "offline_benchmark_samples": video["offline_benchmark_samples"],
        },
        "explainability_status": {
            "injury_risk_shap": explain["injury_risk_shap"]["status"],
            "workload_models_count": len(explain["workload_forecasting_shap"]["models"]),
        },
        "quality_notes": quality.get("notes", []),
        "remaining_limitations": [
            "No aligned injury outcomes exist during the 2020-06-01 to 2020-12-13 GPS monitoring window; supervised injury prediction remains NOT TRAINED.",
            "Live MediaPipe pose estimation worker is PENDING on uploaded user videos.",
            "Heart rate sensor coverage varies substantially across players (10.3% valid sessions overall).",
            "GPS distance, speed zones (>=5.5 m/s, >=7.0 m/s), and 7d/28d ratios are external workload proxies rather than clinically validated internal load.",
        ],
    }


@reports_router.get("/squad.csv")
def export_squad_csv():
    players = _build_player_records()
    df = pd.DataFrame(players)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="footballai_squad_report.csv"'},
    )
