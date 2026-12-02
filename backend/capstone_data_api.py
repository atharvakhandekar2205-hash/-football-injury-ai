"""
Capstone dataset REST API endpoints for Dashboard, Player Directory,
Player Performance, Workload Analytics, and Data Operations.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Query

from services.capstone_service import (
    get_data_quality_payload,
    get_performance_overview,
    get_player_detail,
    get_players_filtered,
    get_summary_payload,
    get_workload_analytics,
    get_workload_records,
    stream_session_telemetry,
)

capstone_router = APIRouter(prefix="/api/capstone", tags=["Capstone Dataset"])


@capstone_router.get("/summary")
def capstone_summary():
    """Return high-level dataset metrics, date coverage, and injury model status."""
    return get_summary_payload()


@capstone_router.get("/players")
def capstone_players(
    search: Optional[str] = Query(default=None, description="Filter by player UUID or label"),
    availability: Optional[str] = Query(
        default="all",
        description="Filter by active recording availability tier: all, high, moderate, lower",
    ),
    min_recording_days: Optional[int] = Query(default=None, ge=0),
    sort_by: str = Query(default="recording_days"),
    order: str = Query(default="desc", pattern="^(asc|desc)$"),
):
    """Retrieve all 20 squad players with search, availability filtering, and performance totals."""
    return get_players_filtered(
        search=search,
        availability=availability,
        min_recording_days=min_recording_days,
        sort_by=sort_by,
        order=order,
    )


@capstone_router.get("/players/{player_name}")
def capstone_player_detail(player_name: str):
    """Return full profile, data availability, weekly summary, and daily sessions for one player."""
    return get_player_detail(player_name)


@capstone_router.get("/players/{player_name}/sessions/{date}/telemetry")
def capstone_session_telemetry(
    player_name: str,
    date: str,
    bin_seconds: int = Query(default=10, ge=1, le=60),
):
    """Stream downsampled telemetry from a single parquet session file without loading 26 GB."""
    return stream_session_telemetry(player_name=player_name, date=date, bin_seconds=bin_seconds)


@capstone_router.get("/performance")
def capstone_performance():
    """Return squad and player performance metrics (distance, speed, HSR, sprint count, HR)."""
    return get_performance_overview()


@capstone_router.get("/workload")
def capstone_workload(
    player_name: Optional[str] = Query(default=None),
    date_from: Optional[str] = Query(default=None),
    date_to: Optional[str] = Query(default=None),
    limit: Optional[int] = Query(default=None, ge=1, le=5000),
):
    """Return daily GPS/IMU workload records with optional player and date filters."""
    return get_workload_records(
        player_name=player_name,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
    )


@capstone_router.get("/workload/analytics")
def capstone_workload_analytics(
    players: Optional[str] = Query(
        default=None, description="Comma-separated player names or UUIDs to compare"
    ),
    date_from: Optional[str] = Query(default=None),
    date_to: Optional[str] = Query(default=None),
):
    """Return daily & weekly movement summaries, distance/sprint trends, and player comparisons."""
    player_list = [p.strip() for p in players.split(",") if p.strip()] if players else None
    return get_workload_analytics(
        player_names=player_list,
        date_from=date_from,
        date_to=date_to,
    )


@capstone_router.get("/quality")
def capstone_quality():
    """Return GPS reliability, missing data, IMU statistics, and injury-label alignment reports."""
    return get_data_quality_payload()
