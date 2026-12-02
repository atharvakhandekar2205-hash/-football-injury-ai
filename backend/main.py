from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import joblib
import pandas as pd
from pydantic import BaseModel, Field

from capstone_data_api import capstone_router
from database.connection import get_connection, initialize_database
from ml.train import MODEL_PATH, train_model
from routes.explainability_api import explainability_router
from routes.models_api import models_router
from routes.reports_api import reports_router
from routes.risk_api import risk_router
from routes.video_api import video_router
from services.capstone_service import get_summary_payload

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(
    title="FootballAI Injury Intelligence API",
    description=(
        "MIT-WPU Capstone 2026-27 backend for GPS/IMU workload analytics, "
        "data quality auditing, computer vision video upload management, "
        "risk intelligence status, ML model performance, and SHAP workload explainability."
    ),
    version="2.1.0",
)

app.include_router(capstone_router)
app.include_router(risk_router)
app.include_router(video_router)
app.include_router(explainability_router)
app.include_router(models_router)
app.include_router(reports_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "path": str(request.url.path),
            "error": str(exc),
        },
    )


@app.on_event("startup")
def startup():
    initialize_database()


class PlayerInput(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    age: Optional[int] = Field(default=None, ge=15, le=60)
    position: Optional[str] = None
    team: Optional[str] = None
    minutes_played: float = Field(default=0, ge=0)


class WorkloadInput(BaseModel):
    player_id: int
    duration_minutes: float = Field(gt=0, le=300)
    intensity: float = Field(ge=0, le=10)
    distance_km: float = Field(default=0, ge=0)
    training_date: Optional[str] = None


class PredictionInput(BaseModel):
    player_id: int
    previous_injuries: int = Field(default=0, ge=0, le=20)


@app.get("/", tags=["System"])
def home():
    return {
        "message": "FootballAI Injury Intelligence backend is running",
        "status": "active",
        "version": "2.1.0",
        "docs": "/docs",
    }


@app.get("/api/health", tags=["System"])
def health():
    with get_connection() as conn:
        conn.execute("SELECT 1").fetchone()
    return {"status": "healthy", "database": "connected"}


@app.get("/api/dashboard", tags=["System"])
def dashboard():
    capstone = get_summary_payload()
    with get_connection() as conn:
        db_players = conn.execute("SELECT COUNT(*) FROM players").fetchone()[0]

    model_accuracy = None
    active_model = "NOT TRAINED — validated injury labels required"
    model_trained = False

    if MODEL_PATH.exists():
        saved = joblib.load(MODEL_PATH)
        model_accuracy = saved["metrics"]["accuracy"]
        active_model = "Random Forest"
        model_trained = True

    return {
        "total_players": capstone["total_players"] or db_players,
        "daily_player_records": capstone["daily_player_records"],
        "high_risk_players": None,
        "moderate_risk_players": None,
        "low_risk_players": None,
        "model_accuracy": model_accuracy,
        "active_model": active_model,
        "model_trained": model_trained,
        "risk_categories_available": False,
    }


@app.post("/api/players", tags=["Legacy SQLite CRUD"])
def create_player(player: PlayerInput):
    with get_connection() as conn:
        cursor = conn.execute(
            """INSERT INTO players
            (name, age, position, team, minutes_played)
            VALUES (?, ?, ?, ?, ?)""",
            (player.name, player.age, player.position, player.team, player.minutes_played),
        )
        return {"id": cursor.lastrowid, **player.model_dump()}


@app.get("/api/players", tags=["Legacy SQLite CRUD"])
def get_players(search: Optional[str] = None):
    with get_connection() as conn:
        if search:
            rows = conn.execute(
                "SELECT * FROM players WHERE name LIKE ? OR team LIKE ? ORDER BY id DESC",
                (f"%{search}%", f"%{search}%"),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM players ORDER BY id DESC").fetchall()
        return [dict(row) for row in rows]


@app.get("/api/players/{player_id}", tags=["Legacy SQLite CRUD"])
def get_player(player_id: int):
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM players WHERE id = ?", (player_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Player not found")
    return dict(row)


@app.put("/api/players/{player_id}", tags=["Legacy SQLite CRUD"])
def update_player(player_id: int, player: PlayerInput):
    with get_connection() as conn:
        cursor = conn.execute(
            """UPDATE players SET name=?, age=?, position=?,
            team=?, minutes_played=? WHERE id=?""",
            (
                player.name,
                player.age,
                player.position,
                player.team,
                player.minutes_played,
                player_id,
            ),
        )
        if cursor.rowcount == 0:
            raise HTTPException(404, "Player not found")
    return {"message": "Player updated", "id": player_id}


@app.delete("/api/players/{player_id}", tags=["Legacy SQLite CRUD"])
def delete_player(player_id: int):
    with get_connection() as conn:
        cursor = conn.execute("DELETE FROM players WHERE id=?", (player_id,))
        if cursor.rowcount == 0:
            raise HTTPException(404, "Player not found")
    return {"message": "Player deleted"}


@app.post("/api/workload", tags=["Legacy SQLite CRUD"])
def add_workload(data: WorkloadInput):
    with get_connection() as conn:
        player = conn.execute(
            "SELECT id FROM players WHERE id=?", (data.player_id,)
        ).fetchone()
        if not player:
            raise HTTPException(404, "Player not found")
        cursor = conn.execute(
            """INSERT INTO workloads
            (player_id, training_date, duration_minutes, intensity, distance_km)
            VALUES (?, COALESCE(?, DATE('now')), ?, ?, ?)""",
            (
                data.player_id,
                data.training_date,
                data.duration_minutes,
                data.intensity,
                data.distance_km,
            ),
        )
    return {"message": "Workload recorded", "id": cursor.lastrowid}


@app.get("/api/workload/{player_id}", tags=["Legacy SQLite CRUD"])
def get_workload(player_id: int):
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT * FROM workloads
            WHERE player_id=? ORDER BY training_date DESC""",
            (player_id,),
        ).fetchall()
    return [dict(row) for row in rows]


@app.post("/api/injury/predict", tags=["Risk Intelligence"])
def predict_injury(data: PredictionInput):
    """
    Refuse to generate injury predictions until a validated ML model is trained.
    """
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=(
                "NOT TRAINED: Injury prediction is disabled until a validated model "
                "is trained on aligned injury labels."
            ),
        )
    raise HTTPException(
        status_code=503,
        detail=(
            "NOT TRAINED: Unvalidated screening heuristics are disabled. "
            "Use /api/capstone/risk for real feature readiness."
        ),
    )


@app.get("/api/injury/predictions", tags=["Risk Intelligence"])
def get_predictions():
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT predictions.*, players.name AS player_name
            FROM predictions JOIN players
            ON predictions.player_id=players.id
            ORDER BY predictions.created_at DESC"""
        ).fetchall()
    return [dict(row) for row in rows]


@app.post("/api/datasets/upload", tags=["Data Operations"])
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Only CSV files are supported")

    safe_name = Path(file.filename).name
    destination = UPLOAD_DIR / safe_name

    try:
        content = await file.read()
        if len(content) > 25 * 1024 * 1024:
            raise HTTPException(413, "Maximum file size is 25 MB")

        destination.write_bytes(content)
        df = pd.read_csv(destination)
        if df.empty:
            destination.unlink(missing_ok=True)
            raise HTTPException(400, "CSV file is empty")

        with get_connection() as conn:
            cursor = conn.execute(
                """INSERT INTO datasets
                (filename, rows, columns_count)
                VALUES (?, ?, ?)""",
                (safe_name, len(df), len(df.columns)),
            )

        return {
            "dataset_id": cursor.lastrowid,
            "filename": safe_name,
            "rows": len(df),
            "columns": list(df.columns),
            "message": "Dataset uploaded successfully",
        }
    except HTTPException:
        raise
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(400, f"Invalid CSV: {exc}") from exc
    finally:
        await file.close()


@app.get("/api/datasets", tags=["Data Operations"])
def get_datasets():
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM datasets ORDER BY id DESC").fetchall()
    return [dict(row) for row in rows]


@app.post("/api/ml/train", tags=["ML Status"])
def train_injury_model(filename: str, target_column: str):
    path = UPLOAD_DIR / Path(filename).name
    if not path.exists():
        raise HTTPException(404, "Dataset not found")
    try:
        return train_model(path, target_column)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f"Training failed: {exc}") from exc


@app.get("/api/ml/status", tags=["ML Status"])
def model_status():
    if not MODEL_PATH.exists():
        return {
            "trained": False,
            "status": "NOT TRAINED",
            "message": "No trained injury-prediction model available (validated injury labels required)",
        }

    saved = joblib.load(MODEL_PATH)
    return {
        "trained": True,
        "model": "Random Forest",
        "target": saved["target"],
        "features": saved["features"],
        "metrics": saved["metrics"],
    }


# FOOTBALLAI_BIOMECHANICS_ENDPOINT
# Independent video biomechanics analytics.
# Does NOT generate injury-risk predictions.

from pathlib import Path as _Path
import pandas as _pd
from fastapi import HTTPException as _HTTPException

_VIDEO_FEATURES = (
    _Path(__file__).resolve().parents[1]
    / "video-processing"
    / "reports"
    / "biomechanics"
    / "video_feature_summary.csv"
)

@app.get("/api/biomechanics/videos")
def get_video_biomechanics():

    if not _VIDEO_FEATURES.exists():
        raise _HTTPException(
            status_code=404,
            detail="Video biomechanics dataset not found"
        )

    try:
        df = _pd.read_csv(_VIDEO_FEATURES)

        records = (
            df.astype(object)
              .where(_pd.notna(df), None)
              .to_dict(orient="records")
        )

        return {
            "status": "SUCCESS",
            "module": "VIDEO_BIOMECHANICS",
            "total_videos": len(records),
            "player_mapping": "NOT_ESTABLISHED",
            "injury_predictions_available": False,
            "message": "Video biomechanics analytics loaded successfully.",
            "videos": records
        }

    except Exception as exc:
        raise _HTTPException(
            status_code=500,
            detail=str(exc)
        )


# Additive synthetic injury-risk research API; existing endpoints are preserved.
from injury_prediction import router as injury_router
app.include_router(injury_router)
