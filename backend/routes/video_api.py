"""
Computer Vision Video Analysis API routes.

Implements video upload infrastructure, extension/size/integrity validation,
local disk storage, SQLite metadata tracking, and processing status reporting.
Live pose estimation is explicitly marked as PENDING until functional.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Optional
import uuid

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, BackgroundTasks
import pandas as pd

from database.connection import get_connection

video_router = APIRouter(prefix="/api/video", tags=["Computer Vision"])

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
VIDEO_UPLOAD_DIR = BACKEND_DIR / "uploads" / "videos"
VIDEO_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR = VIDEO_UPLOAD_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
WORKER = PROJECT_ROOT / "video-processing" / "process_uploaded_video.py"
VIDEO_PYTHON = PROJECT_ROOT / "video-processing" / "venv" / "bin" / "python"

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm"}
MAX_VIDEO_BYTES = 200 * 1024 * 1024  # 200 MB

BENCHMARK_METADATA_CSV = PROJECT_ROOT / "video-processing" / "reports" / "video_metadata.csv"
BENCHMARK_QUALITY_CSV = (
    PROJECT_ROOT
    / "video-processing"
    / "unified_output"
    / "20261115_194608"
    / "final_dataset"
    / "video_quality_summary.csv"
)


def _load_offline_benchmarks() -> list[dict]:
    if not BENCHMARK_METADATA_CSV.exists():
        return []
    try:
        meta = pd.read_csv(BENCHMARK_METADATA_CSV)
        if BENCHMARK_QUALITY_CSV.exists():
            qual = pd.read_csv(BENCHMARK_QUALITY_CSV)
            meta["stem"] = meta["filename"].astype(str).str.replace(r"\.[^.]+$", "", regex=True)
            merged = meta.merge(qual, left_on="stem", right_on="video", how="left")
            merged = merged.drop(columns=["stem", "video"], errors="ignore")
        else:
            merged = meta
        return merged.where(pd.notna(merged), None).to_dict(orient="records")
    except Exception:
        return []



def _run_pose_worker(video_id: int, input_path: str):
    output_dir = PROCESSED_DIR / str(video_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    with get_connection() as conn:
        conn.execute(
            "UPDATE videos SET pose_estimation_status='processing' WHERE id=?",
            (video_id,)
        )

    try:
        result = subprocess.run(
            [
                str(VIDEO_PYTHON), str(WORKER),
                "--input", input_path,
                "--output-dir", str(output_dir)
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=1800
        )

        if result.returncode != 0:
            raise RuntimeError(result.stderr[-3000:] or result.stdout[-3000:])

        results_file = output_dir / "results.json"
        if not results_file.exists():
            raise RuntimeError("Worker did not produce results.json")

        with get_connection() as conn:
            conn.execute(
                "UPDATE videos SET pose_estimation_status='completed' WHERE id=?",
                (video_id,)
            )

    except Exception as exc:
        (output_dir / "error.txt").write_text(str(exc))
        with get_connection() as conn:
            conn.execute(
                "UPDATE videos SET pose_estimation_status='failed' WHERE id=?",
                (video_id,)
            )


@video_router.get("/status")
def video_pipeline_status():
    with get_connection() as conn:
        total_uploaded = conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
        pending_count = conn.execute(
            "SELECT COUNT(*) FROM videos WHERE pose_estimation_status IN ('pending', 'processing')"
        ).fetchone()[0]
        completed_count = conn.execute(
            "SELECT COUNT(*) FROM videos WHERE pose_estimation_status = 'completed'"
        ).fetchone()[0]

    benchmarks = _load_offline_benchmarks()
    return {
        "upload_infrastructure": "ready",
        "validation_enabled": True,
        "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
        "max_file_size_mb": MAX_VIDEO_BYTES // (1024 * 1024),
        "storage_directory": str(VIDEO_UPLOAD_DIR),
        "pose_estimation_status": "READY",
        "pose_estimation_functional": True,
        "completed_pose_count": int(completed_count),
        "uploaded_videos_count": int(total_uploaded),
        "pending_pose_count": int(pending_count),
        "offline_benchmark_samples": len(benchmarks),
        "message": (
            "Video upload, validation, storage, and background MediaPipe pose estimation are connected."
        ),
    }


@video_router.post("/upload")
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    player_name: Optional[str] = Form(default=None),
    notes: Optional[str] = Form(default=None),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Video filename is required")

    original_name = Path(file.filename).name
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    stored_name = f"{uuid.uuid4().hex}_{original_name}"
    destination = VIDEO_UPLOAD_DIR / stored_name

    hasher = hashlib.sha256()
    total_bytes = 0

    try:
        with destination.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_VIDEO_BYTES:
                    out.close()
                    destination.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video exceeds maximum allowed size of {MAX_VIDEO_BYTES // (1024 * 1024)} MB",
                    )
                hasher.update(chunk)
                out.write(chunk)

        if total_bytes == 0:
            destination.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Uploaded video file is empty")

        sha256 = hasher.hexdigest()
        with get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO videos (
                    filename, stored_filename, content_type, file_size_bytes,
                    sha256, player_name, notes, validation_status,
                    pose_estimation_status, storage_path
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'validated', 'pending', ?)
                """,
                (
                    original_name,
                    stored_name,
                    file.content_type or "video/mp4",
                    total_bytes,
                    sha256,
                    player_name,
                    notes,
                    str(destination),
                ),
            )
            video_id = cursor.lastrowid
            row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()

        background_tasks.add_task(_run_pose_worker, video_id, str(destination))

        return {
            "video": dict(row),
            "message": "Video uploaded. MediaPipe pose estimation queued.",
            "pose_estimation_status": "pending"
        }
    except HTTPException:
        raise
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Video upload failed: {exc}") from exc
    finally:
        await file.close()


@video_router.get("/list")
def list_videos():
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM videos ORDER BY id DESC").fetchall()

    uploaded = [dict(r) for r in rows]
    benchmarks = _load_offline_benchmarks()
    return {
        "uploaded_videos": uploaded,
        "uploaded_count": len(uploaded),
        "pose_estimation_status": "PENDING",
        "offline_benchmarks": benchmarks,
        "offline_benchmark_note": (
            "Offline MediaPipe research benchmark outputs from video-processing/reports/; "
            "live upload pose inference remains PENDING."
        ),
    }


@video_router.get("/{video_id}")
def get_video(video_id: int):
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Video record not found")
    return dict(row)



@video_router.get("/{video_id}/results")
def get_video_results(video_id: int):
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM videos WHERE id=?", (video_id,)
        ).fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="Video record not found")

    output_dir = PROCESSED_DIR / str(video_id)
    results_file = output_dir / "results.json"

    response = {
        "video_id": video_id,
        "pose_estimation_status": row["pose_estimation_status"],
    }

    if results_file.exists():
        response["results"] = json.loads(results_file.read_text())

    error_file = output_dir / "error.txt"
    if error_file.exists():
        response["error"] = error_file.read_text()

    return response


@video_router.get("/{video_id}/annotated")
def get_annotated_video(video_id: int):
    from fastapi.responses import FileResponse

    with get_connection() as conn:
        row = conn.execute(
            "SELECT id FROM videos WHERE id=?", (video_id,)
        ).fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="Video record not found")

    path = PROCESSED_DIR / str(video_id) / "annotated.mp4"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Annotated video not ready")

    return FileResponse(path, media_type="video/mp4", filename="annotated.mp4")



@video_router.get("/{video_id}/landmarks")
def get_video_landmarks(video_id: int):
    from fastapi.responses import FileResponse

    with get_connection() as conn:
        row = conn.execute(
            "SELECT id FROM videos WHERE id=?", (video_id,)
        ).fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="Video not found")

    path = PROCESSED_DIR / str(video_id) / "landmarks.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Landmarks not ready")

    return FileResponse(
        path,
        media_type="text/csv",
        filename=f"video_{video_id}_landmarks.csv"
    )

@video_router.delete("/{video_id}")
def delete_video(video_id: int):
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Video record not found")
        storage_path = Path(row["storage_path"])
        conn.execute("DELETE FROM videos WHERE id = ?", (video_id,))

    if storage_path.exists() and storage_path.parent == VIDEO_UPLOAD_DIR:
        storage_path.unlink(missing_ok=True)

    return {"message": "Video deleted", "id": video_id}
