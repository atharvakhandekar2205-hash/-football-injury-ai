import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pose_analysis import process_video
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output-dir", required=True)
args = parser.parse_args()

input_path = Path(args.input).resolve()
output_dir = Path(args.output_dir).resolve()
output_dir.mkdir(parents=True, exist_ok=True)

annotated = output_dir / "annotated.mp4"
landmarks = output_dir / "landmarks.csv"
summary = output_dir / "results.json"

process_video(str(input_path), str(annotated), str(landmarks))

if not annotated.exists() or not landmarks.exists():
    raise RuntimeError("MediaPipe did not generate expected output files")

df = pd.read_csv(landmarks)
visibility_cols = [c for c in df.columns if c.endswith("_visibility")]

detected_frames = 0
if visibility_cols and not df.empty:
    detected_frames = int((df[visibility_cols].mean(axis=1) >= 0.5).sum())

result = {
    "status": "completed",
    "input_filename": input_path.name,
    "total_frames": int(len(df)),
    "frames_with_pose": detected_frames,
    "pose_detection_rate": round(detected_frames / len(df), 4) if len(df) else 0,
    "landmark_columns": len(df.columns),
    "annotated_video": str(annotated),
    "landmarks_csv": str(landmarks),
}

summary.write_text(json.dumps(result, indent=2))
print(json.dumps(result))
