import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT = (
    BASE_DIR /
    "reports/biomechanics/biomechanical_features.csv"
)

OUTPUT_DIR = BASE_DIR / "reports/biomechanics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUTPUT_DIR / "video_feature_summary.csv"

print("Loading biomechanics dataset...")

df = pd.read_csv(INPUT)

print("Total frames:", len(df))
print("Videos:", df["video"].nunique())


# ------------------------------------------------
# 1. QUALITY FILTERING
# ------------------------------------------------

visibility_columns = [
    "left_knee_visibility",
    "right_knee_visibility",
    "left_ankle_visibility",
    "right_ankle_visibility",
    "left_hip_visibility",
    "right_hip_visibility"
]

df["lower_body_quality"] = (
    df[visibility_columns].min(axis=1)
)

df["valid_pose"] = (
    (df["pose_detected"] == True) &
    (df["lower_body_quality"] >= 0.60)
)


# ------------------------------------------------
# 2. CALCULATE ASYMMETRY
# ------------------------------------------------

df["knee_angle_asymmetry"] = (
    df["left_knee_angle"] -
    df["right_knee_angle"]
).abs()

df["hip_angle_asymmetry"] = (
    df["left_hip_angle"] -
    df["right_hip_angle"]
).abs()


# ------------------------------------------------
# 3. FILTER INVALID MEASUREMENTS
# ------------------------------------------------

angle_columns = [
    "left_knee_angle",
    "right_knee_angle",
    "left_hip_angle",
    "right_hip_angle"
]

for col in angle_columns:
    df.loc[
        ~df["valid_pose"],
        col
    ] = np.nan

# Anatomical angle sanity checks.
for col in angle_columns:
    df.loc[
        ~df[col].between(0, 180),
        col
    ] = np.nan


# ------------------------------------------------
# 4. VIDEO LEVEL AGGREGATION
# ------------------------------------------------

features = []

for video, group in df.groupby("video"):

    valid = group[group["valid_pose"]]

    total_frames = len(group)

    valid_frames = len(valid)

    row = {
        "video": video,

        "total_frames": total_frames,

        "valid_frames": valid_frames,

        "valid_frame_percentage": (
            valid_frames / total_frames * 100
            if total_frames else 0
        ),

        "pose_detection_percentage": (
            group["pose_detected"].mean() * 100
        ),

        "mean_knee_angle_asymmetry":
            valid["knee_angle_asymmetry"].mean(),

        "max_knee_angle_asymmetry":
            valid["knee_angle_asymmetry"].max(),

        "mean_hip_angle_asymmetry":
            valid["hip_angle_asymmetry"].mean(),

        "max_hip_angle_asymmetry":
            valid["hip_angle_asymmetry"].max()
    }

    # Aggregate biomechanics.
    for col in angle_columns:

        row[f"{col}_mean"] = valid[col].mean()

        row[f"{col}_std"] = valid[col].std()

    dynamic_columns = [
        "left_knee_angular_velocity",
        "right_knee_angular_velocity",
        "left_knee_angular_acceleration",
        "right_knee_angular_acceleration",
        "left_hip_angular_velocity",
        "right_hip_angular_velocity",
        "left_hip_angular_acceleration",
        "right_hip_angular_acceleration"
    ]

    for col in dynamic_columns:

        values = pd.to_numeric(
            valid[col],
            errors="coerce"
        )

        # Exclude non-finite derivative values.
        values = values.replace(
            [np.inf, -np.inf],
            np.nan
        )

        row[f"{col}_mean"] = values.mean()

        row[f"{col}_std"] = values.std()

    features.append(row)


# ------------------------------------------------
# 5. SAVE
# ------------------------------------------------

result = pd.DataFrame(features)

result.to_csv(OUTPUT, index=False)

print("\n===================================")
print("VIDEO FEATURE ENGINEERING COMPLETE")
print("===================================")

print("Videos processed:", len(result))

print("\nFeature dataset:")
print(result.to_string(index=False))

print("\nSaved:", OUTPUT)
