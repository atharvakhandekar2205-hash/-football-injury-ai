import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import traceback

BASE = Path(__file__).resolve().parent

VIDEO_DIR = BASE / "input" / "raw"

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = BASE / "unified_output" / RUN_ID
LANDMARK_DIR = OUTPUT_DIR / "landmarks"
PREVIEW_DIR = OUTPUT_DIR / "previews"
REPORT_DIR = OUTPUT_DIR / "reports"

for folder in [LANDMARK_DIR, PREVIEW_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

VISIBILITY_THRESHOLD = 0.5


def calculate_angle(a, b, c):

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator == 0:
        return np.nan

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


def get_point(landmarks, index):
    return [
        landmarks[index].x,
        landmarks[index].y
    ]


def add_angular_features(df):

    angle_columns = [
        "left_knee_angle",
        "right_knee_angle",
        "left_hip_angle",
        "right_hip_angle"
    ]

    dt = df["timestamp"].diff()

    for column in angle_columns:

        velocity_column = column.replace(
            "_angle", "_angular_velocity"
        )

        acceleration_column = column.replace(
            "_angle", "_angular_acceleration"
        )

        valid = (
            df[column].notna() &
            df[column].shift(1).notna() &
            (dt > 0)
        )

        velocity = df[column].diff() / dt

        df[velocity_column] = velocity.where(valid)

        valid_velocity = (
            df[velocity_column].notna() &
            df[velocity_column].shift(1).notna()
        )

        acceleration = (
            df[velocity_column].diff() / dt
        )

        df[acceleration_column] = acceleration.where(
            valid_velocity & (dt > 0)
        )

    return df


def process_video(video_path):

    filename = video_path.name
    video_id = video_path.stem

    print("\n" + "=" * 65)
    print("PROCESSING:", filename)
    print("=" * 65)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    total_frames_expected = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    scale = min(960 / width, 960 / height, 1.0)

    new_width = int(width * scale)
    new_height = int(height * scale)

    preview_path = PREVIEW_DIR / f"{video_id}_pose.mp4"

    writer = cv2.VideoWriter(
        str(preview_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (new_width, new_height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Unable to create preview video")

    rows = []

    frame_number = 0
    detected_frames = 0
    lower_body_frames = 0

    hip_visibility = []
    knee_visibility = []
    ankle_visibility = []

    try:

        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as pose:

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                frame_number += 1

                frame = cv2.resize(
                    frame,
                    (new_width, new_height)
                )

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                result = pose.process(rgb)

                row = {
                    "video": filename,
                    "frame": frame_number,
                    "timestamp": (frame_number - 1) / fps,
                    "pose_detected": False
                }

                if result.pose_landmarks:

                    detected_frames += 1

                    landmarks = result.pose_landmarks.landmark

                    row["pose_detected"] = True

                    for index, landmark in enumerate(landmarks):

                        name = mp_pose.PoseLandmark(
                            index
                        ).name.lower()

                        row[f"{name}_x"] = landmark.x
                        row[f"{name}_y"] = landmark.y
                        row[f"{name}_z"] = landmark.z
                        row[f"{name}_visibility"] = landmark.visibility

                    hips = [
                        landmarks[23].visibility,
                        landmarks[24].visibility
                    ]

                    knees = [
                        landmarks[25].visibility,
                        landmarks[26].visibility
                    ]

                    ankles = [
                        landmarks[27].visibility,
                        landmarks[28].visibility
                    ]

                    hip_avg = np.mean(hips)
                    knee_avg = np.mean(knees)
                    ankle_avg = np.mean(ankles)

                    hip_visibility.append(hip_avg)
                    knee_visibility.append(knee_avg)
                    ankle_visibility.append(ankle_avg)

                    if min(
                        hip_avg,
                        knee_avg,
                        ankle_avg
                    ) >= VISIBILITY_THRESHOLD:

                        lower_body_frames += 1

                    # Joint angles

                    row["left_knee_angle"] = calculate_angle(
                        get_point(landmarks, 23),
                        get_point(landmarks, 25),
                        get_point(landmarks, 27)
                    )

                    row["right_knee_angle"] = calculate_angle(
                        get_point(landmarks, 24),
                        get_point(landmarks, 26),
                        get_point(landmarks, 28)
                    )

                    row["left_hip_angle"] = calculate_angle(
                        get_point(landmarks, 11),
                        get_point(landmarks, 23),
                        get_point(landmarks, 25)
                    )

                    row["right_hip_angle"] = calculate_angle(
                        get_point(landmarks, 12),
                        get_point(landmarks, 24),
                        get_point(landmarks, 26)
                    )

                    row["knee_angle_asymmetry"] = abs(
                        row["left_knee_angle"] -
                        row["right_knee_angle"]
                    )

                    row["lower_body_visibility"] = min(
                        hip_avg,
                        knee_avg,
                        ankle_avg
                    )

                    mp_drawing.draw_landmarks(
                        frame,
                        result.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS
                    )

                writer.write(frame)

                rows.append(row)

                if frame_number % 500 == 0:

                    print(
                        f"Frames: {frame_number} | "
                        f"Pose detected: {detected_frames}"
                    )

    finally:

        cap.release()
        writer.release()

    if not rows:
        raise RuntimeError("No frames were processed")

    df = pd.DataFrame(rows)

    # Calculate angular velocity and acceleration

    df = add_angular_features(df)

    # Save individual landmark and biomechanics CSV

    csv_path = LANDMARK_DIR / f"{video_id}_features.csv"

    df.to_csv(csv_path, index=False)

    detection_rate = (
        detected_frames / frame_number * 100
    )

    lower_body_rate = (
        lower_body_frames / frame_number * 100
    )

    quality = {

        "video": filename,

        "status": "SUCCESS",

        "fps": fps,

        "width": width,

        "height": height,

        "expected_frames": total_frames_expected,

        "processed_frames": frame_number,

        "detected_frames": detected_frames,

        "pose_detection_percent": round(
            detection_rate, 2
        ),

        "lower_body_visible_percent": round(
            lower_body_rate, 2
        ),

        "hip_visibility": round(
            np.mean(hip_visibility), 3
        ) if hip_visibility else 0,

        "knee_visibility": round(
            np.mean(knee_visibility), 3
        ) if knee_visibility else 0,

        "ankle_visibility": round(
            np.mean(ankle_visibility), 3
        ) if ankle_visibility else 0,

        "landmark_csv": str(csv_path),

        "preview_video": str(preview_path)

    }

    print("\nCOMPLETED:", filename)
    print("Frames:", frame_number)
    print("Pose detection:", round(detection_rate, 2), "%")
    print("Lower body visibility:", round(lower_body_rate, 2), "%")

    return df, quality


def main():

    videos = sorted(VIDEO_DIR.glob("*.mp4"))

    print("\nFOOTBALLAI UNIFIED VIDEO PIPELINE")
    print("Run:", RUN_ID)
    print("Videos discovered:", len(videos))

    if not videos:
        raise RuntimeError("No MP4 videos found")

    all_features = []
    all_quality = []

    for index, video in enumerate(videos, 1):

        print(f"\nVIDEO {index}/{len(videos)}")

        try:

            df, quality = process_video(video)

            all_features.append(df)
            all_quality.append(quality)

        except Exception as error:

            print("\nFAILED:", video.name)
            print("Reason:", error)

            all_quality.append({
                "video": video.name,
                "status": "FAILED",
                "error": str(error)
            })

            traceback.print_exc()

    # Consolidate successful results

    if all_features:

        combined = pd.concat(
            all_features,
            ignore_index=True,
            sort=False
        )

        combined_path = (
            REPORT_DIR / "all_video_features.csv"
        )

        combined.to_csv(
            combined_path,
            index=False
        )

        print("\nCombined features saved:", combined_path)

        print("\nTOTAL FRAMES:", len(combined))

        print("\nVALID ANGLE MEASUREMENTS:")

        for column in [
            "left_knee_angle",
            "right_knee_angle",
            "left_hip_angle",
            "right_hip_angle"
        ]:

            if column in combined:

                print(
                    column,
                    combined[column].notna().sum()
                )

    # Save quality report

    quality_df = pd.DataFrame(all_quality)

    quality_path = REPORT_DIR / "pose_quality_report.csv"

    quality_df.to_csv(
        quality_path,
        index=False
    )

    # Processing status

    status_path = REPORT_DIR / "processing_status.csv"

    quality_df.to_csv(
        status_path,
        index=False
    )

    successful = sum(
        item["status"] == "SUCCESS"
        for item in all_quality
    )

    failed = len(all_quality) - successful

    print("\n" + "=" * 65)
    print("FOOTBALLAI VIDEO PIPELINE REPORT")
    print("=" * 65)

    print("Videos discovered:", len(videos))
    print("Successfully processed:", successful)
    print("Failed:", failed)

    print("Output directory:", OUTPUT_DIR)

    print("\nProcessing complete.")

    if failed:
        print("Some videos failed. Check processing_status.csv")
    else:
        print("ALL VIDEOS PROCESSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
