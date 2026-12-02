import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
import os

VIDEO_DIR = "video-processing/input/raw"
OUTPUT_DIR = "video-processing/reports/biomechanics"

os.makedirs(OUTPUT_DIR, exist_ok=True)

selected_videos = [
    "7187051-hd_1920_1080_24fps.mp4",
    "7187057-hd_1920_1080_24fps.mp4",
    "15436958-hd_1906_1080_30fps.mp4",
    "15436959-hd_1906_1080_30fps.mp4"
]

mp_pose = mp.solutions.pose

# Calculate angle between three 2D points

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

    angle = np.degrees(np.arccos(cosine))

    return angle


all_results = []

with mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:

    for filename in selected_videos:

        input_path = os.path.join(VIDEO_DIR, filename)

        cap = cv2.VideoCapture(input_path)

        if not cap.isOpened():
            print("Could not open:", filename)
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        scale = min(960 / width, 960 / height)

        new_width = int(width * scale)
        new_height = int(height * scale)

        frame_number = 0
        video_results = []

        print("\nExtracting biomechanics:", filename)

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            timestamp = (frame_number - 1) / fps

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
                "timestamp": timestamp,
                "pose_detected": False
            }

            if result.pose_landmarks:

                row["pose_detected"] = True

                lm = result.pose_landmarks.landmark

                def point(index):

                    landmark = lm[index]

                    return (
                        landmark.x * new_width,
                        landmark.y * new_height
                    )

                def visibility(index):
                    return lm[index].visibility

                # Landmark indices: MediaPipe Pose

                # Left side
                left_shoulder = point(11)
                left_hip = point(23)
                left_knee = point(25)
                left_ankle = point(27)

                # Right side
                right_shoulder = point(12)
                right_hip = point(24)
                right_knee = point(26)
                right_ankle = point(28)

                # Visibility scores

                row["left_knee_visibility"] = visibility(25)
                row["right_knee_visibility"] = visibility(26)

                row["left_ankle_visibility"] = visibility(27)
                row["right_ankle_visibility"] = visibility(28)

                row["left_hip_visibility"] = visibility(23)
                row["right_hip_visibility"] = visibility(24)

                # Knee angles

                if min(
                    visibility(23),
                    visibility(25),
                    visibility(27)
                ) >= 0.5:

                    row["left_knee_angle"] = calculate_angle(
                        left_hip,
                        left_knee,
                        left_ankle
                    )

                else:
                    row["left_knee_angle"] = np.nan

                if min(
                    visibility(24),
                    visibility(26),
                    visibility(28)
                ) >= 0.5:

                    row["right_knee_angle"] = calculate_angle(
                        right_hip,
                        right_knee,
                        right_ankle
                    )

                else:
                    row["right_knee_angle"] = np.nan

                # Hip angles

                if min(
                    visibility(11),
                    visibility(23),
                    visibility(25)
                ) >= 0.5:

                    row["left_hip_angle"] = calculate_angle(
                        left_shoulder,
                        left_hip,
                        left_knee
                    )

                else:
                    row["left_hip_angle"] = np.nan

                if min(
                    visibility(12),
                    visibility(24),
                    visibility(26)
                ) >= 0.5:

                    row["right_hip_angle"] = calculate_angle(
                        right_shoulder,
                        right_hip,
                        right_knee
                    )

                else:
                    row["right_hip_angle"] = np.nan

            video_results.append(row)

            if frame_number % 50 == 0:
                print("Processed frames:", frame_number)

        cap.release()

        video_df = pd.DataFrame(video_results)

        # Calculate derivatives only between consecutive
        # valid frames. Missing measurements remain missing.

        angle_columns = [
            "left_knee_angle",
            "right_knee_angle",
            "left_hip_angle",
            "right_hip_angle"
        ]

        for column in angle_columns:

            video_df[column] = pd.to_numeric(
                video_df.get(column),
                errors="coerce"
            )

            valid_pair = (
                video_df[column].notna() &
                video_df[column].shift(1).notna()
            )

            dt = video_df["timestamp"].diff()

            velocity = (
                video_df[column].diff() / dt
            )

            video_df[column.replace(
                "_angle", "_angular_velocity"
            )] = velocity.where(valid_pair)

            velocity_column = column.replace(
                "_angle", "_angular_velocity"
            )

            valid_velocity_pair = (
                video_df[velocity_column].notna() &
                video_df[velocity_column].shift(1).notna()
            )

            acceleration = (
                video_df[velocity_column].diff() / dt
            )

            video_df[column.replace(
                "_angle", "_angular_acceleration"
            )] = acceleration.where(valid_velocity_pair)

        all_results.append(video_df)

        print(
            "Finished:",
            filename,
            "| Frames:",
            len(video_df)
        )

# Combine all four videos

final_df = pd.concat(
    all_results,
    ignore_index=True
)

output_path = os.path.join(
    OUTPUT_DIR,
    "biomechanical_features.csv"
)

final_df.to_csv(output_path, index=False)

print("\n========== BIOMECHANICAL EXTRACTION REPORT ==========\n")

print("Total videos:", len(all_results))
print("Total frames:", len(final_df))

print("\nValid measurements:")

for column in [
    "left_knee_angle",
    "right_knee_angle",
    "left_hip_angle",
    "right_hip_angle"
]:

    print(
        column,
        ":",
        final_df[column].notna().sum()
    )

print("\nAngle statistics:")

print(
    final_df[
        [
            "left_knee_angle",
            "right_knee_angle",
            "left_hip_angle",
            "right_hip_angle"
        ]
    ].describe().round(2)
)

print("\nSaved:", output_path)
