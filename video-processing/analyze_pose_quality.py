import cv2
import mediapipe as mp
import pandas as pd
import glob
import os

VIDEO_DIR = "video-processing/input/raw"
OUTPUT_DIR = "video-processing/reports"

os.makedirs(OUTPUT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose

videos = sorted(glob.glob(VIDEO_DIR + "/*.mp4"))

results = []

with mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:

    for video in videos:

        cap = cv2.VideoCapture(video)

        total_frames = 0
        detected_frames = 0
        lower_body_frames = 0

        hip_visibility = []
        knee_visibility = []
        ankle_visibility = []

        fps = cap.get(cv2.CAP_PROP_FPS)

        sample_interval = max(1, int(fps * 0.5))

        frame_number = 0

        print("\nAnalyzing:", os.path.basename(video))

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            if frame_number % sample_interval == 0:

                total_frames += 1

                frame = cv2.resize(
                    frame, (960, 540)
                )

                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                output = pose.process(rgb)

                if output.pose_landmarks:

                    detected_frames += 1

                    landmarks = output.pose_landmarks.landmark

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

                    hip_avg = sum(hips) / 2
                    knee_avg = sum(knees) / 2
                    ankle_avg = sum(ankles) / 2

                    hip_visibility.append(hip_avg)
                    knee_visibility.append(knee_avg)
                    ankle_visibility.append(ankle_avg)

                    if min(
                        hip_avg,
                        knee_avg,
                        ankle_avg
                    ) >= 0.5:

                        lower_body_frames += 1

            frame_number += 1

        cap.release()

        detection_rate = (
            detected_frames / total_frames * 100
            if total_frames else 0
        )

        lower_body_rate = (
            lower_body_frames / total_frames * 100
            if total_frames else 0
        )

        results.append({

            "video": os.path.basename(video),

            "sampled_frames": total_frames,

            "detected_frames": detected_frames,

            "pose_detection_percent": round(
                detection_rate, 2
            ),

            "lower_body_visible_percent": round(
                lower_body_rate, 2
            ),

            "hip_visibility": round(
                sum(hip_visibility) / len(hip_visibility), 3
            ) if hip_visibility else 0,

            "knee_visibility": round(
                sum(knee_visibility) / len(knee_visibility), 3
            ) if knee_visibility else 0,

            "ankle_visibility": round(
                sum(ankle_visibility) / len(ankle_visibility), 3
            ) if ankle_visibility else 0

        })

        print(
            "Detection:", round(detection_rate, 2),
            "% | Lower body:", round(lower_body_rate, 2), "%"
        )

df = pd.DataFrame(results)

df = df.sort_values(
    by="lower_body_visible_percent",
    ascending=False
)

output = os.path.join(
    OUTPUT_DIR,
    "pose_quality_report.csv"
)

df.to_csv(output, index=False)

print("\n========== POSE QUALITY REPORT ==========\n")

print(df.to_string(index=False))

print("\nReport saved:", output)
