import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
import os
import argparse

# Initialize MediaPipe
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


def calculate_angle(a, b, c):

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(
        c[1] - b[1],
        c[0] - b[0]
    ) - np.arctan2(
        a[1] - b[1],
        a[0] - b[0]
    )

    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180:
        angle = 360 - angle

    return angle


def process_video(input_path, output_path, csv_path):

    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        raise ValueError("Could not open input video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        fps = 30

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise ValueError("Could not create output video")

    results_data = []

    frame_number = 0

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        while cap.isOpened():

            success, frame = cap.read()

            if not success:
                break

            frame_number += 1

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = pose.process(rgb_frame)

            if results.pose_landmarks:

                landmarks = results.pose_landmarks.landmark

                # Extract landmarks
                landmark_data = {
                    "frame": frame_number,
                    "timestamp": frame_number / fps
                }

                for index, landmark in enumerate(landmarks):

                    name = mp_pose.PoseLandmark(
                        index
                    ).name.lower()

                    landmark_data[f"{name}_x"] = landmark.x
                    landmark_data[f"{name}_y"] = landmark.y
                    landmark_data[f"{name}_z"] = landmark.z

                    landmark_data[
                        f"{name}_visibility"
                    ] = landmark.visibility

                # Calculate joint angles

                def point(landmark):
                    return [
                        landmarks[landmark.value].x,
                        landmarks[landmark.value].y
                    ]

                left_knee = calculate_angle(
                    point(mp_pose.PoseLandmark.LEFT_HIP),
                    point(mp_pose.PoseLandmark.LEFT_KNEE),
                    point(mp_pose.PoseLandmark.LEFT_ANKLE)
                )

                right_knee = calculate_angle(
                    point(mp_pose.PoseLandmark.RIGHT_HIP),
                    point(mp_pose.PoseLandmark.RIGHT_KNEE),
                    point(mp_pose.PoseLandmark.RIGHT_ANKLE)
                )

                left_hip = calculate_angle(
                    point(mp_pose.PoseLandmark.LEFT_SHOULDER),
                    point(mp_pose.PoseLandmark.LEFT_HIP),
                    point(mp_pose.PoseLandmark.LEFT_KNEE)
                )

                right_hip = calculate_angle(
                    point(mp_pose.PoseLandmark.RIGHT_SHOULDER),
                    point(mp_pose.PoseLandmark.RIGHT_HIP),
                    point(mp_pose.PoseLandmark.RIGHT_KNEE)
                )

                landmark_data["left_knee_angle"] = left_knee
                landmark_data["right_knee_angle"] = right_knee

                landmark_data["left_hip_angle"] = left_hip
                landmark_data["right_hip_angle"] = right_hip

                landmark_data["knee_angle_asymmetry"] = abs(
                    left_knee - right_knee
                )

                results_data.append(landmark_data)

                # Draw skeleton
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS
                )

                cv2.putText(
                    frame,
                    f"L Knee: {left_knee:.1f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"R Knee: {right_knee:.1f}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            writer.write(frame)

            if frame_number % 100 == 0:
                print(f"Processed {frame_number} frames")

    cap.release()
    writer.release()

    # Export landmark information
    df = pd.DataFrame(results_data)

    df.to_csv(csv_path, index=False)

    print("\n================================")
    print("VIDEO PROCESSING COMPLETED")
    print("================================")

    print("Frames processed:", frame_number)
    print("Frames with detected pose:", len(df))
    print("Output video:", output_path)
    print("Landmark CSV:", csv_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)

    args = parser.parse_args()

    os.makedirs("video-processing/output", exist_ok=True)
    os.makedirs("video-processing/reports", exist_ok=True)

    filename = os.path.splitext(
        os.path.basename(args.input)
    )[0]

    output_video = (
        f"video-processing/output/{filename}_pose.mp4"
    )

    output_csv = (
        f"video-processing/reports/{filename}_landmarks.csv"
    )

    process_video(
        args.input,
        output_video,
        output_csv
    )