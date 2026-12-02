import cv2
import mediapipe as mp
import os

VIDEO_DIR = "video-processing/input/raw"
OUTPUT_DIR = "video-processing/reports/pose_previews"

os.makedirs(OUTPUT_DIR, exist_ok=True)

selected_videos = [
    "7187051-hd_1920_1080_24fps.mp4",
    "7187057-hd_1920_1080_24fps.mp4",
    "15436958-hd_1906_1080_30fps.mp4",
    "15436959-hd_1906_1080_30fps.mp4"
]

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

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

        output_name = filename.replace(".mp4", "_pose.mp4")

        output_path = os.path.join(
            OUTPUT_DIR,
            output_name
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (new_width, new_height)
        )

        print("\nProcessing:", filename)

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.resize(
                frame,
                (new_width, new_height)
            )

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            result = pose.process(rgb)

            if result.pose_landmarks:

                mp_drawing.draw_landmarks(
                    frame,
                    result.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS
                )

            writer.write(frame)

        cap.release()
        writer.release()

        print("Saved:", output_path)

print("\nAll pose previews generated!")
