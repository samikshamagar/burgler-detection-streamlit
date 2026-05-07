import cv2
import numpy as np
from ultralytics import YOLO
import mediapipe as mp
import os

# 🔴 YOLO model
yolo_model = YOLO("yolov8n.pt")

# 🔴 Mediapipe setup
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# 🔴 Video path (CHANGE THIS IF NEEDED)
video_path = r"C:\Users\91935\OneDrive\Desktop\Computer_Vision\shoplifting.mp4"

cap = cv2.VideoCapture(video_path)

# 🔴 Check video
if not cap.isOpened():
    print("❌ Cannot open video")
    exit()

# 🔴 Video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
if fps == 0:
    fps = 25

width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 🔴 Output video
output_path = r"C:\Users\91935\OneDrive\Desktop\Computer_Vision\shoplifting_annotated.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))


# 🔴 FUNCTION (fixed correctly)
def detect_suspicious_pose(landmarks):
    if not landmarks:
        return False, ""

    nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
    left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
    right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
    left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
    right_knee = landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value]

    hip_y = (left_hip.y + right_hip.y) / 2
    shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
    knee_y = (left_knee.y + right_knee.y) / 2

    # Rule 1: Hands up
    if left_wrist.y < nose.y and right_wrist.y < nose.y:
        return True, "Hands Up Detected"

    # Rule 2: Crouching
    torso_len = abs(hip_y - shoulder_y)
    thigh_len = abs(knee_y - hip_y)
    if thigh_len < 0.4 * torso_len:
        return True, "Crouching Detected"

    # Rule 3: Lying down
    if (
        abs(shoulder_y - hip_y) < 0.05
        and abs(knee_y - hip_y) < 0.05
        and abs(knee_y - shoulder_y) < 0.05
    ):
        return True, "Lying Down Detected"

    # Rule 4: Crawling
    if abs(hip_y - knee_y) < 0.05 and shoulder_y < hip_y:
        return True, "Crawling Detected"

    # Rule 5: Fall
    if (
        nose.y > hip_y
        and abs(shoulder_y - hip_y) < 0.05
        and abs(knee_y - hip_y) < 0.05
        and abs(knee_y - shoulder_y) < 0.05
    ):
        return True, "Fall Detected"

    return False, ""


# 🔴 MAIN LOOP (fixed placement)
while True:

    ret, frame = cap.read()
    if not ret:
        print("End of video")
        break

    # YOLO (only person detection)
    results = yolo_model(frame, classes=[0], conf=0.5)
    annotated_frame = results[0].plot()

    # Mediapipe pose
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pose_results = pose.process(rgb_frame)

    suspicious, label = False, ""

    if pose_results.pose_landmarks:
        mp_drawing.draw_landmarks(
            annotated_frame,
            pose_results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

        landmarks = pose_results.pose_landmarks.landmark
        suspicious, label = detect_suspicious_pose(landmarks)

    # 🔴 Display suspicious
    if suspicious:
        cv2.putText(
            annotated_frame,
            f"Suspicious: {label}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    # 🔴 Save video
    out.write(annotated_frame)

    # 🔴 Show live
    cv2.imshow("Security System - Shoplifting", annotated_frame)

    if cv2.waitKey(25) & 0xFF == ord("q"):
        break


# 🔴 Cleanup
cap.release()
out.release()
cv2.destroyAllWindows()

print("✅ Done! Annotated video saved.")