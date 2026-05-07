import cv2
import streamlit as st
import numpy as np
import os
import time

# --------------------------------
# PAGE SETTINGS
# --------------------------------

st.set_page_config(
    page_title="Motion Detection App",
    page_icon="🎥",
    layout="wide"
)

st.title("🎥 Motion Detection and Marking")

st.write("Upload a video to detect motion using OpenCV + Streamlit")

# --------------------------------
# USER INPUTS
# --------------------------------

frame_placeholder = st.empty()

save_motion = st.checkbox(
    "Save frames with motion",
    value=False
)

min_area = st.slider(
    "Minimum contour area for motion",
    min_value=100,
    max_value=5000,
    value=500,
    step=100
)

# --------------------------------
# VIDEO UPLOAD
# --------------------------------

video_file = st.file_uploader(
    "Upload a video",
    type=["mp4", "avi", "mov"]
)

cap = None

if video_file is not None:

    with open("temp_video.mp4", "wb") as tfile:
        tfile.write(video_file.read())

    cap = cv2.VideoCapture("temp_video.mp4")

# --------------------------------
# MOTION DETECTION
# --------------------------------

if cap is not None and cap.isOpened():

    ret, prev_frame = cap.read()

    if not ret:

        st.error("Could not read uploaded video.")

    else:

        # Resize frame
        prev_frame = cv2.resize(prev_frame, (640, 480))

        # Convert to grayscale
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

        # Blur to reduce noise
        prev_gray = cv2.GaussianBlur(prev_gray, (21, 21), 0)

        frame_count = 0

        while cap.isOpened():

            ret, current_frame = cap.read()

            if not ret:
                break

            # Resize frame
            current_frame = cv2.resize(current_frame, (640, 480))

            # Convert to grayscale
            current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)

            # Blur image
            current_gray = cv2.GaussianBlur(current_gray, (21, 21), 0)

            # Find frame difference
            diff = cv2.absdiff(prev_gray, current_gray)

            # Apply threshold
            _, thresh = cv2.threshold(
                diff,
                25,
                255,
                cv2.THRESH_BINARY
            )

            # Dilate image
            thresh = cv2.dilate(thresh, None, iterations=2)

            # Find contours
            contours, _ = cv2.findContours(
                thresh,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            motion_detected = False

            for contour in contours:

                if cv2.contourArea(contour) < min_area:
                    continue

                motion_detected = True

                x, y, w, h = cv2.boundingRect(contour)

                cv2.rectangle(
                    current_frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

            # Motion status text
            if motion_detected:

                cv2.putText(
                    current_frame,
                    "MOTION DETECTED",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

                # Save frames if enabled
                if save_motion:

                    if not os.path.exists("saved_frames"):
                        os.makedirs("saved_frames")

                    filename = f"saved_frames/motion_{frame_count}.jpg"

                    cv2.imwrite(filename, current_frame)

            else:

                cv2.putText(
                    current_frame,
                    "NO MOTION",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 0),
                    3
                )

            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(
                current_frame,
                cv2.COLOR_BGR2RGB
            )

            # Display frame
            frame_placeholder.image(
                frame_rgb,
                channels="RGB",
                use_container_width=True
            )

            # Update previous frame
            prev_gray = current_gray.copy()

            frame_count += 1

            # Small delay
            time.sleep(0.02)

        cap.release()

        st.success("Video processing completed successfully!")

# --------------------------------
# FOOTER
# --------------------------------

st.markdown("---")
st.write("Built using OpenCV + Streamlit")