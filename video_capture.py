import cv2
import streamlit as st
import numpy as np
from pathlib import Path

# Page configuration
st.set_page_config(page_title="Motion Detection", layout="wide")
st.title("🎥 Motion Detection with OpenCV")

# Sidebar controls
st.sidebar.header("Settings")
threshold_value = st.sidebar.slider("Motion Threshold", 10, 100, 30)
min_contour_area = st.sidebar.slider("Minimum Contour Area", 100, 2000, 500)
blur_kernel = st.sidebar.slider("Blur Kernel Size", 5, 51, 21, step=2)
show_diff = st.sidebar.checkbox("Show Difference Map", False)
process_every_nth_frame = st.sidebar.slider("Process Every N Frames", 1, 10, 1)

# Video source selection
st.sidebar.header("Video Source")
video_source = st.sidebar.radio("Choose video source:", ["Upload File", "Enter Path"])

video_path = None
if video_source == "Upload File":
    uploaded_file = st.sidebar.file_uploader("Choose a video file", type=["mp4", "avi", "mov", "mkv"])
    if uploaded_file:
        # Save uploaded file temporarily
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        video_path = temp_path
else:
    video_path = st.sidebar.text_input("Enter video path:", 
                                       value="C:/Users/91935/Downloads/GMT20250920-023204_Recording_1920x1120.mp4")

if video_path:
    # Open video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        st.error(f"Error: Cannot open video at {video_path}")
    else:
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Frames", total_frames)
        with col2:
            st.metric("FPS", f"{fps:.2f}")
        with col3:
            st.metric("Resolution", f"{frame_width}x{frame_height}")
        with col4:
            st.metric("Duration", f"{total_frames/fps:.1f}s")
        
        # Frame selection
        start_frame = st.slider("Start Frame", 0, total_frames - 1, 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        # Process video
        ret, prev_frame = cap.read()
        
        if not ret:
            st.error("Error: Cannot read first frame")
        else:
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            prev_gray = cv2.GaussianBlur(prev_gray, (blur_kernel, blur_kernel), 0)
            
            frame_count = start_frame
            motion_frames = []
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Create placeholders for display
            col1, col2 = st.columns(2)
            with col1:
                image_placeholder = st.empty()
            if show_diff:
                with col2:
                    diff_placeholder = st.empty()
            
            frame_data = st.empty()
            
            while True:
                ret, current_frame = cap.read()
                if not ret:
                    status_text.info("✅ End of video reached")
                    break
                
                # Process every nth frame
                if (frame_count - start_frame) % process_every_nth_frame != 0:
                    frame_count += 1
                    progress = min(frame_count / total_frames, 1.0)
                    progress_bar.progress(progress)
                    continue
                
                # Convert to grayscale
                current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
                current_gray = cv2.GaussianBlur(current_gray, (blur_kernel, blur_kernel), 0)
                
                # Frame difference
                diff = cv2.absdiff(prev_gray, current_gray)
                
                # Threshold
                _, thresh = cv2.threshold(diff, threshold_value, 255, cv2.THRESH_BINARY)
                
                # Remove noise
                thresh = cv2.dilate(thresh, None, iterations=2)
                
                # Find contours
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                motion_detected = False
                
                for contour in contours:
                    if cv2.contourArea(contour) < min_contour_area:
                        continue
                    
                    motion_detected = True
                    x, y, w, h = cv2.boundingRect(contour)
                    cv2.rectangle(current_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                # Show status
                status_label = "🔴 Motion Detected" if motion_detected else "🟢 No Motion"
                cv2.putText(current_frame, status_label, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(current_frame, f"Frame: {frame_count}", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                if motion_detected:
                    motion_frames.append(frame_count)
                
                # Display
                display_frame = cv2.cvtColor(current_frame, cv2.COLOR_BGR2RGB)
                with col1:
                    image_placeholder.image(display_frame, use_column_width=True)
                
                if show_diff:
                    with col2:
                        diff_placeholder.image(thresh, use_column_width=True, caption="Difference Map")
                
                frame_data.text(f"Frame: {frame_count} | {status_label}")
                
                # Update
                prev_gray = current_gray
                frame_count += 1
                progress = min(frame_count / total_frames, 1.0)
                progress_bar.progress(progress)
        
        cap.release()
        
        # Summary
        st.divider()
        st.subheader("📊 Motion Detection Summary")
        if motion_frames:
            st.success(f"Motion detected in {len(motion_frames)} frames")
            st.write(f"Motion frames: {motion_frames[:20]}{'...' if len(motion_frames) > 20 else ''}")
        else:
            st.info("No motion detected in the video")
else:
    st.info("👈 Please provide a video source in the sidebar to begin")
