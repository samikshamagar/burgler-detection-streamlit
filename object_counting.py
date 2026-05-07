import cv2
from ultralytics import YOLO
import numpy as np
import os

# ✅ Correct video path
video_path = r"C:\Users\91935\OneDrive\Desktop\Computer_Vision\bottles.mp4"

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(video_path)

# Check video
if not cap.isOpened():
    print("❌ Cannot open video")
    exit()

# Get video properties for output
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Create output video writer
input_filename = os.path.basename(video_path)
base_name = os.path.splitext(input_filename)[0]
output_filename = f"{base_name}_annotated.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_filename, fourcc, fps, (width, height))

print(f"💾 Saving annotated video as: {output_filename}")

unique_ids = set()

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("End of video")
        break

    # Track persons (0) and bottles (39)
    results = model.track(frame, classes=[0, 39], persist=True, verbose=False)

    annotated_frame = results[0].plot()

    # Extract IDs safely
    if results[0].boxes is not None and results[0].boxes.id is not None:
        ids = results[0].boxes.id.cpu().numpy()

        for oid in ids:
            unique_ids.add(int(oid))

    # Display count always
    cv2.putText(annotated_frame, f"Count: {len(unique_ids)}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Write the annotated frame to output video
    out.write(annotated_frame)

    cv2.imshow("Object Tracking", annotated_frame)

    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

cap.release()
out.release()  # Release the video writer
cv2.destroyAllWindows()

print(f"✅ Video saved successfully as: {output_filename}")