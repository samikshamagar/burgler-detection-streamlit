import cv2
from ultralytics import YOLO

# ✅ YOUR VIDEO PATH
video_path = r"C:\Users\91935\OneDrive\Desktop\Computer_Vision\street.mp4"

# 🔴 Open video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Cannot open video")
    exit()

print("✅ Video opened successfully")

# 🔴 Load YOLO model
print("Loading YOLO...")
model = YOLO("yolov8n.pt")
print("Model loaded!")

# 🔴 Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:
    fps = 25

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"FPS: {fps}, Resolution: {width}x{height}")

# 🔴 Output video writer
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('annotated_street.avi', fourcc, fps, (width, height))

print("Processing started... Press 'q' to stop")

# 🔁 Loop
while True:
    ret, frame = cap.read()
    
    if not ret:
        print("End of video")
        break

    # 🔴 YOLO detection (person class = 0)
    results = model(frame, classes=[0])

    # 🔴 Draw boxes
    annotated_frame = results[0].plot()

    # 🔴 Save frame
    out.write(annotated_frame)

    # 🔴 Show video
    cv2.imshow("YOLO Detection", annotated_frame)

    # 🔴 Exit key
    key = cv2.waitKey(25)
    if key == ord('q') or key == 27:
        break

# 🔴 Release everything
cap.release()
out.release()
cv2.destroyAllWindows()

print("✅ Done! Output saved as 'annotated_street.avi'")