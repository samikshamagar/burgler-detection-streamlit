import cv2
from ultralytics import YOLO
import numpy as np
from collections import defaultdict, deque
import os

# ✅ Correct full path
video_path = r"C:\Users\91935\OneDrive\Desktop\Computer_Vision\football.mp4"

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(video_path)

# 🔴 Check video
if not cap.isOpened():
    print("❌ Cannot open video")
    exit()

# 🔴 Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:
    fps = 25

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 🔴 Output file name
base_name = os.path.splitext(os.path.basename(video_path))[0]
output_filename = f"{base_name}_annotated.mp4"

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_filename, fourcc, fps, (width, height))

print(f"Saving annotated video as: {output_filename}")

# 🔴 Tracking helpers
id_map = {}
next_id = 1

trail = defaultdict(lambda: deque(maxlen=30))
appear = defaultdict(int)

# 🔁 Loop
while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video")
        break

    # 🔴 Track sports ball (class 32)
    res = model.track(frame, classes=[32], persist=True, verbose=False)

    annotated_frame = frame.copy()

    if res[0].boxes is not None and res[0].boxes.id is not None:
        boxes = res[0].boxes.xyxy.cpu().numpy()
        ids = res[0].boxes.id.cpu().numpy()

        for box, oid in zip(boxes, ids):
            oid = int(oid)
            x1, y1, x2, y2 = map(int, box)

            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            appear[oid] += 1

            # assign stable ID after few frames
            if appear[oid] >= 5 and oid not in id_map:
                id_map[oid] = next_id
                next_id += 1

            if oid in id_map:
                sid = id_map[oid]
                trail[oid].append((cx, cy))

                # bounding box
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

                # ID text
                cv2.putText(annotated_frame, f'ID: {sid}', (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                # center point
                cv2.circle(annotated_frame, (cx, cy), 5, (0, 255, 0), -1)

                # trail
                pts = list(trail[oid])
                for i in range(1, len(pts)):
                    cv2.line(annotated_frame, pts[i-1], pts[i], (0, 255, 255), 2)

    # 🔴 Write output video
    out.write(annotated_frame)

    # 🔴 Show video
    cv2.imshow("Tracking", annotated_frame)

    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

# 🔴 Cleanup
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"✅ Video saved successfully as: {output_filename}")