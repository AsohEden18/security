# motion_yolo_clip.py

import cv2
import time
import os
from ultralytics import YOLO
from collections import deque

# ================== CONFIG ==================
COOLDOWN_SECONDS = 20        # wait time between saved clips
PRE_EVENT_SECONDS = 5        # seconds stored before detection
POST_EVENT_SECONDS = 3       # seconds recorded after detection
MOTION_AREA_THRESHOLD = 1200
YOLO_CONFIDENCE = 0.4
TARGET_CLASSES = ["person", "car", "bicycle", "motorcycle"]
# ============================================

last_saved_time = 0
os.makedirs("clips", exist_ok=True)

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0 or fps is None:
    fps = 20

buffer = deque(maxlen=int(fps * PRE_EVENT_SECONDS))

# Initialize background frame
ret, prev = cap.read()
if not ret:
    raise RuntimeError("Failed to read from camera")

prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
prev_gray = cv2.GaussianBlur(prev_gray, (21, 21), 0)

print("System started. Press 'q' to quit.")

# ================== MAIN LOOP ==================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    buffer.append(frame.copy())

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    diff = cv2.absdiff(prev_gray, gray)
    thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    motion_detected = any(
        cv2.contourArea(c) > MOTION_AREA_THRESHOLD for c in contours
    )

    current_time = time.time()
    status_text = "Monitoring"

    # Only run YOLO if motion AND cooldown expired
    if motion_detected and (current_time - last_saved_time > COOLDOWN_SECONDS):
        status_text = "Motion detected"

        results = model.predict(
            source=frame,
            conf=YOLO_CONFIDENCE,
            device="cpu",
            verbose=False
        )[0]

        detected_classes = []

        for r in results.boxes:
            cls = int(r.cls[0])
            name = model.names[cls]

            if name in TARGET_CLASSES:
                detected_classes.append(name)

                # Draw bounding box and label
                x1, y1, x2, y2 = map(int, r.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, name, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        if detected_classes:
            status_text = f"Detected: {', '.join(detected_classes)} – recording"

            ts = time.strftime("%Y%m%d-%H%M%S")
            out_path = f"clips/{ts}.mp4"

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            h, w = frame.shape[:2]
            out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

            # Write buffered frames (pre-event)
            for f in buffer:
                out.write(f)

            # Record post-event frames
            end_time = time.time() + POST_EVENT_SECONDS
            while time.time() < end_time:
                ret2, f2 = cap.read()
                if not ret2:
                    break
                out.write(f2)

            out.release()
            last_saved_time = current_time

            print("Saved clip:", out_path)

    # Overlay system status
    cv2.putText(
        frame,
        status_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Community Security Detection System", frame)
    prev_gray = gray

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ================== CLEANUP ==================
cap.release()
cv2.destroyAllWindows()


# this is the chenge we made
how are you doing today