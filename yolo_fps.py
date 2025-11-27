import cv2
import time
from ultralytics import YOLO

# ------------------ GPU Optimization ------------------
import torch
torch.backends.cudnn.benchmark = True

# ------------------ Use IRuin Camera ------------------
# direct OpenCV capture (no WebcamStream needed)
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)  # <-- your IRuin cam index

cap.set(cv2.CAP_PROP_FPS, 60)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ------------------ Load YOLO Model on GPU ------------------
model = YOLO("yolov8n.pt").to("cuda")   # nano = fastest

IMG_SIZE = 416  # lower resolution = faster

prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera disconnected or not found.")
        break

    # ------------------ YOLO Inference ------------------
    results = model(frame, imgsz=IMG_SIZE, verbose=False)

    # ------------------ Draw YOLO Predictions ------------------
    annotated = results[0].plot()

    # ------------------ FPS ------------------
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time else 0
    prev_time = curr_time
    cv2.putText(annotated, f"FPS: {int(fps)}", (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # ------------------ Display ------------------
    cv2.imshow("IRuin YOLOv8 GPU", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
