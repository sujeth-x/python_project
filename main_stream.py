# ================== main_stream.py ==================
import cv2
import time
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from threading import Thread

# -------- YOLO + Our Modules -----------
from preprocess import preprocess
from detection import detect_objects
from distance import get_frame_distances
from path_handler import analyze_path
from risk_priority import calculate_risk_priority
from risk_alert import alert_user
from query_handler import extract_intent_entities
from llm_helper import query_llm     # Uses Gemini or any LLM
# from tts import speak  # Optional laptop voice
# ---------------------------------------

import torch
torch.backends.cudnn.benchmark = True

app = FastAPI(title="IRuin Visual Reasoning Assistant")

# Allow access from phone browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ======= IRuin Webcam Source (index=1) ========
cv2.ocl.setUseOpenCL(False)
cv2.setUseOptimized(True)
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FPS, 60)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ======= Shared State for Frame and Answers ========
scene_state = {
    "detections": [],
    "objects_in_path": [],
    "path_message": "",
    "last_distances": {},
    "risk_priority": "No objects yet",
    "last_answer": ""
}

# ---------- Model for Query Requests ----------
class QueryRequest(BaseModel):
    query: str


@app.get("/health")
async def health():
    return {"status": "ok", "camera_open": cap.isOpened()}


# =============== STREAM VIDEO ===============
def generate_frames():
    global scene_state
    prev_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        resized_frame = cv2.resize(frame, (640, 640))
        tensor = preprocess(resized_frame)
        results, model = detect_objects(tensor)

        detections = []
        frame_width = resized_frame.shape[1]

        # Path & Distance
        objects_in_path, path_message = analyze_path(frame_width, results)
        distances_list = get_frame_distances(results.boxes, model)
        last_distances = {obj: dist for obj, dist in distances_list if dist is not None}

        # Risk & Alerts
        alert_user(last_distances)
        risk_priority = calculate_risk_priority(last_distances)

        # Draw
        for box, (name, distance_m) in zip(results.boxes, distances_list):
            detections.append(name)
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            label = f"{name} {distance_m:.2f}m" if distance_m else name
            cv2.rectangle(resized_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(resized_frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # FPS
        curr_time = time.time()
        fps = 1/(curr_time-prev_time) if prev_time else 0
        prev_time = curr_time
        cv2.putText(resized_frame, f"FPS: {int(fps)}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Overlay Path + Risk
        cv2.putText(resized_frame, path_message, (15, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        cv2.putText(resized_frame, risk_priority, (15, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        # Update scene state for queries
        scene_state["detections"] = detections
        scene_state["objects_in_path"] = objects_in_path
        scene_state["path_message"] = path_message
        scene_state["last_distances"] = last_distances
        scene_state["risk_priority"] = risk_priority

        # Encode
        _, buffer = cv2.imencode(".jpg", resized_frame)
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")


@app.get("/video")
async def video_feed():
    return StreamingResponse(generate_frames(),
           media_type="multipart/x-mixed-replace; boundary=frame")


# ============== NON-BLOCKING QUERY ================
@app.post("/query")
async def query_vision(req: QueryRequest):
    raw_text = req.query.strip()

    if not raw_text:
        return {"reply": "Ask something..."}

    if not scene_state["detections"]:
        return {"reply": "Waiting for camera..."}

    # Do LLM in background thread
    def process_query():
        intent, entities = extract_intent_entities(raw_text)
        reply = query_llm(
            raw_text,
            intent,
            entities,
            scene_state["objects_in_path"],
            last_distances=scene_state["last_distances"],
            risk_priority=scene_state["risk_priority"],
            detections=scene_state["detections"]
        )
        scene_state["last_answer"] = reply  # Save result for polling

    Thread(target=process_query).start()

    return {"reply": "🤖 Understanding..."}   # Instant response


@app.get("/result")
async def get_last_answer():
    return {"reply": scene_state.get("last_answer", "")}


# ========= START SERVER =================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
