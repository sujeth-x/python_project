import cv2
import numpy as np
from PIL import Image
import io

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# ------- Your modules -------
from preprocess import preprocess
from detection import detect_objects, model as yolo_model
from distance import get_frame_distances
from path_handler import analyze_path
from risk_priority import calculate_risk_priority
   # or: from risk_priority import ...
from risk_alert import alert_user
from query_handler import extract_intent_entities
from llm_helper import query_llm
from ollama_helper import query_ollama
# from tts import speak   # optional, if you want laptop voice
# ----------------------------

app = FastAPI(title="AI Visual Reasoning Assistant")

# Allow requests from mobile browser / any origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global scene state (latest frame info + model selection)
scene_state = {
    "detections": [],
    "objects_in_path": [],
    "path_message": "",
    "last_distances": {},
    "risk_priority": "No objects detected, safe to move",
    "llm": "gemini",   # default model: "gemini" or an Ollama model name like "llama3"
}


class QueryRequest(BaseModel):
    query: str


def load_image_to_cv2(image_bytes: bytes):
    """
    Convert raw image bytes into an OpenCV BGR frame.
    """
    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    np_img = np.array(pil_img)
    frame = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
    return frame


@app.get("/health")
async def health():
    return {"status": "ok", "detail": "Vision assistant API is running"}


@app.post("/vision/frame")
async def process_frame(file: UploadFile = File(...)):
    """
    Accepts a single image/frame from the phone,
    runs YOLO + distance + path + risk,
    and stores the latest scene state.
    """
    try:
        image_bytes = await file.read()
        frame = load_image_to_cv2(image_bytes)

        # Resize to 640x640 as in your original pipeline
        resized_frame = cv2.resize(frame, (640, 640))

        # Preprocess and run YOLO
        tensor = preprocess(resized_frame)
        results, model = detect_objects(tensor)

        frame_width = resized_frame.shape[1]

        # Path analysis (left / center / right)
        objects_in_path, path_message = analyze_path(frame_width, results)

        # Distance estimation
        distances_list = get_frame_distances(results.boxes, model)

        detections = []
        last_distances = {}
        objects_info = []

        for box, (name, dist_m) in zip(results.boxes, distances_list):
            detections.append(name)
            if dist_m is not None:
                last_distances[name] = dist_m

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            objects_info.append({
                "name": name,
                "distance_m": dist_m,
                "bbox": [x1, y1, x2, y2],
            })

        # Risk priority
        risk_priority = calculate_risk_priority(last_distances)

        # Optional: voice warning on laptop for very close objects
        alert_user(last_distances)

        # Update global scene state
        scene_state["detections"] = detections
        scene_state["objects_in_path"] = objects_in_path
        scene_state["path_message"] = path_message
        scene_state["last_distances"] = last_distances
        scene_state["risk_priority"] = risk_priority

        response = {
            "message": "frame processed",
            "detections": detections,
            "objects": objects_info,
            "objects_in_path": objects_in_path,
            "path_message": path_message,
            "risk_priority": risk_priority,
        }

        return JSONResponse(content=response)

    except Exception as e:
        return JSONResponse(
            content={"error": str(e)},
            status_code=500
        )


@app.post("/query")
async def query_vision(req: QueryRequest):
    """
    Accepts a text query and answers based on the last processed frame.
    Uses Gemini or an Ollama model depending on selected LLM.
    """
    raw_text = req.query.strip()

    if not raw_text:
        return {"reply": "Please say or type a question."}

    # Command: switch model (e.g., "use model llama3" or "use model gemini")
    if raw_text.lower().startswith("use model"):
        selected = raw_text.lower().split("use model", 1)[-1].strip()
        if not selected:
            return {"reply": "Please specify a model name after 'use model'."}
        scene_state["llm"] = selected
        return {"reply": f"Switched model to {selected}", "model": selected}

    # Ensure we have at least one processed frame
    if not scene_state["detections"]:
        return {"reply": "I need a camera frame first. Please point the camera and wait a moment."}

    # NLP: extract intent + entities from text
    intent, entities = extract_intent_entities(raw_text)

    llm_name = scene_state.get("llm", "gemini")

    # Decide which LLM backend to use
    if llm_name in ["gemini", "google"]:
        reply = query_llm(
            raw_text,
            intent,
            entities,
            scene_state["objects_in_path"],
            last_distances=scene_state["last_distances"],
            risk_priority=scene_state["risk_priority"],
            detections=scene_state["detections"],
        )
    else:
        # Use local Ollama model (e.g., llama3, deepseek-r1)
        reply = query_ollama(
            raw_text,
            intent,
            entities,
            scene_state["objects_in_path"],
            last_distances=scene_state["last_distances"],
            risk_priority=scene_state["risk_priority"],
            detections=scene_state["detections"],
            model=llm_name,
        )

    # Optional: have the laptop speak the reply (non-blocking implementation recommended)
    # speak(reply)

    return {
        "reply": reply,
        "model": llm_name,
        "intent": intent,
        "entities": entities,
        "context": {
            "detections": scene_state["detections"],
            "objects_in_path": scene_state["objects_in_path"],
            "path_message": scene_state["path_message"],
            "last_distances": scene_state["last_distances"],
            "risk_priority": scene_state["risk_priority"],
        }
    }


@app.post("/audio")
async def process_audio(file: UploadFile = File(...)):
    """
    Placeholder for future: accept audio file from phone,
    run STT on server, then same logic as /query.
    """
    audio_bytes = await file.read()
    filename = file.filename

    # TODO (future):
    # - Save audio_bytes to a temp file
    # - Run your STT model (e.g., Whisper, Vosk)
    # - Get text, then call extract_intent_entities + query_llm/query_ollama

    return {
        "message": f"Received audio file: {filename}",
        "note": "STT + intent handling not implemented yet on /audio."
    }


if __name__ == "__main__":
    # Host 0.0.0.0 so phone on same WiFi can reach it
    uvicorn.run(app, host="0.0.0.0", port=8000)
