# detection.py

from ultralytics import YOLO
import torch

# -------------------------------------------------
# Load YOLO model ONLY ONCE (global for FastAPI)
# -------------------------------------------------

# Detect if GPU is available
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load a chosen model (you can change to yolov8n, yolov8m, etc.)
# yolov8s is balanced: speed + accuracy
model = YOLO("yolov8n.pt").to("cuda")


# -------------------------------------------------
# Detection Function
# -------------------------------------------------
def detect_objects(tensor_frame):
    """
    Performs YOLO inference using an already loaded model.
    Args:
        tensor_frame: preprocessed CUDA FP16 tensor (1,3,640,640)
    Returns:
        results: processed detection results
        model: global YOLO model reference (for class names)
    """

    # Run inference with GPU optimizations
    results = model(
        tensor_frame,
        device=device,
        half=True,      # FP16 inference
        verbose=False   # suppress logging
    )[0]

    return results, model
