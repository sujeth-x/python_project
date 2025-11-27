import torch
from ultralytics import YOLO
import time
import numpy as np

# -----------------------------
# Device Setup
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("\n🔍 CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# -----------------------------
# Load Model on GPU
# -----------------------------
model = YOLO("yolov8s.pt")
model.to(device)
model.fuse()             # Fuse layers for higher speed

# -----------------------------
# Example Input (Tensor on GPU)
# -----------------------------
dummy = np.zeros((640, 640, 3), dtype=np.uint8)

# Warm-up runs
for _ in range(10):
    model(dummy, device=device, half=True)

# -----------------------------
# Benchmark Inference
# -----------------------------
N = 50  # number of runs for average FPS

start = time.time()
for _ in range(N):
    model(dummy, device=device, half=True)
gpu_time = (time.time() - start) / N

print(f"\n⚡ Avg GPU inference time: {gpu_time:.4f} sec")
print(f"🚀 Estimated FPS: {1/gpu_time:.2f} FPS")
