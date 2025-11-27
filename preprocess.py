# preprocess.py

import cv2
import numpy as np
import torch

def preprocess(frame):
    """
    Preprocessing for YOLOv8 input:
    - Frame must already be resized to (640, 640) in main.py
    - Convert BGR -> RGB
    - Normalize to [0,1]
    - Convert to tensor (CHW)
    - Move to GPU (FP16)
    """

    # Convert BGR to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Normalize [0..255] -> [0..1]
    normalized = rgb / 255.0

    # HWC -> CHW + make batch
    tensor = np.transpose(normalized, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)

    # Numpy -> Torch tensor (FP16 on CUDA)
    tensor = torch.from_numpy(tensor).cuda().half().contiguous()

    return tensor
