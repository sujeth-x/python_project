# distance.py

import collections

# -------------------------------------------------
# Approximate real-world heights (meters) for objects
# -------------------------------------------------
OBJECT_HEIGHTS = {
    "person": 1.7,
    "car": 1.5,
    "bicycle": 1.0,
    "bus": 3.0,
    "motorcycle": 1.2,
    "dog": 0.6,
    "cat": 0.25,
    "traffic light": 3.0,
    "bench": 0.9,
    "chair": 0.9,
    "bottle": 0.25,
    "stop sign": 2.0,
    "cow": 1.4,
    "horse": 1.6,
    "truck": 3.0,
    "giraffe": 5.5,
    "elephant": 3.3,
    # you can extend this list as needed
}

# -------------------------------------------------
# Focal length for YOUR camera (adjustable)
# You can calibrate later for more precision.
# -------------------------------------------------
FOCAL_LENGTH = 140  # in pixels

# -------------------------------------------------
# Distance smoothing buffer (prevents rapid fluctuations)
# -------------------------------------------------
distance_buffers = collections.defaultdict(
    lambda: collections.deque(maxlen=5)  # moving average
)

# -------------------------------------------------
# Distance Estimation Using Pinhole Camera Formula
# -------------------------------------------------
def estimate_distance_meters(obj_name, bbox_height_px):
    """
    Args:
        obj_name: class name from YOLO
        bbox_height_px: bounding-box height in pixels
    Returns:
        Distance in meters (float) or None if invalid
    """
    if obj_name not in OBJECT_HEIGHTS or bbox_height_px <= 0:
        return None

    real_height_m = OBJECT_HEIGHTS[obj_name]

    # d = (H * f) / h
    distance_m = (real_height_m * FOCAL_LENGTH) / bbox_height_px

    # Smooth distance using moving average
    distance_buffers[obj_name].append(distance_m)
    smoothed = sum(distance_buffers[obj_name]) / len(distance_buffers[obj_name])

    return round(smoothed, 2)


# -------------------------------------------------
# Get distance list for all bounding boxes
# -------------------------------------------------
def get_frame_distances(boxes, model):
    """
    Args:
        boxes: YOLO boxes array
        model: YOLO model (to read class names)
    Returns:
        List of tuples: (class_name, distance_in_meters)
    """
    distances = []

    for box in boxes:
        cls = int(box.cls[0])
        name = model.names[cls]

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        bbox_height = y2 - y1

        distance = estimate_distance_meters(name, bbox_height)
        distances.append((name, distance))

    return distances
