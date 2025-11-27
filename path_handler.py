# path_handler.py

def analyze_path(frame_width, results):
    """
    Analyzes object positions in the frame to determine which path is safe:
    - Screen divided into LEFT / CENTER / RIGHT regions.
    - Returns object direction info + a navigation message.

    Args:
        frame_width (int): width of processed frame (e.g., 640)
        results: YOLO detection results with .boxes and .names

    Returns:
        objects_with_direction: list of (object_name, direction)
        message: suggested navigation advice
    """

    # Region boundaries
    left_end = frame_width // 3
    center_end = 2 * frame_width // 3

    objects_in_left = []
    objects_in_center = []
    objects_in_right = []

    objects_with_direction = []  # (name, direction)

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        center_x = (x1 + x2) // 2
        name = results.names[int(box.cls[0])] if hasattr(results, "names") else "object"

        if center_x < left_end:
            objects_in_left.append(name)
            objects_with_direction.append((name, "left"))
        elif center_x < center_end:
            objects_in_center.append(name)
            objects_with_direction.append((name, "center"))
        else:
            objects_in_right.append(name)
            objects_with_direction.append((name, "right"))

    # -------------------------
    # Generate navigation message
    # -------------------------
    if objects_in_center:
        if not objects_in_left:
            message = "Center is blocked. Left path is free."
        elif not objects_in_right:
            message = "Center is blocked. Right path is free."
        else:
            message = "All forward paths blocked. Stop and wait."
    else:
        message = "Center path is clear. Move straight safely."

    return objects_with_direction, message
