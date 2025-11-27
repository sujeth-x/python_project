# risk_alert.py

from tts import speak

# ---------------------------------------------
# Thresholds (meters)
# ---------------------------------------------
ALERT_DISTANCE_THRESHOLD = 0.10   # 10 cm → immediate danger
ALERT_REPEAT_COUNT = 1            # how many times to speak alert


def check_risk(distances_dict):
    """
    Checks if ANY detected object is below danger threshold.

    Args:
        distances_dict: {object_name: distance_in_meters}

    Returns:
        True if dangerous, False otherwise
    """
    for obj, dist in distances_dict.items():
        if dist is not None and dist <= ALERT_DISTANCE_THRESHOLD:
            return True
    return False


def alert_user(distances_dict):
    """
    Speaks a warning message if a dangerous object is too close.
    Automatically triggered inside FastAPI /vision/frame endpoint.

    Args:
        distances_dict: {object_name: distance_in_meters}

    Behavior:
    - If any object <= ALERT_DISTANCE_THRESHOLD → speak warning
    - Prevents blocking by not waiting for TTS to finish
    """

    if check_risk(distances_dict):
        for _ in range(ALERT_REPEAT_COUNT):
            speak("Warning! Object too close. Please be careful!")
