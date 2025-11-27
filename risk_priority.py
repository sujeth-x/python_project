# risk_priority.py

def calculate_risk_priority(last_distances):
    """
    Assigns a risk priority based on detected object distances.

    Rules:
      - Distance < 0.10 m → HIGH risk
      - 0.10 m <= Distance <= 0.50 m → MEDIUM risk
      - Distance > 0.50 m → LOW risk

    Args:
        last_distances: dict {object_name: distance_in_meters}

    Returns:
        str message, e.g.: "Risk priority: High"
    """

    if not last_distances:
        return "No objects detected, safe to move"

    highest_risk = "Low"

    for obj, dist in last_distances.items():
        if dist is None:
            continue

        if dist < 0.10:
            highest_risk = "High"
            break
        elif 0.10 <= dist <= 0.50 and highest_risk != "High":
            highest_risk = "Medium"

    return f"Risk priority: {highest_risk}"
