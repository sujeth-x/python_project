# ollama_helper.py

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"  # default Ollama endpoint


def query_ollama(
    raw_text,
    intent,
    entities,
    path_data,
    last_distances=None,
    risk_priority=None,
    detections=None,
    model="llama3",
):
    """
    Query a local Ollama model using safety-focused visual context.

    Args:
        raw_text: user question
        intent: 'distance'/'path'/'risk'/'general'
        entities: dict {objects:[], directions:[]}
        path_data: list of (object_name, direction)
        last_distances: dict {object_name: distance_in_meters}
        risk_priority: string, e.g. "Risk priority: High"
        detections: list of detected object names
        model: Ollama model name, e.g. 'llama3', 'deepseek-r1'

    Returns:
        Short natural-language reply (str).
    """

    last_distances = last_distances or {}
    detections = detections or []
    path_data = path_data or []

    # Prepare simple strings for context
    obj_list = ", ".join(detections) if detections else "none"
    risk = risk_priority or "unknown"
    path_str = ", ".join([f"{o} ({d})" for o, d in path_data]) if path_data else "none"
    distance_str = ", ".join(
        [f"{o}: {dist} m" for o, dist in last_distances.items() if dist is not None]
    ) or "unknown"

    directions = ", ".join(entities.get("directions", [])) if entities else "not specified"
    objects_mentioned = ", ".join(entities.get("objects", [])) if entities else "none"

    # Safety-aware prompt
    prompt = f"""
You are a navigation safety assistant for a visually impaired user.

User query: {raw_text}
Intent: {intent}
Mentioned objects: {objects_mentioned}
Requested directions: {directions}

Vision context:
- Objects detected: {obj_list}
- Object distances: {distance_str}
- Path directions: {path_str}
- Overall risk: {risk}

Rules:
- If any object is closer than 0.10 meters, clearly tell the user to STOP immediately.
- If center path is blocked but side paths are free, suggest a safe direction: left or right.
- If path is clear and no close obstacles, confirm it is safe to move.
- Always prioritize safety over convenience.
- Be concise and natural, maximum 10 words.
- Do NOT hallucinate objects that are not in context.
- If information is insufficient, say you are not sure, and advise caution.

Now answer the user with a short, clear instruction.
"""

    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,  # easier to handle in FastAPI
            },
            timeout=30,
        )

        resp.raise_for_status()
        data = resp.json()
        reply = data.get("response", "").strip()

        if not reply:
            return "I am not sure. Please move cautiously."

        return reply

    except Exception as e:
        # Fallback message if Ollama is not running or error occurs
        return f"Local model error: {e}. Please move carefully."
