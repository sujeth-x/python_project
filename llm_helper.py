# llm_helper.py

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load GEMINI API KEY from .env
load_dotenv()

# Initialize Gemini model (fast & cheap inference)
model = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash-exp",
    temperature=0.3
)

# ==========================================================
# Prepare structured environment data for the LLM
# ==========================================================
def prepare_llm_data(raw_text, intent, entities, path_data, last_distances, risk_priority, detections):
    """
    Cleans and organizes relevant contextual info for the LLM.
    Filters objects and directions based on intent.
    Creates short strings for prompting.
    """

    relevant_path = []
    requested_directions = entities.get("directions", []) if entities else []

    for item in path_data:
        if isinstance(item, tuple) and len(item) == 2:
            obj, direction = item
        else:
            obj, direction = str(item), "unknown"

        # Filter objects depending on intent
        if intent == "path":
            if requested_directions:
                if direction in requested_directions:
                    relevant_path.append((obj, direction))
            else:
                relevant_path.append((obj, direction))
        elif intent == "distance":
            relevant_path.append((obj, direction))
        else:
            relevant_path.append((obj, direction))

    # Filter distances for the relevant objects
    relevant_distances = {obj: last_distances.get(obj, None) for obj, _ in relevant_path}

    # Create concise text strings for LLM
    path_str = ", ".join([f"{obj} ({direction})" for obj, direction in relevant_path]) if relevant_path else "no objects"
    distance_str = ", ".join([f"{obj}: {dist:.2f} m" for obj, dist in relevant_distances.items() if dist is not None]) or "no distances"
    detected_str = ", ".join(detections) if detections else "nothing detected"
    risk_str = risk_priority or "No risks detected"

    return {
        "path": path_str,
        "distances": distance_str,
        "detected": detected_str,
        "risk": risk_str
    }


# ==========================================================
# Construct the Gemini prompt
# ==========================================================
def generate_prompt(user_input, intent, entities, llm_data):
    """
    Builds a structured, SAFETY-FOCUSED prompt.
    """

    directions = ", ".join(entities.get("directions", [])) if entities else "not specified"

    prompt = (
        f"User asked: {user_input}\n"
        f"Intent: {intent}, Directions: {directions}\n"
        f"Objects in relevant path: {llm_data['path']}.\n"
        f"Distances: {llm_data['distances']}.\n"
        f"Currently detected objects: {llm_data['detected']}.\n"
        f"Risk status: {llm_data['risk']}.\n\n"
        "Safety rules:\n"
        "- If any object is in the center path within 0.1 meters, reply clearly that it is NOT safe to move.\n"
        "- If path is clear, reply that it IS safe.\n"
        "- Always prioritize safety over convenience.\n"
        "- Respond clearly, naturally, and concisely (max 10 words).\n"
        "- Do NOT ignore detected obstacles.\n"
    )
    return prompt


# ==========================================================
# Main function to query Gemini with scene context
# ==========================================================
def query_llm(raw_text, intent, entities, path_data, last_distances=None, risk_priority=None, detections=None):
    """
    Returns a short, natural response from Gemini considering:
        - vision data (YOLO)
        - distance safety
        - path clearance
        - risk assessment
        - NLP intent
    """

    last_distances = last_distances or {}
    path_data = path_data or []
    detections = detections or []

    llm_data = prepare_llm_data(raw_text, intent, entities, path_data, last_distances, risk_priority, detections)
    prompt = generate_prompt(raw_text, intent, entities, llm_data)
    response = model.invoke(prompt)

    if hasattr(response, "content"):
        return str(response.content).strip()
    return str(response).strip()
