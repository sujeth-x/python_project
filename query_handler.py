# query_handler.py

import speech_recognition as sr
import spacy

# Load English NLP model once (important for FastAPI speed)
nlp = spacy.load("en_core_web_sm")


# ==========================================================
# 1) SPEECH INPUT  -> Converts voice to text + NLP extraction
# ==========================================================
def listen_and_transcribe():
    """
    Uses microphone to capture speech and returns:
        raw_text (str)
        intent  (str: distance/path/risk/general)
        entities (dict: {objects:[], directions:[]})
    """
    recognizer = sr.Recognizer()
    mic = sr.Microphone()

    with mic as source:
        print("Listening...")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = recognizer.listen(source, timeout=10, phrase_time_limit=15)
        except sr.WaitTimeoutError:
            print("Timeout! No speech detected.")
            return None, None, {}

    try:
        raw_text = recognizer.recognize_google(audio)
        print(f"You said: {raw_text}")
        intent, entities = extract_intent_entities(raw_text)
        return raw_text, intent, entities

    except sr.UnknownValueError:
        print("Speech unclear.")
        return None, None, {}
    except sr.RequestError:
        print("Speech API unavailable.")
        return None, None, {}


# ==========================================================
# 2) NLP for TEXT INPUT (Used in API `/query`)
# ==========================================================
def extract_intent_entities(raw_text):
    """
    Extracts user intent + entities (objects, directions) from plain text.
    Works with both:
        - speech queries
        - mobile typed queries

    Returns:
        intent: 'path'/'distance'/'risk'/'general'
        entities: {objects:[], directions:[]}
    """
    if not raw_text:
        return "general", {}

    doc = nlp(raw_text.lower())
    tokens = [token.text for token in doc if not token.is_stop]

    # ------------- INTENT DETECTION -------------
    if any(w in tokens for w in ["distance", "far", "how", "meter", "metre"]):
        intent = "distance"
    elif any(w in tokens for w in ["path", "left", "right", "center", "middle", "way", "clear"]):
        intent = "path"
    elif any(w in tokens for w in ["risk", "danger", "warning", "safe", "alert", "threat"]):
        intent = "risk"
    else:
        intent = "general"

    # ------------- ENTITY EXTRACTION -------------
    entities = {"objects": [], "directions": []}
    directions = ["left", "center", "right", "middle"]

    for token in tokens:
        if token in directions:
            # convert "middle" to "center" for consistency
            if token == "middle":
                token = "center"
            entities["directions"].append(token)
        else:
            entities["objects"].append(token)

    return intent, entities
