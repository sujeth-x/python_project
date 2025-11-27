import speech_recognition as sr
import spacy

# Load English NLP model
nlp = spacy.load("en_core_web_sm")

def listen_and_transcribe():
    """
    Captures speech, converts to text, and extracts structured info using NLP.
    Returns:
        - raw_text (str): original recognized text
        - intent (str): detected intent (optional: 'path', 'distance', 'risk')
        - entities (dict): objects, directions, or other key info
    """
    recognizer = sr.Recognizer()
    mic = sr.Microphone()

    with mic as source:
        print("Listening...")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = recognizer.listen(source, timeout=10, phrase_time_limit=15)
        except sr.WaitTimeoutError:
            print("No speech detected.")
            return None, None, {}

    try:
        raw_text = recognizer.recognize_google(audio)
        print(f"You said: {raw_text}")

        # --- NLP Processing ---
        doc = nlp(raw_text.lower())
        tokens = [token.text for token in doc if not token.is_stop]

        # Detect basic intent (can be extended)
        if any(word in tokens for word in ["distance", "far", "meters", "metres"]):
            intent = "distance"
        elif any(word in tokens for word in ["path", "left", "right", "center", "clear"]):
            intent = "path"
        elif any(word in tokens for word in ["risk", "danger", "alert"]):
            intent = "risk"
        else:
            intent = "general"

        # Extract objects and directions
        entities = {"objects": [], "directions": []}
        directions = ["left", "center", "right"]
        for token in tokens:
            if token in directions:
                entities["directions"].append(token)
            elif token not in directions:
                entities["objects"].append(token)

        return raw_text, intent, entities

    except sr.UnknownValueError:
        print("Could not understand the speech.")
        return None, None, {}
    except sr.RequestError:
        print("Speech recognition service is unavailable.")
        return None, None, {}
