# tts.py

import pyttsx3
import multiprocessing

def _tts_process(text: str):
    """
    Runs in a separate process so that speech
    does not block the main FastAPI thread.
    """
    if not text:
        return

    engine = pyttsx3.init()
    engine.setProperty("rate", 170)    # speaking speed
    engine.setProperty("volume", 1.0)  # max volume

    engine.say(text)
    engine.runAndWait()
    engine.stop()


def speak(text: str):
    """
    Non-blocking TTS:
    - Starts a child process to speak the text.
    - Does NOT wait (no join), so API responses stay fast.
    """
    if not text:
        return

    p = multiprocessing.Process(target=_tts_process, args=(text,))
    p.daemon = True   # don't prevent app from exiting
    p.start()
    # ❗No p.join() here – this keeps FastAPI non-blocking
