"""Voxtral TTS reads text aloud. It runs in its own program (CrispASR), started by voxtral.sh."""
import time

import requests

URL = "http://127.0.0.1:8091/v1/audio/speech"
SPEAKER = {"fr": "fr", "en": "casual"}  # + _female or _male
KMH = {"fr": "kilomètres heure", "en": "kilometers per hour"}  # "km/h" is misread


def speak(text, language, male=False):
    """Returns a WAV file."""
    voice = f"{SPEAKER[language]}_{'male' if male else 'female'}"
    text = text.replace("km/h", KMH[language])
    for attempt in range(20):
        try:
            # Rarely the model says nothing at all: dots at the end get it going.
            r = requests.post(URL, timeout=30, json={"input": text + " ..." * (attempt % 2), "voice": voice,
                                                     "seed": 1, "response_format": "wav"})
            if r.ok:
                return r.content
        except requests.ConnectionError:
            pass  # it crashes when the GPU is full, and voxtral.sh restarts it
        time.sleep(0.5 if attempt else 0)
    raise RuntimeError("the voice is not answering, see run/voice.log")
