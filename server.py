"""The web page and its API, on http (8090) and https (8443: browsers require it for the microphone).

POST /v1/talk                  one turn of a conversation -> stream of events
POST /v1/audio/speech          text -> WAV
POST /v1/audio/transcriptions  audio or video file -> text          (same format as OpenAI's API)
POST /v1/chat/completions      questions, with or without audio     (same format as OpenAI's API)
"""
import base64
import json
import os
import pathlib
import subprocess
import tempfile
import threading
import uuid

import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import iterate_in_threadpool

import talk
from engine import GpuFull, Voxtral
from speech import speak

ROOT = pathlib.Path(__file__).resolve().parent
SMART = os.environ.get("VOXTRAL_SMART") == "1"
MODEL = "voxtral-mini-3b"
app = FastAPI(title="Voxtral at home")
app.mount("/vad", StaticFiles(directory=ROOT / "models/vad"))  # voice detection, runs in the page
voxtral: Voxtral


@app.exception_handler(GpuFull)
def gpu_full(request, error):
    return JSONResponse({"detail": str(error)}, 507)


def to_wav(data, folder, max_minutes):
    """Converts any audio or video to what Voxtral needs: 16 kHz, mono."""
    source = pathlib.Path(folder, uuid.uuid4().hex)
    source.write_bytes(data)
    wav = f"{source}.wav"
    done = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file", "-i", source,
                           "-vn", "-ac", "1", "-ar", "16000", wav])
    if done.returncode or not sf.info(wav).frames:
        raise HTTPException(400, "could not read this audio file")
    if sf.info(wav).duration > max_minutes * 60:
        raise HTTPException(413, f"this recording is too long: {max_minutes} minutes at most")
    return wav


@app.get("/")
def page():
    return FileResponse(ROOT / "ui.html")


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL, "smart": SMART}


@app.post("/v1/audio/transcriptions")
def transcriptions(file: UploadFile = File(...), language: str = Form("")):
    with tempfile.TemporaryDirectory() as folder:
        return {"text": voxtral.transcribe(to_wav(file.file.read(), folder, 180), language or None)}


class ChatRequest(BaseModel):
    messages: list[dict]
    max_tokens: int = 1024
    temperature: float = 0.2


@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    with tempfile.TemporaryDirectory() as folder:
        for message in req.messages:
            if isinstance(message["content"], list):
                message["content"] = [
                    {"type": "audio", "path": to_wav(base64.b64decode(p["input_audio"]["data"]), folder, 5)}
                    if p["type"] == "input_audio" else p for p in message["content"]]
        text = voxtral.chat(req.messages, req.max_tokens, req.temperature)
    return {"object": "chat.completion", "model": MODEL, "choices": [
        {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


class SpeechRequest(BaseModel):
    input: str
    language: str = "en"
    voice: str = "female"


@app.post("/v1/audio/speech")
def speech(req: SpeechRequest):
    check_language(req.language)
    return Response(speak(req.input, req.language, req.voice == "male"), media_type="audio/wav")


def check_language(language):
    if language not in talk.LANGUAGES:
        raise HTTPException(400, f"language must be one of: {', '.join(talk.LANGUAGES)}")


class Lookup(BaseModel):
    kind: str
    query: str
    text: str


class Exchange(BaseModel):
    user: str
    assistant: str
    lookups: list[Lookup] = []


class TalkRequest(BaseModel):
    audio: list[str]  # base64 recordings of what was just said
    history: list[Exchange] = []  # the server remembers nothing: the page sends the conversation each time
    language: str = "en"
    web: bool = True
    smart: bool = False
    city: str = ""


@app.post("/v1/talk")
def talk_turn(req: TalkRequest):
    check_language(req.language)
    folder = tempfile.TemporaryDirectory()
    wavs = [to_wav(base64.b64decode(a), folder.name, 5) for a in req.audio]
    stop = threading.Event()

    def events():
        with folder:
            try:
                for event in talk.turn(voxtral, wavs, [h.model_dump() for h in req.history], req.language,
                                       req.web, req.city.strip(), req.smart and SMART, stop):
                    yield f"data: {json.dumps(event)}\n\n"
            except Exception as e:
                print(f"turn failed: {type(e).__name__}: {e}", flush=True)
                yield f"data: {json.dumps({'error': str(e)})}\n\n"

    async def until_disconnected():
        try:
            async for event in iterate_in_threadpool(events()):
                yield event
        finally:
            stop.set()  # the user interrupted: free the GPU

    return StreamingResponse(until_disconnected(), media_type="text/event-stream")


if __name__ == "__main__":
    voxtral = Voxtral(ROOT / "models/voxtral-mini-3b")
    host = os.environ.get("VOXTRAL_HOST") or "127.0.0.1"
    https = uvicorn.Server(uvicorn.Config(app, host=host, port=8443, ssl_certfile=ROOT / "run/cert.pem",
                                          ssl_keyfile=ROOT / "run/key.pem"))
    threading.Thread(target=https.run, daemon=True).start()
    uvicorn.run(app, host=host, port=8090)
