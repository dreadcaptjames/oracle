"""Voice chat: speak a question instead of typing it.

The window records from the microphone and sends the clip here; Whisper (the same local engine that
transcribes videos, oracle.transcribe) turns it into text, on this computer. A worker stays loaded between
clips so each one takes about a second, and quits after a few idle minutes to give the memory back.

Answers are read aloud by the window itself with the computer's own voices (the browser's speech
synthesis: built into Windows, macOS and phones, nothing to download, nothing leaves the computer).
"""
from __future__ import annotations

import base64
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import setup, transcribe

IDLE_QUIT = 300  # seconds
MAX_BYTES = 25_000_000

WORKER = r'''
import json, sys, time, wave
import numpy as np
from faster_whisper import WhisperModel
cfg = json.loads(sys.argv[1])
model = None
if cfg["cuda"]:
    try:
        model = WhisperModel(cfg["gpu_model"], device="cuda", compute_type="float16", download_root=cfg["models"])
    except Exception:
        model = None
if model is None:
    model = WhisperModel(cfg["cpu_model"], device="cpu", compute_type="int8", download_root=cfg["models"])
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    try:
        job = json.loads(line)
        with wave.open(job["audio"], "rb") as w:
            audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        segs, info = model.transcribe(audio, language=job.get("language") or None, vad_filter=True, beam_size=5,
                                      condition_on_previous_text=False)
        text = " ".join(s.text.strip() for s in segs).strip()
        print(json.dumps({"text": text, "language": info.language}), flush=True)
    except Exception as e:
        print(json.dumps({"error": str(e)[:300]}), flush=True)
'''

_mu = threading.Lock()
_proc = None
_last = 0.0
_reaper = None


class VoiceError(RuntimeError):
    pass


def _start(progress=None):
    global _proc
    py = transcribe.ensure(progress)  # installs the engine the first time (about 200 MB)
    d = setup.data_dir() / "voice"
    d.mkdir(parents=True, exist_ok=True)
    (d / "worker.py").write_text(WORKER, encoding="utf-8")
    cfg = {"cuda": transcribe._nvidia(), "gpu_model": "large-v3-turbo", "cpu_model": "small",
           "models": str(transcribe.home() / "models")}
    if progress:
        progress("loading the speech model (downloaded the first time)")
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    _proc = subprocess.Popen([str(py), str(d / "worker.py"), json.dumps(cfg)], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1, **kw)
    first = _proc.stdout.readline()
    if '"ready"' not in first:
        _proc.kill()
        _proc = None
        raise VoiceError("the speech engine didn't start")
    _watch_idle()


def _watch_idle():
    global _reaper
    if _reaper is not None:
        return

    def loop():
        global _proc, _reaper
        while True:
            time.sleep(30)
            with _mu:
                if _proc is None:
                    _reaper = None
                    return
                if time.time() - _last > IDLE_QUIT:
                    stop()
                    _reaper = None
                    return

    _reaper = threading.Thread(target=loop, daemon=True, name="voice-idle")
    _reaper.start()


def stop():
    global _proc
    p, _proc = _proc, None
    if p is not None:
        try:
            p.stdin.close()
            p.wait(timeout=3)
        except Exception:
            p.kill()


def listen(data: bytes, suffix: str = ".webm", language: str | None = None, progress=None) -> dict:
    """A recorded clip -> {"text", "language"}."""
    global _last
    if not data:
        raise VoiceError("nothing was recorded")
    if len(data) > MAX_BYTES:
        raise VoiceError("that recording is too long; keep voice messages under a few minutes")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / ("clip" + (suffix if suffix.startswith(".") and len(suffix) < 8 else ".webm"))
        src.write_bytes(data)
        wav = transcribe.extract_audio(src, Path(tmp) / "clip.wav")
        with _mu:
            _last = time.time()
            for attempt in range(2):
                if _proc is None or _proc.poll() is not None:
                    _start(progress)
                try:
                    _proc.stdin.write(json.dumps({"audio": str(wav), "language": language}) + "\n")
                    _proc.stdin.flush()
                    out = json.loads(_proc.stdout.readline() or "{}")
                    break
                except Exception:
                    stop()
                    if attempt:
                        raise VoiceError("the speech engine stopped")
            _last = time.time()
    if out.get("error"):
        raise VoiceError(out["error"])
    return {"text": out.get("text", ""), "language": out.get("language")}


def listen_b64(body: dict, progress=None) -> dict:
    mime = str(body.get("type") or "audio/webm").lower()
    suffix = ".ogg" if "ogg" in mime else ".mp4" if ("mp4" in mime or "m4a" in mime or "aac" in mime) else \
        ".wav" if "wav" in mime else ".webm"
    try:
        data = base64.b64decode(str(body.get("audio") or ""), validate=False)
    except Exception:
        raise VoiceError("the recording didn't arrive in one piece")
    lang = str(body.get("language") or "")[:8] or None
    return listen(data, suffix, lang, progress)
