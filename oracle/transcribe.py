"""Speech to text for videos and audio, on this computer (faster-whisper: OpenAI's Whisper models, run locally).

The engine lives in its own environment beside ORACLE's private Python (installed the first time it's needed,
about 200 MB, plus the model: ~500 MB for "small" on a processor, ~1.6 GB for "large-v3-turbo" on an NVIDIA card).
Audio is pulled out of the file with ffmpeg, then transcribed in a separate process so a crash can't take
ORACLE down. Results are cached next to the upload, so asking twice about the same video is instant.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

from . import setup

PACKAGES = ["faster-whisper>=1.1"]
CUDA_PACKAGES = ["nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*"]

_WANTS = re.compile(r"\b(transcri(be|bed|bing|pt|ption)s?|subtitles?|captions?|closed captions|\.srt|srt file|"
                    r"word for word|what (do|does|did) (they|he|she|it|the \w+) say|what is (being )?said|"
                    r"write (out|down) what|speech to text|dictat)", re.I)


class TranscribeError(Exception):
    pass


def wants_transcript(question: str) -> bool:
    return bool(_WANTS.search(question or ""))


def home() -> Path:
    from . import songgen
    d = songgen.env_dir() / "whisper"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _venv_python() -> Path | None:
    for c in (home() / "venv" / "bin" / "python3", home() / "venv" / "Scripts" / "python.exe"):
        if c.is_file():
            return c
    return None


def _nvidia() -> bool:
    if sys.platform == "darwin":
        return False
    try:
        from .imagegen import gpu
        return gpu().get("vendor") == "nvidia"
    except Exception:
        return False


def ensure(progress=None) -> Path:
    """The engine's Python, installing faster-whisper the first time."""
    from . import songgen
    stamp = home() / "installed.json"
    py = _venv_python()
    if py and stamp.exists():
        return py
    base = songgen.ensure_python(progress)
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    if not py:
        setup._say(progress, "transcription: creating its environment")
        subprocess.run([str(base), "-m", "venv", str(home() / "venv")], check=True, capture_output=True,
                       timeout=300, **kw)
        py = _venv_python()
    if not py:
        raise TranscribeError("couldn't create the transcription engine's environment")
    songgen._pip(py, PACKAGES + (CUDA_PACKAGES if _nvidia() else []), progress,
                 "installing the transcription engine (one time)")
    stamp.write_text(json.dumps({"when": time.time(), "cuda": _nvidia()}))
    return py


def installed() -> bool:
    return _venv_python() is not None and (home() / "installed.json").exists()


def extract_audio(src: Path, dest: Path) -> Path:
    """16 kHz mono WAV of the file's sound (what Whisper listens to)."""
    from .videogen import ffmpeg
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(dest)], capture_output=True, text=True, **kw)
    if r.returncode != 0 or not dest.exists() or dest.stat().st_size < 2000:
        err = (r.stderr or "").strip()
        if "does not contain any stream" in err or "matches no streams" in err or not err:
            raise TranscribeError("this file has no sound to transcribe")
        raise TranscribeError("couldn't read the sound: " + err[-300:])
    return dest


WORKER = r'''
import json, sys, time
job = json.load(open(sys.argv[1], encoding="utf-8"))
from faster_whisper import WhisperModel

def load(device, ctype, name):
    return WhisperModel(name, device=device, compute_type=ctype, download_root=job["models"])

print("ORACLE SAY loading the speech model (downloaded the first time)", flush=True)
model = None
if job["cuda"]:
    try:
        model = load("cuda", "float16", job["gpu_model"]); name = job["gpu_model"]
    except Exception as ex:
        print("ORACLE SAY graphics card not usable for speech, using the processor", flush=True)
if model is None:
    model = load("cpu", "int8", job["cpu_model"]); name = job["cpu_model"]
import wave, numpy as np  # read the 16 kHz WAV ourselves: faster-whisper's own decoder breaks with newer PyAV
with wave.open(job["audio"], "rb") as w:
    audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
segs, info = model.transcribe(audio, language=job.get("language") or None, vad_filter=True, beam_size=5)
out, total = [], max(1.0, float(info.duration or 1))
for s in segs:
    out.append([round(s.start, 2), round(s.end, 2), s.text.strip()])
    print(f"ORACLE PROG {min(99, int(100 * s.end / total))}", flush=True)
json.dump({"language": info.language, "duration": info.duration, "model": name, "segments": out},
          open(job["out"], "w", encoding="utf-8"))
print("ORACLE DONE", flush=True)
'''


def cache_dir(src: Path) -> Path:
    return Path(src).parent / "transcripts"


def cached(src: Path) -> dict | None:
    f = cache_dir(src) / "transcript.json"
    try:
        if f.stat().st_mtime >= Path(src).stat().st_mtime:
            return json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def transcribe(src: Path, progress=None, language: str | None = None) -> dict:
    """{language, duration, model, segments: [[start, end, text]]}; also writes .srt/.vtt/.txt beside the upload."""
    src = Path(src)
    hit = cached(src)
    if hit:
        return hit
    say = lambda m: setup._say(progress, m)  # noqa: E731
    py = ensure(progress)
    d = cache_dir(src)
    d.mkdir(parents=True, exist_ok=True)
    say("pulling the sound out of the file")
    wav = extract_audio(src, d / "audio.wav")
    out = d / "transcript.json"
    job = {"audio": str(wav), "out": str(out), "models": str(home() / "models"), "language": language,
           "cuda": _nvidia(), "gpu_model": "large-v3-turbo", "cpu_model": "small"}
    (d / "job.json").write_text(json.dumps(job), encoding="utf-8")
    (d / "worker.py").write_text(WORKER, encoding="utf-8")
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    from . import jobs
    p = jobs.track(subprocess.Popen([str(py), str(d / "worker.py"), str(d / "job.json")], stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1,
                                    start_new_session=sys.platform != "win32", **kw))
    tail = []
    for line in p.stdout:
        line = line.strip()
        if line.startswith("ORACLE SAY "):
            say(line[11:])
        elif line.startswith("ORACLE PROG "):
            say(f"transcribing: {line[12:]}%")
        elif line:
            tail = (tail + [line])[-6:]
    p.wait()
    wav.unlink(missing_ok=True)
    if p.returncode != 0 or not out.exists():
        raise TranscribeError("the transcription engine stopped: " + " | ".join(tail)[-400:])
    t = json.loads(out.read_text(encoding="utf-8"))
    (d / "transcript.srt").write_text(to_srt(t["segments"]), encoding="utf-8")
    (d / "transcript.vtt").write_text(to_vtt(t["segments"]), encoding="utf-8")
    (d / "transcript.txt").write_text(to_text(t["segments"]), encoding="utf-8")
    return t


def _stamp(sec: float, sep: str) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_srt(segs: list) -> str:
    return "\n".join(f"{i}\n{_stamp(a, ',')} --> {_stamp(b, ',')}\n{t}\n" for i, (a, b, t) in enumerate(segs, 1))


def to_vtt(segs: list) -> str:
    return "WEBVTT\n\n" + "\n".join(f"{_stamp(a, '.')} --> {_stamp(b, '.')}\n{t}\n" for a, b, t in segs)


def clock(sec: float) -> str:
    sec = int(sec)
    h, r = divmod(sec, 3600)
    return f"{h}:{r // 60:02d}:{r % 60:02d}" if h else f"{r // 60}:{r % 60:02d}"


def to_text(segs: list, every: float = 30) -> str:
    """Paragraphs, each opened with its [m:ss] time, a new one about every `every` seconds."""
    paras, cur, start = [], [], None
    for a, _b, t in segs:
        if start is None:
            start = a
        cur.append(t)
        if a - start >= every:
            paras.append(f"[{clock(start)}] " + " ".join(cur))
            cur, start = [], None
    if cur:
        paras.append(f"[{clock(start)}] " + " ".join(cur))
    return "\n\n".join(paras)
