"""Where each kind of work runs: the graphics card or the processor (Settings → Processing).

"auto" uses the graphics card when there is a usable one (the normal choice). "cpu" is for computers
whose graphics card is old, small or unsupported but whose processor is strong: it's slower for
pictures and much slower for video and music, but it works and leaves the graphics card alone.

  text     the language model (Ollama runs it with no layers on the graphics card)
  image    pictures, video and photo edits (the processor build of stable-diffusion.cpp, kept in its
           own folder so switching back and forth doesn't re-download anything)
  music    the song engine (PyTorch sees no graphics card)
  upscale  the upscaler (PyTorch on the processor)
"""
from __future__ import annotations

import json

from . import setup

TASKS = {"text": "Language model (chat, writing, research)", "image": "Pictures, video and photo edits",
         "music": "Music and songs", "upscale": "Upscaling"}
CHOICES = ("auto", "cpu")
CONTEXTS = (32768, 65536, 131072)  # the most the language model may be given at once (tokens)
DEFAULT_CONTEXT = 32768
NO_GPU_ENV = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "", "ORACLE_DEVICE": "cpu"}


def _path():
    return setup.data_dir() / "devices.json"


def load() -> dict:
    try:
        d = json.loads(_path().read_text())
    except Exception:
        d = {}
    return {k: d.get(k, "auto") if d.get(k) in CHOICES else "auto" for k in TASKS}


def set_choice(task: str, value: str) -> dict:
    if task not in TASKS or value not in CHOICES:
        raise ValueError("unknown setting")
    try:
        d = json.loads(_path().read_text())
    except Exception:
        d = {}
    d.update(load())
    d[task] = value
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d))
    return d


def context() -> int:
    try:
        v = int(json.loads(_path().read_text()).get("context", DEFAULT_CONTEXT))
    except Exception:
        v = DEFAULT_CONTEXT
    return v if v in CONTEXTS else DEFAULT_CONTEXT


def set_context(value: int) -> int:
    value = int(value)
    if value not in CONTEXTS:
        raise ValueError("unknown size")
    try:
        d = json.loads(_path().read_text())
    except Exception:
        d = {}
    d["context"] = value
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d))
    return value


THINKING = ("prompt", "native")


def thinking() -> str:
    """How the language model thinks: 'prompt' (ORACLE's step-by-step instructions) or 'native' (its own)."""
    try:
        v = json.loads(_path().read_text()).get("thinking", "prompt")
    except Exception:
        v = "prompt"
    return v if v in THINKING else "prompt"


def set_thinking(value: str) -> str:
    if value not in THINKING:
        raise ValueError("unknown thinking mode")
    try:
        d = json.loads(_path().read_text())
    except Exception:
        d = {}
    d["thinking"] = value
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d))
    return value


def cpu(task: str) -> bool:
    return load().get(task) == "cpu"


def env(task: str) -> dict:
    """Environment for a worker process: hides the graphics card when the processor was chosen."""
    return dict(NO_GPU_ENV) if cpu(task) else {}


def info() -> dict:
    from . import imagegen
    import os
    g = imagegen.gpu()
    return {"choices": load(), "tasks": TASKS, "gpu": g, "cores": os.cpu_count() or 0, "context": context(),
            "contexts": list(CONTEXTS), "thinking": thinking(),
            "adult": __import__("oracle.adult", fromlist=["x"]).enabled(),
            "adult_model": {"url": __import__("oracle.adult", fromlist=["x"]).MODEL_URL,
                            "name": __import__("oracle.adult", fromlist=["x"]).MODEL_NAME},
            "adult_model_id": __import__("oracle.adult", fromlist=["x"]).model_id(),
            "adult_pinned": _adult_pinned(),
            "adult_choices": __import__("oracle.adult", fromlist=["x"]).choices()}


def _adult_pinned() -> str:
    try:
        return json.loads(_path().read_text()).get("adult_model") or ""
    except Exception:
        return ""
