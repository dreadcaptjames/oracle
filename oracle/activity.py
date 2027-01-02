"""What Oracle is busy with right now, for every device: shown as a status pill, so a phone can see that the PC
started something, what it is, how far it has got, and that new work will wait in line.

The shared job lock is a TrackedLock: holding it marks Oracle busy with the holder's task. Every status message
(the same ones the asking window shows) updates the step and, when it carries one, the progress."""
from __future__ import annotations

import re
import threading
import time

_state = {"busy": False, "task": "", "step": "", "percent": None, "since": 0.0, "device": ""}
_waiting = 0
_mu = threading.Lock()
_local = threading.local()

LABELS = {"ask": "Answering a question", "stream": "Answering a question", "image": "Painting a picture",
          "edit": "Editing a picture", "video": "Making a video", "audio": "Working on audio", "music": "Making music",
          "speak": "Speaking", "voice": "Working on a voice", "clone": "Cloning", "sketch": "Sketching",
          "studio": "Working in the studio", "upscale": "Upscaling a picture", "thumb": "Designing a thumbnail",
          "setup": "Setting up", "models": "Downloading a model", "transcribe": "Transcribing"}


def label_for_path(path: str) -> str:
    parts = [p for p in (path or "").split("?")[0].split("/") if p and p != "api"]
    for p in parts:
        for k, v in LABELS.items():
            if p.startswith(k):
                return v
    return ("Working on " + parts[0].replace("-", " ")) if parts else "Working"


def set_task(text: str, device: str = ""):
    """The task this thread is about to run (used when it takes the lock, or right away if it holds it)."""
    _local.task, _local.device = (text or "Working").strip()[:120], device
    with _mu:
        if _state["busy"] and getattr(_local, "holder", False):
            _state["task"], _state["device"] = _local.task, device


def _percent(msg: str):
    m = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%", msg)
    if m:
        return min(100.0, float(m.group(1)))
    m = re.search(r"\b(?:step\s*)?(\d+)\s*(?:/|of)\s*(\d+)\b", msg, re.I)
    if m and 0 < int(m.group(2)) <= 100000 and int(m.group(1)) <= int(m.group(2)):
        return round(100.0 * int(m.group(1)) / int(m.group(2)), 1)
    return None


def status(msg):
    """A status line from the running work."""
    if not isinstance(msg, str) or not msg.strip():
        return
    with _mu:
        if not _state["busy"]:
            return
        _state["step"] = msg.strip()[:200]
        p = _percent(msg)
        if p is not None:
            _state["percent"] = p


def snapshot() -> dict:
    with _mu:
        s = dict(_state)
        s["waiting"] = _waiting
    s["seconds"] = int(time.time() - s.pop("since")) if s["busy"] else 0
    return s


class TrackedLock:
    """threading.Lock that records what its holder is doing."""

    def __init__(self):
        self._l = threading.Lock()

    def acquire(self, blocking=True, timeout=-1):
        global _waiting
        with _mu:
            _waiting += 1
        try:
            ok = self._acquire(blocking, timeout)
        finally:
            with _mu:
                _waiting -= 1
        if ok:
            _local.holder = True
            with _mu:
                _state.update(busy=True, task=getattr(_local, "task", "") or "Working", step="", percent=None,
                              since=time.time(), device=getattr(_local, "device", ""))
        return ok

    def _acquire(self, blocking, timeout):
        """Wait in line, but leave the line as soon as Stop is pressed."""
        from . import jobs
        if not blocking or jobs.current() is None:
            return self._l.acquire(blocking, timeout)
        end = None if timeout is None or timeout < 0 else time.time() + timeout
        while True:
            jobs.check()
            wait = 0.25 if end is None else max(0.0, min(0.25, end - time.time()))
            if self._l.acquire(True, wait):
                if jobs.cancelled():
                    self._l.release()
                    jobs.check()
                return True
            if end is not None and time.time() >= end:
                return False

    def release(self):
        _local.holder = False
        with _mu:
            _state.update(busy=False, task="", step="", percent=None, device="")
        self._l.release()

    def locked(self):
        return self._l.locked()

    __enter__ = acquire

    def __exit__(self, *a):
        self.release()
