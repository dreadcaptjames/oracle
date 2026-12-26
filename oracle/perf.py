"""Where the time goes: each answer keeps a record of its slow steps (language model calls, painting, video,
songs, web searches) so the window can show what took the time, and Settings can show recent answers."""
import contextlib
import contextvars
import json
import threading
import time

_current = contextvars.ContextVar("oracle_perf", default=None)
_lock = threading.Lock()
_recent: list = []
KEEP = 100

ORDER = ("language model", "helper model", "web search", "painting", "video", "song", "other")


class Record:
    def __init__(self, label: str = ""):
        self.label = label[:120]
        self.t0 = time.time()
        self.steps: list = []

    def add(self, kind: str, seconds: float, **detail):
        with _lock:
            self.steps.append(dict(detail, kind=kind, seconds=max(0.0, float(seconds))))


def start(label: str = "") -> Record:
    rec = Record(label)
    _current.set(rec)
    return rec


def current() -> Record | None:
    return _current.get()


def adopt(rec: Record | None):
    """Use another thread's record in this one (worker threads don't inherit it on their own)."""
    _current.set(rec)


def add(kind: str, seconds: float, **detail):
    rec = _current.get()
    if rec is not None:
        rec.add(kind, seconds, **detail)


@contextlib.contextmanager
def step(kind: str, **detail):
    t = time.time()
    try:
        yield
    finally:
        add(kind, time.time() - t, **detail)


def timed(kind: str):
    """Decorator: record each call of the function as one step of this kind."""
    import functools

    def wrap(fn):
        @functools.wraps(fn)
        def inner(*a, **kw):
            with step(kind):
                return fn(*a, **kw)
        return inner
    return wrap


def from_ollama(reply: dict, model: str = "", kind: str = "language model", wall: float | None = None):
    """Record one Ollama call from the timings it returns (nanoseconds) and the wall-clock time."""
    ns = lambda k: (reply.get(k) or 0) / 1e9
    ev, evn = ns("eval_duration"), int(reply.get("eval_count") or 0)
    add(kind, wall if wall is not None else ns("total_duration"), model=model, load=round(ns("load_duration"), 2),
        prompt_tokens=int(reply.get("prompt_eval_count") or 0), prompt_seconds=round(ns("prompt_eval_duration"), 2),
        tokens=evn, tps=round(evn / ev, 1) if ev > 0 else None)


def _fmt(s: float) -> str:
    return f"{s:.1f}s" if s < 10 else f"{s:.0f}s" if s < 120 else f"{int(s // 60)}m {int(s % 60):02d}s"


def summary(rec: Record | None) -> dict | None:
    if rec is None:
        return None
    total = time.time() - rec.t0
    groups: dict = {}
    for s in list(rec.steps):
        g = groups.setdefault(s["kind"], {"kind": s["kind"], "calls": 0, "seconds": 0.0, "load": 0.0,
                                          "tokens": 0, "gen_seconds": 0.0})
        g["calls"] += 1
        g["seconds"] += s["seconds"]
        g["load"] += s.get("load") or 0
        if s.get("tps"):
            g["tokens"] += s.get("tokens") or 0
            g["gen_seconds"] += (s.get("tokens") or 0) / s["tps"]
    parts = sorted(groups.values(), key=lambda g: ORDER.index(g["kind"]) if g["kind"] in ORDER else len(ORDER))
    bits = []
    for g in parts:
        b = f"{g['kind']} " + (f"{g['calls']} calls " if g["calls"] > 1 else "") + _fmt(g["seconds"])
        extra = []
        if g["load"] >= 0.5:
            extra.append(f"loading {_fmt(g['load'])}")
        if g["gen_seconds"] > 0:
            extra.append(f"{g['tokens'] / g['gen_seconds']:.0f} tokens/s")
        bits.append(b + (f" ({', '.join(extra)})" if extra else ""))
        g["seconds"] = round(g["seconds"], 2)
        g["load"] = round(g["load"], 2)
        g["gen_seconds"] = round(g["gen_seconds"], 2)
    accounted = sum(g["seconds"] for g in parts)
    if parts and total - accounted >= 1.5:
        bits.append(f"everything else {_fmt(total - accounted)}")
    return {"total": round(total, 2), "parts": parts, "line": " · ".join([f"⏱ {_fmt(total)}"] + bits)}


def finish(rec: Record | None) -> dict | None:
    s = summary(rec)
    if s is None:
        return None
    if _current.get() is rec:
        _current.set(None)
    with _lock:
        _recent.append(dict(s, label=rec.label, at=time.strftime("%Y-%m-%d %H:%M:%S")))
        del _recent[:-KEEP]
    _save()
    return s


def _path():
    from .setup import data_dir
    return data_dir() / "timings.json"


def _save():
    try:
        with _lock:
            data = list(_recent)
        _path().write_text(json.dumps(data))
    except Exception:
        pass


def recent() -> list:
    if not _recent:
        try:
            with _lock:
                _recent[:] = json.loads(_path().read_text())[-KEEP:]
        except Exception:
            pass
    with _lock:
        return list(reversed(_recent))
