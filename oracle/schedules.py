"""Scheduled tasks: questions ORACLE asks itself on a timetable, and pages it watches for changes.

Made from chat with /schedule or /watch, for example
    /schedule every morning at 8 summarise the tech news
    /schedule every monday at 9am what's on in Seattle this week
    /schedule every 3 hours check the price of a PS5 at Best Buy
    /watch https://example.com/jobs tell me about new jobs
and listed in Settings → Scheduled tasks (pause, run now, delete).

Each task's answers go into one conversation of its own ("⏰ <name>"), so they show in the sidebar on every
device and you can follow up on them. Runs wait their turn behind other work (the shared job lock) and run
only while ORACLE is open; one that was missed while it was closed runs once soon after it opens.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from . import setup

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MAX_TASKS = 40
_mu = threading.Lock()
_thread = None


def _path() -> Path:
    return setup.data_dir() / "schedules.json"


def load() -> list:
    try:
        return json.loads(_path().read_text())
    except Exception:
        return []


def _store(tasks: list):
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(tasks, indent=1))
    tmp.replace(p)


# ---------------------------------------------------------------- reading "every …"

def _clock(s: str):
    """'8', '8am', '8:30 pm', '20:15', 'noon' -> (hour, minute) or None."""
    s = s.strip().lower()
    if s in ("noon", "midday"):
        return 12, 0
    if s == "midnight":
        return 0, 0
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?", s)
    if not m:
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").replace(".", "")
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    return (h, mi) if h < 24 and mi < 60 else None


_PARTS = {"morning": (8, 0), "afternoon": (14, 0), "evening": (18, 0), "night": (21, 0)}
_TIME = r"(?:at\s+)?(\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)?|noon|midday|midnight)"


def parse(text: str):
    """'every morning at 8 summarise the news' -> (when, what) or (None, text).
    when: {"kind": "daily", "time": "08:00", "days": [0..6]} or {"kind": "every", "minutes": N}."""
    t = text.strip()
    low = t.lower()
    m = re.match(r"(?:every|each)\s+(\d+)?\s*(minute|min|hour|hr|day)s?\b[,:]?\s*", low)
    if m:
        n = int(m.group(1) or 1)
        unit = {"minute": 1, "min": 1, "hour": 60, "hr": 60, "day": 1440}[m.group(2)]
        rest = t[m.end():]
        if unit == 1440 and n == 1:  # "every day at 9 …" is a daily time
            tm = re.match(_TIME + r"\b[,:]?\s*", rest.lower())
            hm = _clock(tm.group(1)) if tm else None
            if hm:
                return {"kind": "daily", "time": "%02d:%02d" % hm, "days": list(range(7))}, rest[tm.end():].strip()
        return {"kind": "every", "minutes": max(15, n * unit)}, rest.strip()
    m = re.match(r"(?:every|each)\s+(morning|afternoon|evening|night|weekday|weekend|"
                 r"(?:mon|tues|wednes|thurs|fri|satur|sun)day)s?\b[,:]?\s*", low)
    if not m:
        m2 = re.match(r"(?:daily|every\s+day)\b[,:]?\s*", low)
        if not m2:
            return None, t
        word, end = "day", m2.end()
    else:
        word, end = m.group(1), m.end()
    days = {"weekday": list(range(5)), "weekend": [5, 6]}.get(word)
    if days is None:
        days = [DAYS.index(word)] if word in DAYS else list(range(7))
    hm = _PARTS.get(word, (8, 0))
    rest = t[end:]
    tm = re.match(_TIME + r"\b[,:]?\s*", rest.lower())
    if tm and _clock(tm.group(1)):
        hm = _clock(tm.group(1))
        if word in ("evening", "night", "afternoon") and hm[0] < 12:  # "every evening at 6"
            hm = (hm[0] + 12, hm[1])
        rest = rest[tm.end():]
    return {"kind": "daily", "time": "%02d:%02d" % hm, "days": sorted(days)}, rest.strip()


def describe(when: dict) -> str:
    if when.get("kind") == "every":
        m = int(when.get("minutes") or 60)
        if m % 1440 == 0:
            return "every day" if m == 1440 else f"every {m // 1440} days"
        if m % 60 == 0:
            return "every hour" if m == 60 else f"every {m // 60} hours"
        return f"every {m} minutes"
    days = when.get("days") or list(range(7))
    h, mi = map(int, when.get("time", "08:00").split(":"))
    clock = datetime(2000, 1, 1, h, mi).strftime("%I:%M %p").lstrip("0").replace(":00 ", " ").lower()
    if len(days) == 7:
        d = "every day"
    elif days == list(range(5)):
        d = "weekdays"
    elif days == [5, 6]:
        d = "weekends"
    else:
        d = ", ".join(DAYS[i].title() + "s" for i in days)
    return f"{d} at {clock}"


def next_run(when: dict, after: float) -> float:
    """The first time strictly after `after` (local time) that the task is due."""
    if when.get("kind") == "every":
        return after + 60 * max(15, int(when.get("minutes") or 60))
    h, mi = map(int, when.get("time", "08:00").split(":"))
    days = when.get("days") or list(range(7))
    base = datetime.fromtimestamp(after)
    for k in range(8):
        d = (base + timedelta(days=k)).replace(hour=h, minute=mi, second=0, microsecond=0)
        if d.weekday() in days and d.timestamp() > after:
            return d.timestamp()
    return after + 86400


# ---------------------------------------------------------------- tasks

def _name(what: str, url: str = "") -> str:
    if url:
        return "Watch " + re.sub(r"^https?://(www\.)?", "", url).split("/")[0]
    w = re.sub(r"\s+", " ", what).strip().rstrip(".?!")
    return (w[:1].upper() + w[1:])[:48] or "Scheduled task"


def add(what: str, when: dict, url: str = "", now: float | None = None) -> dict:
    now = time.time() if now is None else now
    with _mu:
        tasks = load()
        if len(tasks) >= MAX_TASKS:
            raise ValueError(f"You already have {MAX_TASKS} scheduled tasks; delete one first")
        t = {"id": uuid.uuid4().hex[:10], "name": _name(what, url), "prompt": what.strip(), "when": when,
             "url": url, "enabled": True, "created": now, "last_run": None, "last_note": "",
             "next": next_run(when, now) if not url else now + 5, "hash": None, "snapshot": "", "runs": 0}
        tasks.append(t)
        _store(tasks)
    wake()
    return t


def from_text(cmd: str, text: str, now: float | None = None) -> tuple:
    """/schedule or /watch text -> (task, None) or (None, a hint for the user)."""
    if cmd == "watch":
        m = re.search(r"https?://\S+", text)
        if not m:
            return None, "Give me the page to watch, e.g. /watch https://example.com/jobs tell me about new jobs"
        url = m.group(0).rstrip(").,")
        rest = (text[:m.start()] + text[m.end():]).strip()
        when, rest2 = parse(rest)
        if when is None:
            when, rest2 = {"kind": "every", "minutes": 60}, rest
        what = rest2 or "Tell me in plain words what changed."
        return add(what, when, url=url, now=now), None
    when, what = parse(text)
    if when is None:
        return None, ("Start with when it should run, e.g. /schedule every morning at 8 summarise the tech news, "
                      "/schedule every friday at 5pm …, or /schedule every 3 hours …")
    if not what:
        return None, "Tell me what to do each time, after when, e.g. /schedule every morning at 8 summarise the news"
    return add(what, when, now=now), None


def update(tid: str, **changes) -> dict | None:
    with _mu:
        tasks = load()
        for t in tasks:
            if t["id"] == tid:
                for k in ("enabled", "name", "prompt"):
                    if k in changes:
                        t[k] = changes[k]
                if changes.get("enabled") and not t.get("url"):
                    t["next"] = next_run(t["when"], time.time())
                if changes.get("run_now"):
                    t["next"] = time.time()
                    t["enabled"] = True
                _store(tasks)
                break
        else:
            return None
    wake()
    return t


def delete(tid: str) -> bool:
    with _mu:
        tasks = load()
        keep = [t for t in tasks if t["id"] != tid]
        _store(keep)
    return len(keep) != len(tasks)


def listing() -> list:
    out = []
    for t in load():
        out.append({k: t.get(k) for k in ("id", "name", "prompt", "url", "enabled", "last_run", "last_note", "next",
                                           "runs")} | {"when": describe(t["when"]), "conv": conv_id(t)})
    return out


def conv_id(t: dict) -> str:
    return "sched-" + t["id"]


# ---------------------------------------------------------------- running

def _page_text(url: str) -> str:
    from . import browse
    page = browse.read_page(url, render=False)
    text = page.get("text") or ""
    if len(text.strip()) < 200:  # a script-built page: read it in a browser
        try:
            text = browse.read_page(url).get("text") or text
        except Exception:
            pass
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)[:60000]


def _question(t: dict) -> tuple:
    """(question to ask, note) or (None, note) when a watched page hasn't changed."""
    if not t.get("url"):
        return f"{t['prompt']}\n\n(Today is {datetime.now():%A %d %B %Y, %H:%M}.)", ""
    text = _page_text(t["url"])
    h = hashlib.sha256(text.encode()).hexdigest()
    if t.get("hash") is None:
        t.update(hash=h, snapshot=text)
        return None, "Started watching; I'll tell you when it changes"
    if h == t["hash"]:
        return None, "No change"
    diff = [ln for ln in difflib.unified_diff(t.get("snapshot", "").splitlines(), text.splitlines(), lineterm="", n=0)
            if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    t.update(hash=h, snapshot=text)
    if not diff:
        return None, "No change worth mentioning"
    return (f"The web page {t['url']} changed since I last looked. Lines removed start with -, lines added with +:\n\n"
            + "\n".join(diff)[:12000] + f"\n\n{t['prompt']}"), ""


def _record(t: dict, q: str, res: dict):
    from . import library
    cid = conv_id(t)
    old = library.get_conversation(cid) or {}
    turns = (old.get("turns") or [])[-49:]
    turns.append(res | {"question": t["prompt"] if not t.get("url") else f"What changed on {t['url']}?",
                        "scheduled": True})
    library.save_conversation(cid, "⏰ " + t["name"], turns, updated=time.time() * 1000)


def run_task(t: dict, oracle, lock, result=None) -> str:
    """Runs one task now (waits for the job lock). Returns a short note."""
    from . import activity
    from .server import result as _result
    result = result or _result
    try:
        q, note = _question(t)
        if q is None:
            return note
        activity.set_task("Scheduled: " + t["name"][:80], "schedule")
        with lock:
            a = oracle.ask(q, web=True)
        _record(t, q, result(t["prompt"], a))
        return "Done: " + re.sub(r"\s+", " ", str(a.answer))[:120]
    except Exception as e:
        return f"Didn't work: {e}"[:200]


def _tick(oracle, lock, now=None) -> int:
    now = time.time() if now is None else now
    with _mu:
        due = [t for t in load() if t.get("enabled") and (t.get("next") or 0) <= now]
    for t in due:
        note = run_task(t, oracle, lock)
        with _mu:
            tasks = load()
            for x in tasks:
                if x["id"] == t["id"]:
                    x.update(last_run=time.time(), last_note=note, runs=(x.get("runs") or 0) + 1,
                             hash=t.get("hash"), snapshot=t.get("snapshot", ""),
                             next=next_run(x["when"], max(time.time(), now)))
            _store(tasks)
    return len(due)


_wake = threading.Event()


def wake():
    _wake.set()


def start(oracle, lock):
    """The background runner: checks every half minute (and as soon as a task is added)."""
    global _thread
    if _thread is not None:
        return

    def loop():
        time.sleep(20)  # let start-up finish first
        while True:
            try:
                _tick(oracle, lock)
            except Exception:
                pass
            _wake.wait(30)
            _wake.clear()

    _thread = threading.Thread(target=loop, daemon=True, name="schedules")
    _thread.start()
