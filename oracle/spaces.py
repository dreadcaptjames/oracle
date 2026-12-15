"""Projects (stored as "spaces", since projects.py is the web-app builder): a named group of conversations with
standing instructions. ORACLE follows a project's instructions in every conversation inside it, and memory keeps
projects apart: a conversation in a project recalls only that project's conversations, and one outside any project
never recalls a project's.

Stored in data folder/spaces.json as {"spaces": [{id, name, instructions, created, updated}]}."""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path

MAX_INSTRUCTIONS = 12000
_lock = threading.Lock()


def _path() -> Path:
    from .setup import data_dir
    return data_dir() / "spaces.json"


def safe_id(sid) -> str:
    return re.sub(r"[^\w-]", "", str(sid or ""))[:40]


def _load() -> list:
    try:
        out = json.loads(_path().read_text(encoding="utf-8")).get("spaces") or []
        return [s for s in out if isinstance(s, dict) and s.get("id")]
    except Exception:
        return []


def _store(items: list):
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"spaces": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def listing() -> list:
    return sorted(_load(), key=lambda s: str(s.get("name", "")).lower())


def get(sid) -> dict | None:
    sid = safe_id(sid)
    return next((s for s in _load() if s["id"] == sid), None) if sid else None


def instructions(sid) -> str:
    s = get(sid)
    return str(s.get("instructions") or "").strip() if s else ""


def save(sid, name, instructions_text) -> dict:
    name = " ".join(str(name or "").split())[:120]
    if not name:
        raise ValueError("A project needs a name")
    text = str(instructions_text or "").strip()[:MAX_INSTRUCTIONS]
    with _lock:
        items = _load()
        sid = safe_id(sid)
        s = next((x for x in items if x["id"] == sid), None) if sid else None
        now = time.time()
        if s is None:
            s = {"id": "p" + uuid.uuid4().hex[:12], "created": now}
            items.append(s)
        s.update(name=name, instructions=text, updated=now)
        _store(items)
    return s


def delete(sid) -> bool:
    sid = safe_id(sid)
    with _lock:
        items = _load()
        keep = [s for s in items if s["id"] != sid]
        if len(keep) == len(items):
            return False
        _store(keep)
    return True


def prompt_for(sid) -> str:
    """The text the model reads at the start of a conversation in this project ('' outside projects)."""
    s = get(sid)
    if not s:
        return ""
    text = str(s.get("instructions") or "").strip()
    head = f"[Project: {s.get('name')}]"
    if not text:
        return ""
    return (f"{head}\nThis conversation belongs to the project above. Follow these project instructions in every "
            f"reply, unless a later message in this conversation says otherwise:\n\n{text}")
