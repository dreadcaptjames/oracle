"""ORACLE's memory across conversations, and the library folder.

  conversations  the window keeps a copy of every conversation on this computer
                 (data folder/conversations). Unless a conversation is marked private (🔒), its
                 questions and answers become searchable from other conversations.
  library        a folder (data folder/library, or Settings → Library → Open folder) for documents ORACLE
                 should always be able to draw on: notes, manuals, books, code, spreadsheets. Any file
                 type ORACLE can read works, in sub-folders too.
  recall         every question is checked against both (meaning + keywords, rag.hits). Only passages that
                 clearly bear on it are added to what the model sees, marked as [L1], [L2]… and listed
                 under the answer. Asking about them directly ("in my library…", "what did we decide
                 about…", /library) searches harder.

Indexing happens in the background (after a conversation changes, at start-up, and on Rescan), so
questions never wait for it. Memory can be switched off entirely in Settings → Library.
"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

from . import setup

_state = {"busy": False, "queued": False, "done": 0, "total": 0, "error": None}
_lock = threading.Lock()
_ASKS = re.compile(r"\b(my library|in the library|from my (notes|files|documents|library)|(we|you and i|i) "
                   r"(talked|spoke|discussed|chatted|decided|agreed|said|wrote|worked on)|earlier conversation|"
                   r"another conversation|other conversation|last time|previous(ly| conversation)|remember (when|that|what)|"
                   r"did i (tell|mention|ask)|what did (we|i|you))\b", re.I)
MAX_FILE = 200 * 2**20


def wants_library(question: str) -> bool:
    return bool(_ASKS.search(question or ""))


def lib_dir() -> Path:
    d = setup.data_dir() / "library"
    d.mkdir(parents=True, exist_ok=True)
    return d


def conv_dir() -> Path:
    d = setup.data_dir() / "conversations"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cfg_path() -> Path:
    return setup.data_dir() / "library.json"


def settings() -> dict:
    try:
        d = json.loads(_cfg_path().read_text())
    except Exception:
        d = {}
    return {"memory": d.get("memory", True)}


def set_memory(on: bool) -> dict:
    d = settings()
    d["memory"] = bool(on)
    _cfg_path().write_text(json.dumps(d))
    return d


def _safe_id(cid: str) -> str:
    cid = re.sub(r"[^\w-]", "", str(cid or ""))[:64]
    if not cid:
        raise ValueError("no conversation id")
    return cid


# ---------------------------------------------------------------- conversations

def conversation_text(title: str, turns: list, when: float | None = None) -> str:
    stamp = time.strftime("%d %B %Y", time.localtime(when or time.time()))
    out = [f"Conversation: {title or 'Untitled'} ({stamp})"]
    for t in turns:
        q = str(t.get("question") or "").strip()
        a = str(t.get("raw") or t.get("answer") or "").strip()
        kind = (t.get("meta") or {}).get("kind")
        if kind in ("image", "plan") or t.get("format") in ("image", "video", "audio"):
            a = f"(made a {t.get('format') or 'picture'}: {a[:300]})"
        out.append(f"User: {q}\nORACLE: {a[:6000]}")
    return "\n\n".join(out)


DEVICES = ("phone", "tablet", "pc", "computer")


def save_conversation(cid: str, title: str, turns: list, private: bool = False, updated: float | None = None,
                      device: str | None = None, created: float | None = None, space: str | None = None):
    cid = _safe_id(cid)
    d = conv_dir()
    try:  # where a conversation was started never changes, whoever continues it
        old = json.loads((d / f"{cid}.json").read_text())
    except Exception:
        old = {}
    dev = old.get("device") or (device if device in DEVICES else None) or "pc"
    (d / f"{cid}.json").write_text(json.dumps({"id": cid, "title": title, "private": bool(private),
                                               "updated": updated or time.time(), "turns": turns, "device": dev,
                                               "created": old.get("created") or created or updated or time.time(),
                                               "space": re.sub(r"[^\w-]", "", str(space or ""))[:40] or None}))
    txt = d / f"{cid}.txt"
    if private or not turns:
        txt.unlink(missing_ok=True)
    else:
        when = updated / 1000 if updated and updated > 1e11 else updated  # the window sends milliseconds
        txt.write_text(conversation_text(title, turns, when), encoding="utf-8")
        index_soon()


def list_conversations() -> list:
    """Every saved conversation, newest first, without the turns."""
    out = []
    for f in conv_dir().glob("*.json"):
        try:
            c = json.loads(f.read_text())
        except Exception:
            continue
        turns = c.get("turns") or []
        out.append({"id": c.get("id") or f.stem, "title": c.get("title") or "", "private": bool(c.get("private")),
                    "updated": c.get("updated") or 0, "created": c.get("created") or c.get("updated") or 0,
                    "device": c.get("device") or "pc", "count": len(turns), "space": c.get("space")})
    out.sort(key=lambda c: c["updated"], reverse=True)
    return out


def get_conversation(cid: str) -> dict | None:
    try:
        c = json.loads((conv_dir() / f"{_safe_id(cid)}.json").read_text())
    except Exception:
        return None
    c.setdefault("device", "pc")
    return c


def delete_conversation(cid: str | None = None, everything: bool = False):
    d = conv_dir()
    if everything:
        for f in d.glob("*"):
            f.unlink(missing_ok=True)
        return
    cid = _safe_id(cid)
    for ext in ("json", "txt"):
        (d / f"{cid}.{ext}").unlink(missing_ok=True)


def is_private(cid: str | None) -> bool:
    if not cid:
        return False
    try:
        return bool(json.loads((conv_dir() / f"{_safe_id(cid)}.json").read_text()).get("private"))
    except Exception:
        return False


def handoff(title: str, turns: list, llm=None, model=None) -> str:
    """A brief that lets a new conversation carry on where this one stopped."""
    text = conversation_text(title, turns)
    if llm is not None and getattr(llm, "available", lambda: False)():
        from .solvers.llm import fit_prompt, memory_cap
        prompt = fit_prompt(text, int(memory_cap() * 0.7))
        try:
            brief = llm.generate(
                f"{prompt}\n\nWrite the hand-off brief.",
                system="This conversation is too long to continue, so it will carry on in a fresh one. Write a hand-off "
                       "brief in Markdown that lets the next conversation continue seamlessly, as if nothing was lost:\n"
                       "## Goal\n## What we know (facts, figures, the user's preferences and constraints)\n"
                       "## Decisions made\n## Work produced (key code, text, settings, names: quote the final versions "
                       "of short pieces exactly)\n## Where we left off\n## Next steps / open questions\n"
                       "Be specific and complete; skip anything that was superseded. No preamble.",
                temperature=0.2, model=model)
            if brief and len(brief.strip()) > 80:
                return brief.strip()
        except Exception as e:
            if e.__class__.__name__ == "Cancelled":
                raise
    tail = turns[-6:]
    return "## Where we left off\nThe last part of the earlier conversation:\n\n" + "\n\n".join(
        f"**You:** {str(t.get('question') or '')[:1500]}\n\n**ORACLE:** {str(t.get('raw') or t.get('answer') or '')[:3000]}"
        for t in tail)


# ---------------------------------------------------------------- the library folder and indexing

def _library_files() -> list:
    from . import attachments as att
    out = []
    for p in sorted(lib_dir().rglob("*")):
        if not p.is_file() or p.name.startswith(".") or any(x.startswith(".") for x in p.relative_to(lib_dir()).parts):
            continue
        try:
            if p.stat().st_size > MAX_FILE:
                continue
        except OSError:
            continue
        if att.kind_of(p.name) == "document" or (att.kind_of(p.name) == "other" and att.looks_like_text(p)):
            out.append(p)
    return out


def _space_of(stem: str):
    try:
        return json.loads((conv_dir() / f"{stem}.json").read_text()).get("space") or None
    except Exception:
        return None


def sources(exclude: str | None = None, space: str | None = None) -> list:
    """[(path, label, kind)] that memory may search: library files and non-private conversations.
    Projects keep apart: only conversations in the same project (or, outside projects, in none)."""
    if not settings()["memory"]:
        return []
    out = [(p, str(p.relative_to(lib_dir())), "library") for p in _library_files()]
    ex = _safe_id(exclude) if exclude else None
    for t in sorted(conv_dir().glob("*.txt")):
        if t.stem == ex or _space_of(t.stem) != (space or None):
            continue
        title = t.read_text(encoding="utf-8", errors="replace").split("\n", 1)[0].replace("Conversation: ", "")
        out.append((t, f"conversation “{title}”", "conversation"))
    return out


def index_soon():
    """Index whatever is new in the background (coalesces bursts of changes)."""
    with _lock:
        if _state["busy"]:
            _state["queued"] = True
            return
        _state.update(busy=True, queued=False, error=None)
    threading.Thread(target=_index_all, daemon=True, name="oracle-library").start()


def _index_all():
    from . import attachments as att, rag
    try:
        while True:
            items = sources()
            _state.update(total=len(items), done=0)
            for p, label, _ in items:
                try:
                    if rag.cached(p, label) is None:
                        rag.index(p, label, att.text_of)
                except Exception:
                    pass
                _state["done"] += 1
            with _lock:
                if not _state["queued"]:
                    break
                _state["queued"] = False
    except Exception as e:
        _state["error"] = str(e)
    finally:
        _state["busy"] = False


def status() -> dict:
    files = _library_files()
    convs = list(conv_dir().glob("*.json"))
    private = 0
    for c in convs:
        try:
            private += bool(json.loads(c.read_text()).get("private"))
        except Exception:
            pass
    return dict(settings(), folder=str(lib_dir()), files=len(files), conversations=len(convs), private=private,
                indexing=dict(_state))


def recall(question: str, exclude: str | None = None, budget: int = 6000, force: bool = False,
           space: str | None = None) -> tuple:
    """(context text with [L1]… labels, sources for the answer, trace note) from memory, or ("", [], None)."""
    from . import rag
    if not question.strip():
        return "", [], None
    indexes, kinds = [], []
    for p, label, kind in sources(exclude, space):
        ix = rag.cached(p, label)
        if ix and ix["chunks"]:
            indexes.append(ix)
            kinds.append(kind)
    if not indexes:
        return "", [], None
    found = rag.hits(indexes, question, force=force or wants_library(question))
    if not found:
        return "", [], None
    parts, srcs, size, seen = [], [], 0, {}
    for score, i, j in found:
        c = indexes[i]["chunks"][j]
        if size + len(c["text"]) > budget:
            continue
        name = indexes[i]["name"]
        if name not in seen:
            seen[name] = len(seen) + 1
            srcs.append({"n": f"L{seen[name]}", "title": name + (f" ({c['where']})" if c.get("where") else ""),
                         "kind": kinds[i]})
        parts.append(f"[L{seen[name]}] {name}" + (f", {c['where']}" if c.get("where") else "") + f":\n{c['text']}")
        size += len(c["text"])
    note = (f"Recalled {len(parts)} passage(s) from your library and other conversations: "
            + ", ".join(s["title"] for s in srcs))
    return "\n\n".join(parts), srcs, note
