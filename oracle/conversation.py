"""Conversations: follow-up questions that build on earlier answers.

The window (or the terminal) sends the earlier turns with each new question. This module
  * summarises them into context the models can read,
  * finds what a follow-up refers to (the last picture, page, code, song, video, or
    the turn the user explicitly replied to),
  * rewrites the follow-up as a self-contained request ("now integrate it" ->
    "integrate x^2 - 5x + 6"), and
  * decides whether it asks to change that earlier result or to do something new.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

# set per request by the server: the project (space) this conversation belongs to
REQUEST = {"space": None}

MAX_TURNS = 8
ARTIFACTS = ("image", "design", "code", "audio", "video", "project")

_REFERS = re.compile(
    r"\b(it|its|this|that|these|those|them|they|he|she|the (image|picture|photo|painting|page|site|design|layout|"
    r"code|function|script|program|song|track|tune|melody|music|beat|video|clip|answer|result|one|first|second|"
    r"third|last|previous)|above|again|another|more|less|instead|also|too|now|then|same|previous|earlier|"
    r"why|how come|and what|what about|which one)\b", re.I)
_EDIT = re.compile(
    r"\b(make|change|turn|add|remove|delete|replace|swap|move|fix|tweak|adjust|edit|update|improve|refine|redo|"
    r"rewrite|revise|shorten|lengthen|extend|darker|lighter|brighter|bigger|smaller|larger|faster|slower|louder|"
    r"softer|warmer|cooler|longer|shorter|simpler|cleaner|bolder|more|less|without|instead|rename|translate|"
    r"convert|refactor|optimi[sz]e|speed up|slow down|add (a|an|some)|put|set)\b", re.I)
_AGAIN = re.compile(r"\b(another( one)?|again|one more|new version|try again|re-?roll|different (one|version|take))\b", re.I)

REWRITE_SYSTEM = """You turn a follow-up message into a self-contained request.
Given the conversation and the user's new message, reply with JSON only:
{"standalone": "...", "edits_previous": true|false}
- "standalone": the new message rewritten so it can be understood WITHOUT the conversation: replace pronouns and
  references ("it", "that", "the second one", "now integrate it") with what they refer to, including exact
  expressions, names and values from the conversation. Keep the user's intent, wording style and every detail.
- "edits_previous": true when the user asks to modify the result ORACLE just produced (an image, page, code, song,
  video or answer), false when they ask something new or ask a question about it.
Do not answer the message."""


@dataclass
class Followup:
    standalone: str
    edits: bool = False
    target: Optional[dict] = None          # the earlier turn being referred to
    again: bool = False                    # "another one": same request, fresh result
    context: str = ""                      # conversation summary for the models
    carry: list = field(default_factory=list)  # attachment ids still in play


def _short(text: str, n: int) -> str:
    text = re.sub(r"\s+\n", "\n", str(text or "")).strip()
    return text if len(text) <= n else text[:n] + " …"


def artifact_kind(turn: dict) -> Optional[str]:
    fmt, meta = turn.get("format"), turn.get("meta") or {}
    if fmt == "image" and meta.get("images"):
        return "image"
    if fmt == "video" and meta.get("video"):
        return "video"
    if fmt == "audio" and meta.get("audio"):
        return "audio"
    if fmt == "design" and meta.get("project"):
        return "project"
    if fmt == "design" and meta.get("html"):
        return "design"
    if fmt == "markdown" and "```" in str(turn.get("answer", "")) and str(turn.get("solver", "")).startswith("code"):
        return "code"
    return None


def describe(turn: dict, limit: int = 1500) -> str:
    """One earlier turn as text a model can read."""
    q = _short(turn.get("question", ""), 600)
    meta, kind = turn.get("meta") or {}, artifact_kind(turn)
    if kind == "image":
        a = f"[painted {len(meta['images'])} image(s) from the prompt: {meta.get('prompt', '')}]"
    elif kind == "video":
        a = f"[made a {meta['video'].get('duration', '?')} s video from the prompt: {meta.get('prompt', '')}]"
    elif kind == "audio":
        a = (f"[made the {'song' if meta.get('kind') == 'song' else 'piece'} \"{meta.get('title', '')}\" — "
             f"{meta.get('tags', '')}]" + (f"\nLyrics:\n{_short(meta.get('lyrics'), 800)}"
                                            if meta.get("lyrics") not in (None, "", "[instrumental]") else ""))
    elif kind == "project":
        p = meta["project"]
        a = (f"[built a multi-file web project “{p.get('title', '')}”: "
             + ", ".join(f["path"] for f in p.get("files", [])) + (f"; libraries: {', '.join(p['libs'])}" if p.get("libs") else "") + "]")
    elif kind == "design":
        title = re.search(r"<title>(.*?)</title>", meta.get("html", ""), re.S | re.I)
        a = f"[designed a web page{': ' + title.group(1).strip() if title else ''}]"
    else:
        a = _short(turn.get("answer", ""), limit)
    atts = meta.get("attachments") or []
    if atts:
        q += "  (attached: " + ", ".join(x.get("name", "?") for x in atts) + ")"
    return f"User: {q}\nORACLE: {a}"


def context(history: list, limit_chars: int = 6000) -> str:
    parts, total = [], 0
    for turn in reversed(history[-MAX_TURNS:]):
        d = describe(turn)
        if total + len(d) > limit_chars and parts:
            break
        parts.append(d); total += len(d)
    return "\n\n".join(reversed(parts))


def knowledge(history: list, limit_chars: int = 12000) -> str:
    """What the research runs in this conversation found (newest last), as briefs the models can build on.
    A research answer counts unless the user switched it off (meta.knowledge false)."""
    out = []
    for turn in history or []:
        meta = turn.get("meta") or {}
        r = meta.get("research")
        if not isinstance(r, dict) or meta.get("knowledge") is False:
            continue
        b = str(r.get("brief") or "").strip() or _short(turn.get("answer", ""), 2500)
        out.append(b)
    text, total = [], 0
    for b in reversed(out):  # keep the newest when there's too much
        if total + len(b) > limit_chars and text:
            break
        text.append(b); total += len(b)
    return "\n\n---\n\n".join(reversed(text))


INFORM_SYSTEM = """Earlier in this conversation the user ran research. You are given the research briefs and a new
creative request (a picture, video, animation, song, poster or page). Rewrite the request so it uses the research
wherever it is relevant: accurate names, appearance, colours, sizes, anatomy, behaviour, settings, eras, facts,
terminology. Keep the user's intent, subject, style and every detail they gave; only add accurate specifics. If the
research has nothing to do with the request, return the request unchanged. Reply with the request only, no preamble,
at most 120 words."""


def inform(request: str, history: list, llm, model=None) -> str:
    """A creative request enriched with what this conversation's research found (or unchanged)."""
    k = knowledge(history, 8000)
    if not k or llm is None or not hasattr(llm, "generate") or not str(request or "").strip():
        return request
    try:
        out = llm.generate(f"Research briefs:\n{k}\n\nCreative request: {request}", system=INFORM_SYSTEM,
                           model=model, temperature=0.2)
    except Exception:
        return request
    out = re.sub(r"^\s*(rewritten request|request)\s*:\s*", "", str(out or "").strip(), flags=re.I).strip().strip('"')
    return out if 3 <= len(out) <= 2000 else request


def _sources_note(meta: dict, full: bool) -> str:
    """The web pages an answer was built from, so 'what did the second source say?' still works."""
    src = meta.get("sources") or []
    if not src or not isinstance(src, list):
        return ""
    lines = []
    for x in src[:8]:
        if not isinstance(x, dict):
            continue
        head = f"[{x.get('n', '?')}] {x.get('title', '')}" + (f" ({x['url']})" if x.get("url") else "")
        ex = str(x.get("excerpt") or "").strip() if full else ""
        lines.append(head + (f": {ex}" if ex else ""))
    return ("\n\n[Sources this answer used]\n" + "\n".join(lines)) if lines else ""


def messages(history: list, limit_chars: int | None = None) -> list:
    """The conversation as chat messages (oldest first), the way ChatGPT/Claude/Gemini see it:
    each question and ORACLE's full reply, with the web sources it used. Pictures, songs, videos and pages
    appear as short descriptions. When it gets too long, older turns are condensed (question and the start of
    the reply), and only past that are the oldest dropped (with a one-line note)."""
    if limit_chars is None:  # about a third of the language model's memory for the conversation so far
        try:
            from .solvers.llm import memory_cap, CHARS_PER_TOKEN
            limit_chars = max(28000, int(memory_cap() * CHARS_PER_TOKEN * 0.33))
        except Exception:
            limit_chars = 28000
    pairs, total, condensed = [], 0, False
    extra = int(limit_chars * 0.25)  # room for condensed older turns
    for i, turn in enumerate(reversed(history)):
        meta, kind = turn.get("meta") or {}, artifact_kind(turn)
        q = str(turn.get("question", "")).strip() or "(sent attachments)"
        atts = meta.get("attachments") or []
        if atts:
            q += ("\n[attached: " + ", ".join(x.get("name", "?") for x in atts) +
                  " (still part of this conversation: its text is given again with any question about it)]")
        if kind and kind != "code":
            a = describe(turn).split("ORACLE: ", 1)[-1]
        else:
            a = str(turn.get("answer", "")).strip()
            if len(a) > 8000:
                a = a[:8000] + " …"
        if not condensed:
            a += _sources_note(meta, full=i < 4)
            if total + len(q) + len(a) > limit_chars and pairs:
                condensed = True
        if condensed:  # older turns: the gist only
            q, a = _short(q, 300), _short(a, 500) + _sources_note(meta, full=False)[:400]
            if total + len(q) + len(a) > limit_chars + extra:
                break
            a = "(condensed) " + a
        pairs.append((q, a or "(no answer)"))
        total += len(q) + len(a)
    msgs = []
    try:
        from . import spaces
        rules = spaces.prompt_for(REQUEST.get("space"))
    except Exception:
        rules = ""
    if rules:  # a project's instructions: always given, never condensed or dropped
        msgs += [{"role": "user", "content": rules},
                 {"role": "assistant", "content": "Understood. I'll follow these project instructions throughout."}]
    dropped = len(history) - len(pairs)
    k = knowledge(history[:dropped], 8000) if dropped > 0 else ""
    if k:  # research that scrolled out of view stays known
        msgs += [{"role": "user", "content": "[Research from earlier in this conversation, for reference]\n" + k},
                 {"role": "assistant", "content": "Noted. I'll build on that research."}]
    if dropped > 0:
        msgs += [{"role": "user", "content": f"[{dropped} earlier messages of this conversation are not shown]"},
                 {"role": "assistant", "content": "Understood."}]
    for q, a in reversed(pairs):
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return msgs


def transcript(history: list, limit_chars: int | None = None) -> str:
    """The same conversation memory as messages(), as plain text for single-prompt engines."""
    return "\n\n".join(("User: " if m["role"] == "user" else "ORACLE: ") + m["content"]
                       for m in messages(history, limit_chars))


def find_target(history: list, reply_to: Optional[int] = None) -> Optional[dict]:
    if reply_to is not None and 0 <= reply_to < len(history):
        return history[reply_to]
    for turn in reversed(history):
        if artifact_kind(turn) or turn.get("answer"):
            return turn
    return None


def carried_attachments(history: list) -> list:
    """Attachments from earlier turns (most recent first), so 'what about page 3?' still has the PDF."""
    ids = []
    for turn in reversed(history):  # the whole conversation: a document attached early stays readable
        for a in (turn.get("meta") or {}).get("attachments") or []:
            if a.get("id") and a["id"] not in ids:
                ids.append(a["id"])
    return ids[:6]


def resolve(question: str, history: list, llm=None, reply_to: Optional[int] = None) -> Followup:
    q = question.strip()
    if not history:
        return Followup(q)
    target = find_target(history, reply_to)
    kind = artifact_kind(target) if target else None
    ctx = context(history)
    refers = bool(_REFERS.search(q)) or reply_to is not None or len(q.split()) <= 4
    again = bool(_AGAIN.search(q)) and kind in ARTIFACTS
    edits = bool(kind) and (bool(_EDIT.search(q)) or reply_to is not None) and not again
    standalone = q
    if refers and llm is not None:
        try:
            if llm.available():
                from . import devices
                raw = llm.generate(f"Conversation so far:\n{ctx}\n\nNew message: {q}", system=REWRITE_SYSTEM,
                                   temperature=0.1, model=devices.helper_model() or None)
                m = re.search(r"\{.*\}", raw, re.S)
                data = json.loads(m.group(0)) if m else {}
                if isinstance(data.get("standalone"), str) and len(data["standalone"].strip()) >= 2:
                    standalone = data["standalone"].strip()
                if isinstance(data.get("edits_previous"), bool) and kind:
                    edits = data["edits_previous"] and not again
        except Exception:
            pass
    elif refers and target:  # no model to rewrite with: anchor the follow-up to what came before
        standalone = f"{q} (regarding: {_short(target.get('question', ''), 200)})"
    return Followup(standalone=standalone, edits=edits and refers, target=target, again=again and refers,
                    context=ctx, carry=carried_attachments(history))
