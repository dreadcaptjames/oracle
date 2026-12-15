"""Investigate: the checks that ordinary code does better than a language model.

Dates and times are parsed into real values so the timeline is sorted properly; identifiers (phone numbers, e-mail
addresses, amounts, plates, account numbers) are pulled out and matched across files; and plain rules flag conflicts:
one person in two places at overlapping times, or the same person and action given different times on the same day.
Facts are also grouped (by person, by day) so the language model compares a handful of related facts at a time,
and the facts relevant to a question or theory are picked out before the model reasons over them.
"""
from __future__ import annotations

import datetime as dt
import re

MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}

_TIME = re.compile(r"(?<!\d)(\d{1,2})(?::(\d{2}))?(?::\d{2})?\s*([ap]\.?m\.?)?(?![\d/])", re.I)


def parse_when(s: str):
    """(date or None, minutes after midnight or None) from text such as '12 March 2024, 9:15pm' or '2024-03-12T21:15'."""
    s = (s or "").strip()
    if not s:
        return None, None
    day = None
    rest = s
    m = re.search(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        y, mo, d = map(int, m.groups())
    else:
        m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([A-Za-z]{3,9})\.?,?\s+(\d{4})", s)
        if m and m.group(2)[:3].lower() in MONTHS:
            d, mo, y = int(m.group(1)), MONTHS[m.group(2)[:3].lower()], int(m.group(3))
        else:
            m = re.search(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", s)
            if m and m.group(1)[:3].lower() in MONTHS:
                mo, d, y = MONTHS[m.group(1)[:3].lower()], int(m.group(2)), int(m.group(3))
            else:
                m = re.search(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b", s)
                if m:
                    a, b, y = map(int, m.groups())
                    y += 2000 if y < 100 else 0
                    mo, d = (a, b) if a <= 12 else (b, a)  # US order unless it can't be
                else:
                    m = None
    if m:
        try:
            day = dt.date(y, mo, d)
        except ValueError:
            day = None
        rest = s[:m.start()] + " " + s[m.end():]
    mins = None
    for t in _TIME.finditer(rest):
        h, mi, ap = int(t.group(1)), int(t.group(2) or 0), (t.group(3) or "").lower().replace(".", "")
        if not ap and t.group(2) is None:
            continue  # a bare number isn't a time
        if ap == "pm" and h < 12:
            h += 12
        elif ap == "am" and h == 12:
            h = 0
        if h < 24 and mi < 60:
            mins = h * 60 + mi
            break
    if mins is None and re.search(r"\bnoon\b", rest, re.I):
        mins = 720
    if mins is None and re.search(r"\bmidnight\b", rest, re.I):
        mins = 0
    return day, mins


def sort_key(f: dict):
    day, mins = parse_when(f.get("when", ""))
    return (day or dt.date.max, mins if mins is not None else 24 * 60)


def label(day, mins) -> str:
    out = day.strftime("%d %b %Y") if day else ""
    if mins is not None:
        out += (" " if out else "") + f"{mins // 60:02d}:{mins % 60:02d}"
    return out


def timeline(facts: list, limit: int = 300) -> list:
    """Every fact with a date or time, in real time order (undated times last)."""
    rows = []
    for f in facts:
        day, mins = parse_when(f.get("when", ""))
        if day is None and mins is None:
            continue
        rows.append(((day or dt.date.max, mins if mins is not None else 24 * 60, f["id"]),
                     {"when": label(day, mins) + (f" ({f['when']})" if not day else ""), "what": f.get("fact", "")[:300],
                      "facts": [f["id"]]}))
    rows.sort(key=lambda r: (r[0][0], r[0][1], int(re.sub(r"\D", "", r[0][2]) or 0)))
    return [r[1] for r in rows[:limit]]


# ------------------------------------------------------------------ identifiers

_IDS = [
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("phone", re.compile(r"(?<![\w/])\+?\d[\d ()-]{7,}\d\b")),
    ("amount", re.compile(r"(?:[$£€]\s?\d[\d,]*(?:\.\d{2})?|\b\d[\d,]*(?:\.\d{2})?\s?(?:dollars|usd|eur|gbp|pounds|euros)\b)", re.I)),
    ("account", re.compile(r"\b(?:account|acct|iban|card|invoice|order|ref(?:erence)?|case)\s*(?:no\.?|number|#)?\s*[:#]?\s*([A-Z0-9-]{4,})\b", re.I)),
    ("plate", re.compile(r"\b(?:plate|registration|reg\.?|licen[cs]e)\s*(?:no\.?|number)?\s*[:#]?\s*([A-Z0-9][A-Z0-9 -]{3,8}[A-Z0-9])\b", re.I)),
]


def _clean_id(kind: str, v: str) -> str:
    if kind == "phone":
        d = re.sub(r"\D", "", v)
        return d[-10:] if len(d) >= 10 else d
    if kind == "amount":
        try:
            return f"{float(re.sub(r'[^\d.]', '', v)):.2f}"
        except ValueError:
            return v
    return re.sub(r"[\s-]", "", v).lower()


def identifiers(f: dict) -> list:
    text = " ".join([f.get("fact", ""), f.get("quote", "")])
    out = set()
    for kind, rx in _IDS:
        for m in rx.finditer(text):
            v = m.group(1) if rx.groups else m.group(0)
            if kind == "phone" and len(re.sub(r"\D", "", v)) < 7:
                continue
            if kind == "phone" and re.fullmatch(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", v.strip()):
                continue
            out.add((kind, _clean_id(kind, v), v.strip()))
    return sorted(out)


def shared_identifiers(facts: list) -> list:
    """Identifiers that turn up in more than one file: links between sources."""
    seen: dict = {}
    for f in facts:
        for kind, key, raw in identifiers(f):
            e = seen.setdefault((kind, key), {"kind": kind, "value": raw, "facts": [], "sources": set()})
            e["facts"].append(f["id"])
            e["sources"].add(f.get("source", ""))
    out = [dict(e, sources=sorted(e["sources"])) for e in seen.values() if len(e["sources"]) > 1]
    return sorted(out, key=lambda e: -len(e["facts"]))[:30]


# ------------------------------------------------------------------ rule-based conflicts

_ACTIONS = ["left", "leave", "arrived", "arrive", "called", "phoned", "texted", "messaged", "sent", "met", "saw",
            "paid", "bought", "woke", "slept", "went", "came", "returned", "drove", "picked up", "dropped off", "got home"]


def _who(f) -> list:
    return [w.strip().lower() for w in f.get("who") or [] if len(w.strip()) > 1]


def _action(f) -> str:
    t = " " + (f.get("fact", "") + " " + f.get("quote", "")).lower() + " "
    for a in _ACTIONS:
        if f" {a} " in t or f" {a}," in t or f" {a}." in t:
            return {"leave": "left", "arrive": "arrived", "phoned": "called"}.get(a, a)
    return ""


def _place(f) -> str:
    return re.sub(r"[^a-z0-9 ]", "", (f.get("where") or "").lower()).strip()


def rule_conflicts(facts: list, window: int = 30) -> list:
    """Conflicts plain logic can see: someone in two places at once; one action given two different times."""
    timed = []
    for f in facts:
        day, mins = parse_when(f.get("when", ""))
        if mins is not None and _who(f):
            timed.append((f, day, mins))
    out, seen = [], set()
    for i, (a, da, ma) in enumerate(timed):
        for b, db, mb in timed[i + 1:]:
            if da and db and da != db:
                continue
            if (da is None) != (db is None):
                continue  # one dated, one not: can't tell they're the same day
            same_source = a.get("source") == b.get("source")
            people = set(_who(a)) & set(_who(b))
            if not people:
                continue
            key = tuple(sorted((a["id"], b["id"])))
            if key in seen:
                continue
            pa, pb = _place(a), _place(b)
            who = ", ".join(sorted(people)).title()
            if abs(ma - mb) <= window and pa and pb and pa not in pb and pb not in pa:
                seen.add(key)
                out.append({"facts": list(key), "severity": "high" if not same_source else "medium", "source": "rule",
                            "issue": f"{who} is placed at {a['where']} and at {b['where']} within {abs(ma - mb)} minutes "
                                     f"of each other ({label(da, ma)} / {label(db, mb)})."})
                continue
            act = _action(a)
            if act and act == _action(b) and abs(ma - mb) > window and (da == db) and a.get("source") != b.get("source"):
                seen.add(key)
                out.append({"facts": list(key), "severity": "medium", "source": "rule",
                            "issue": f"{who} '{act}' at {label(da, ma)} in {a.get('source')} but at {label(db, mb)} in "
                                     f"{b.get('source')}. Check whether these are the same event."})
    return out[:40]


# ------------------------------------------------------------------ grouping and relevance

def groups(facts: list, size: int = 40, most: int = 10) -> list:
    """(title, facts) groups of related facts for focused comparison: each person, then each day with several facts."""
    by_person: dict = {}
    for f in facts:
        for w in _who(f):
            by_person.setdefault(w, []).append(f)
    by_day: dict = {}
    for f in facts:
        day, _ = parse_when(f.get("when", ""))
        if day:
            by_day.setdefault(day, []).append(f)
    out, covered = [], set()
    for w, fs in sorted(by_person.items(), key=lambda kv: -len(kv[1])):
        if len(fs) >= 2:
            fs = sorted(fs, key=sort_key)[:size]
            out.append((f"everything about {w.title()}", fs))
            covered.add(frozenset(x["id"] for x in fs))
    for d, fs in sorted(by_day.items(), key=lambda kv: -len(kv[1])):
        ids = frozenset(x["id"] for x in fs)
        if len(fs) >= 3 and ids not in covered:
            out.append((f"everything on {d:%d %b %Y}", sorted(fs, key=sort_key)[:size]))
    return out[:most]


_STOP = set("the a an and or of to in on at for with by from was were is are be been he she they it his her their them "
            "this that what who when where why how did does do not no yes than then there here about into after before "
            "had has have would could should will can".split())


def _words(s: str) -> set:
    return {w for w in re.findall(r"[a-z0-9']+", (s or "").lower()) if len(w) > 2 and w not in _STOP}


def relevant(facts: list, query: str, limit: int = 80) -> list:
    """The facts that bear on a question or theory, in their original order: word overlap, names, and the other
    facts about the people it mentions."""
    q = _words(query)
    names = {w for f in facts for w in _who(f) if w and any(p in q for p in w.split())}
    scored = []
    for i, f in enumerate(facts):
        text = " ".join([f.get("fact", ""), f.get("quote", ""), f.get("where", ""), f.get("when", ""), " ".join(f.get("who") or [])])
        s = len(q & _words(text)) + 2 * len(names & set(_who(f)))
        scored.append((s, i, f))
    hit = [x for x in scored if x[0] > 0]
    hit.sort(key=lambda x: (-x[0], x[1]))
    pick = hit[:limit]
    if len(pick) < min(limit, 25):  # a vague question still gets enough of the record to work with
        have = {x[1] for x in pick}
        pick += [x for x in scored if x[1] not in have][:min(limit, 25) - len(pick)]
    return [f for _, _, f in sorted(pick, key=lambda x: x[1])]
