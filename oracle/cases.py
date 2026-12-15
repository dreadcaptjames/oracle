"""Investigate: forensic case files.

A case is a folder of evidence (documents, messages, screenshots, photos). ORACLE reads every item and keeps a
record of what it actually says: each fact carries the file it came from and, for text, a quote that is checked
against the file word for word. From the record it builds a timeline, a list of people, contradictions between
sources, details that are easy to miss, and open questions. Theories are tested adversarially: what the theory
needs, which evidence supports it, which contradicts it, and what is missing.

The rule throughout: evidence and inference are kept apart, and nothing without a source counts as a fact.
Everything stays on this computer, under <data>/cases/<id>/.
"""
from __future__ import annotations

import json
import re
import shutil
import threading
import time
from pathlib import Path

from . import casecheck as cc

CHUNK = 6000          # characters of a document read per extraction call
MAX_TEXT = 400_000    # characters read from any one document
MAX_FACTS_IN_PROMPT = 400
MAX_CRITIC = 25      # contradictions double-checked per analysis

_lock = threading.Lock()
_jobs: dict = {}

EXTRACT_SYSTEM = """You are a meticulous forensic examiner building an evidence record. From the excerpt, list every
fact that could matter to an investigation: events, times and dates, places, people and what they did or said,
amounts, identifiers (phone numbers, plates, accounts), claims people make, and small details (a time zone, a
spelling, an odd word choice, something that changed). Record what the source SAYS, not what you conclude.
Reply with JSON only: {"facts": [{"fact": "...", "who": ["names"], "when": "date/time as written, or empty",
"where": "place or empty", "kind": "event|statement|claim|detail|number", "quote": "exact words copied from the
excerpt that show it"}]}. The quote must be copied exactly. No facts → {"facts": []}."""

PHOTO_ASK = """Examine this picture as a forensic investigator would. Describe, plainly and completely: who and
what is in it; all visible text (signs, screens, labels, plates, documents, timestamps); clothing and objects;
the setting; time-of-day cues (light, shadows and their direction, lamps, sky); weather; reflections; anything
unusual, out of place, or suggesting the picture was edited or staged (mismatched lighting or shadows, warped
edges, cloned areas, inconsistent resolution). Separate what you can see from what you infer."""

ANALYSE_SYSTEM = """You are a sceptical forensic analyst. You are given a numbered evidence record (each fact has
an id like F12, its source file, and whether its quote was verified in the file), plus checks already made by
code. Work ONLY from the record. Reply with JSON only:
{"details": [{"detail": "something easy to miss", "why": "why it matters", "facts": ["F4"]}],
 "questions": [{"question": "what would settle something", "where": "which record or source would answer it"}]}
Details: what a careful investigator would notice and a casual reader would not (a changed story, an odd word, a
time zone, a gap, something that should be there and isn't). Questions: gaps that matter. Never invent facts;
cite ids for every detail."""

CONTRA_SYSTEM = """You are a sceptical forensic analyst comparing a small group of related facts from an evidence
record. Compare every fact with every other: times, places, amounts, who was there, what was said, and accounts
of the same event that disagree. Report only real conflicts: facts that cannot all be true, or accounts that
clearly differ. Different events at different times are not conflicts. Reply with JSON only:
{"contradictions": [{"facts": ["F3", "F9"], "issue": "exactly what doesn't fit", "severity": "high|medium|low"}]}
No conflicts → {"contradictions": []}."""

CRITIC_SYSTEM = """You are checking another analyst's work. You are given a claimed contradiction and the facts it
cites, with their quotes. Decide strictly whether the facts really conflict as claimed, or whether it is a
misreading, a different event, a different person, or compatible once read carefully. Reply with JSON only:
{"holds": true or false, "severity": "high|medium|low", "issue": "the conflict restated precisely, or why it doesn't hold"}"""

THINK = ("\nFirst reason step by step inside <think> and </think>, checking each point against the facts. Then, after "
         "</think>, give the reply.")

THEORY_SYSTEM = """You are a sceptical forensic analyst whose job is to shoot holes in theories. You are given a
numbered evidence record and a theory. Test the theory against the record ONLY. Work out what must be true if the
theory is right, then check each requirement. Look hardest for evidence against it, timing problems, missing
evidence that should exist if it were true, and simpler explanations. Do not be agreeable.
Reply with JSON only: {"verdict": "supported|weak|ruled out|undetermined", "summary": "two or three sentences",
"requires": ["what must be true"], "for": [{"facts": ["F1"], "why": "..."}],
"against": [{"facts": ["F2"], "why": "..."}], "missing": ["evidence that should exist but doesn't"],
"alternatives": ["other explanations that fit the record as well or better"]}. Cite ids for every point."""

ASK_SYSTEM = """You are a careful forensic analyst answering a question about a case from its numbered evidence
record. Answer ONLY from the record. Cite fact ids in square brackets, like [F3]. Keep what the evidence shows
apart from what you infer, and say so plainly when the record doesn't answer the question."""

SUGGEST_SYSTEM = """You are a forensic analyst. From the numbered evidence record, propose up to four distinct
theories that could explain the situation, including at least one that is less obvious. Reply with JSON only:
{"theories": ["one sentence each"]}"""


# ------------------------------------------------------------------ storage

def root() -> Path:
    from . import setup
    d = setup.data_dir() / "cases"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (s or "").lower()).strip("-")[:40] or "case"


def _path(cid: str) -> Path:
    return root() / _slug(cid) / "case.json"


def load(cid: str) -> dict | None:
    p = _path(cid)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save(c: dict):
    p = _path(c["id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def _update(cid: str, **kw) -> dict:
    with _lock:
        c = load(cid) or {}
        c.update(kw)
        _save(c)
        return c


def files_dir(cid: str) -> Path:
    return root() / _slug(cid) / "files"


def create(name: str) -> dict:
    name = (name or "").strip()[:80]
    if not name:
        raise ValueError("give the case a name")
    base = _slug(name)
    cid, n = base, 1
    while _path(cid).exists():
        n += 1
        cid = f"{base}-{n}"
    c = {"id": cid, "name": name, "created": time.time(), "status": "empty", "message": "Add evidence to begin.",
         "files": [], "facts": [], "timeline": [], "contradictions": [], "details": [], "questions": [],
         "theories": [], "qa": []}
    with _lock:
        _save(c)
    return c


def listing() -> list:
    out = []
    for p in sorted(root().glob("*/case.json")):
        c = load(p.parent.name)
        if c:
            out.append({"id": c["id"], "name": c["name"], "status": c.get("status"), "files": len(c.get("files", [])),
                        "facts": len(c.get("facts", [])), "created": c.get("created", 0)})
    return sorted(out, key=lambda c: -c["created"])


def full(cid: str) -> dict | None:
    c = load(cid)
    if c and c.get("status") in ("reading", "analysing", "testing") and c["id"] not in _jobs:
        c = _update(c["id"], status="stopped", message="Interrupted (ORACLE was closed). Press Analyse to carry on.")
    return c


def busy(cid: str) -> bool:
    t = _jobs.get(_slug(cid))
    return bool(t and t.is_alive())


def delete(cid: str):
    if busy(cid):
        raise ValueError("wait for the current job to finish")
    shutil.rmtree(root() / _slug(cid), ignore_errors=True)


def add_files(cid: str, files: list) -> dict:
    from . import attachments
    c = load(cid)
    if not c:
        raise ValueError("no such case")
    if busy(cid):
        raise ValueError("wait for the current job to finish, then add more")
    d = files_dir(c["id"])
    d.mkdir(parents=True, exist_ok=True)
    have = {f["name"] for f in c["files"]}
    for f in files:
        f = Path(f)
        if not f.is_file():
            continue
        name = attachments.safe_name(re.sub(r"^[0-9a-f]{8,}-", "", f.name)) or "file"
        stem, ext, n = Path(name).stem, Path(name).suffix, 1
        while name in have:
            n += 1
            name = f"{stem}-{n}{ext}"
        shutil.copy(f, d / name)
        have.add(name)
        c["files"].append({"name": name, "kind": attachments.kind_of(name), "added": time.time(), "read": False,
                           "size": (d / name).stat().st_size})
    c.update(status="new evidence" if c["files"] else "empty",
             message=f"{len(c['files'])} item(s). Press Analyse to read the new evidence.")
    with _lock:
        _save(c)
    return c


def remove_file(cid: str, name: str) -> dict:
    c = load(cid)
    if not c or busy(cid):
        raise ValueError("wait for the current job to finish")
    c["files"] = [f for f in c["files"] if f["name"] != name]
    c["facts"] = [f for f in c["facts"] if f.get("source") != name]
    (files_dir(c["id"]) / Path(name).name).unlink(missing_ok=True)
    c.update(status="new evidence", message="Evidence removed. Press Analyse to rebuild the findings.")
    with _lock:
        _save(c)
    return c


def file_path(cid: str, name: str) -> Path | None:
    p = files_dir(cid) / Path(name).name
    return p if p.is_file() else None


# ------------------------------------------------------------------ helpers

def _strip_think(raw: str) -> str:
    raw = raw or ""
    if "</think>" in raw:
        raw = raw.rsplit("</think>", 1)[1]
    return raw.strip()


def _reason(llm, prompt: str, system: str, model, temperature: float = 0.2) -> str:
    """A request with step-by-step reasoning first; only the reply after the reasoning is returned."""
    return _strip_think(llm.generate(prompt, system=system + THINK, model=model, temperature=temperature))


def _json(raw: str) -> dict:
    raw = _strip_think(raw)
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[“”\"'‘’]", "", s or "")).strip().lower()


def quote_found(quote: str, text: str) -> bool:
    """The quote really is in the source (ignoring spacing, quote marks and case)."""
    q = _norm(quote)
    return len(q) >= 4 and q in _norm(text)


def model_for(llm, on_status=None) -> str:
    """The biggest model this computer runs well: investigations need the best reading it can do."""
    from . import effort, setup
    base = getattr(llm, "model", None)
    want = effort.deep_model(base)
    if want != base:
        try:
            if setup.has_model(want) or setup.ensure_llm(want, on_status):
                return want
        except Exception:
            pass
    return base


def exif_of(path: Path) -> dict:
    """The camera's hidden notes in a photo: when, with what, where, and with which software it was saved."""
    out = {}
    try:
        from PIL import Image, ExifTags
        im = Image.open(path)
        out["size"] = f"{im.width}×{im.height}"
        ex = im.getexif()
        tags = {ExifTags.TAGS.get(k, k): v for k, v in ex.items()}
        try:
            tags.update({ExifTags.TAGS.get(k, k): v for k, v in ex.get_ifd(0x8769).items()})
        except Exception:
            pass
        for k in ("DateTimeOriginal", "DateTime", "OffsetTimeOriginal", "Make", "Model", "Software", "LensModel",
                  "ImageDescription", "Artist"):
            if tags.get(k):
                out[k] = str(tags[k]).strip("\x00 ")[:80]
        try:
            g = ex.get_ifd(0x8825)
            if g and 2 in g and 4 in g:
                def deg(v, ref):
                    d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
                    return -d if ref in ("S", "W") else d
                out["GPS"] = f"{deg(g[2], g.get(1, 'N')):.5f}, {deg(g[4], g.get(3, 'E')):.5f}"
        except Exception:
            pass
    except Exception as e:
        out["error"] = f"couldn't read: {e}"[:120]
    return out


def photo_flags(meta: dict) -> list:
    flags = []
    if "error" in meta:
        return flags
    if not any(k in meta for k in ("DateTimeOriginal", "Make", "Model")):
        flags.append("No camera information: the picture was saved by an app, screenshot, or had it removed "
                     "(common for photos sent through messaging apps or social media).")
    sw = meta.get("Software", "")
    if re.search(r"photoshop|lightroom|gimp|snapseed|picsart|facetune|affinity|pixelmator|canva", sw, re.I):
        flags.append(f"Saved with editing software ({sw}).")
    if meta.get("DateTime") and meta.get("DateTimeOriginal") and meta["DateTime"] != meta["DateTimeOriginal"]:
        flags.append(f"Changed after it was taken: taken {meta['DateTimeOriginal']}, last saved {meta['DateTime']}.")
    return flags


def record_block(c: dict, limit: int = MAX_FACTS_IN_PROMPT, facts: list | None = None) -> str:
    total = len(c.get("facts", [])) if facts is None else len(facts)
    facts = (c.get("facts", []) if facts is None else facts)[:limit]
    lines = []
    for f in facts:
        bits = [f.get("fact", "")]
        if f.get("when"):
            bits.append(f"when: {f['when']}")
        if f.get("where"):
            bits.append(f"where: {f['where']}")
        if f.get("who"):
            bits.append("who: " + ", ".join(f["who"]))
        v = "quote verified" if f.get("verified") else ("observed in picture" if f.get("kind") == "observation"
                                                       else "quote NOT found in file")
        lines.append(f"{f['id']} [{f.get('source', '?')}; {v}] " + " | ".join(bits))
    more = total - len(facts)
    return "\n".join(lines) + (f"\n(+{more} more facts not shown)" if more > 0 else "")


def _valid_ids(c: dict, ids) -> list:
    have = {f["id"] for f in c.get("facts", [])}
    return [i for i in (ids or []) if isinstance(i, str) and i in have]


def people(c: dict) -> list:
    seen: dict = {}
    for f in c.get("facts", []):
        for w in f.get("who") or []:
            k = w.strip().lower()
            if len(k) < 2:
                continue
            e = seen.setdefault(k, {"name": w.strip(), "facts": []})
            e["facts"].append(f["id"])
    return sorted(seen.values(), key=lambda e: -len(e["facts"]))[:60]


# ------------------------------------------------------------------ reading the evidence

def _extract(llm, model, text: str, source: str, part: str, start_id: int) -> list:
    raw = llm.generate(f"Source: {source} ({part})\n\nExcerpt:\n{text}", system=EXTRACT_SYSTEM, model=model,
                       temperature=0.1)
    out = []
    for f in (_json(raw).get("facts") or [])[:80]:
        if not isinstance(f, dict) or not str(f.get("fact", "")).strip():
            continue
        quote = str(f.get("quote", ""))[:400]
        out.append({"id": f"F{start_id + len(out)}", "fact": str(f["fact"]).strip()[:400],
                    "who": [str(w)[:60] for w in (f.get("who") or []) if str(w).strip()][:8] if isinstance(f.get("who"), list) else [],
                    "when": str(f.get("when") or "")[:80], "where": str(f.get("where") or "")[:120],
                    "kind": str(f.get("kind") or "detail")[:20], "quote": quote, "source": source, "part": part,
                    "verified": quote_found(quote, text)})
    return out


def _read_file(c: dict, f: dict, llm, model, say) -> list:
    from . import attachments
    path = files_dir(c["id"]) / f["name"]
    facts: list = []
    if f["kind"] == "image":
        meta = exif_of(path)
        flags = photo_flags(meta)
        say(f"examining {f['name']}")
        from .solvers.vision import VisionSolver
        vs = VisionSolver(llm)
        desc = vs.describe([{"kind": "image", "path": path, "name": f["name"]}], say, ask=PHOTO_ASK)
        f["photo"] = {"meta": meta, "flags": flags, "description": desc[:3000]}
        meta_text = "; ".join(f"{k}: {v}" for k, v in meta.items())
        for line in [f"File information: {meta_text}"] + flags:
            facts.append({"id": "", "fact": line[:400], "who": [], "when": meta.get("DateTimeOriginal", "") if line.startswith("File") else "",
                          "where": meta.get("GPS", "") if line.startswith("File") else "", "kind": "detail",
                          "quote": "", "source": f["name"], "part": "file data", "verified": True})
        got = _extract(llm, model, desc, f["name"], "what the picture shows", 0)
        for g in got:
            g.update(kind="observation", verified=False)
        facts += got
    elif f["kind"] == "document":
        text = ""
        try:
            text = attachments.text_of(path, limit=MAX_TEXT)
        except Exception as e:
            if "no selectable text" in str(e):
                pages = attachments.scanned_pages(path, max_pages=12)
                if pages:
                    from .solvers.vision import VisionSolver
                    vs = VisionSolver(llm)
                    for i, pg in enumerate(pages, 1):
                        say(f"reading scanned page {i} of {f['name']}")
                        text += f"\n[page {i}]\n" + vs.describe([{"kind": "image", "path": pg, "name": f"page {i}"}], say,
                                                                ask="Transcribe all the text on this page exactly.")
            else:
                f["error"] = str(e)[:200]
        parts = [text[i:i + CHUNK] for i in range(0, len(text), CHUNK - 400)] or []
        for i, chunk in enumerate(parts, 1):
            say(f"reading {f['name']}" + (f" (part {i} of {len(parts)})" if len(parts) > 1 else ""))
            facts += _extract(llm, model, chunk, f["name"], f"part {i}" if len(parts) > 1 else "text", 0)
    elif f["kind"] == "video":
        frames = attachments.video_frames(path, 6)
        if frames:
            from .solvers.vision import VisionSolver
            vs = VisionSolver(llm)
            desc = ""
            for i, fr in enumerate(frames, 1):
                say(f"watching {f['name']} (frame {i} of {len(frames)})")
                desc += f"\n[frame {i}] " + vs.describe([{"kind": "image", "path": fr, "name": f"frame {i}"}], say, ask=PHOTO_ASK)
            got = _extract(llm, model, desc, f["name"], "frames", 0)
            for g in got:
                g.update(kind="observation", verified=False)
            facts += got
    if f["kind"] in ("video", "audio"):  # what is said in a recording or video is evidence too
        from . import transcribe as tr
        try:
            say(f"listening to {f['name']}")
            t = tr.transcribe(path, say)
            text = tr.to_text(t["segments"])
            parts = [text[i:i + CHUNK] for i in range(0, len(text), CHUNK - 400)]
            for i, chunk in enumerate(parts, 1):
                say(f"reading what is said in {f['name']}" + (f" (part {i} of {len(parts)})" if len(parts) > 1 else ""))
                facts += _extract(llm, model, chunk, f["name"], "transcript" + (f" part {i}" if len(parts) > 1 else ""), 0)
        except Exception as e:
            if f["kind"] == "audio":
                f["error"] = f"couldn't transcribe it: {e}"[:200]
    elif f["kind"] not in ("image", "document"):
        f["error"] = "ORACLE can't read this kind of file yet"
    return facts


def analyse(cid: str, llm):
    """Read new evidence, then rebuild the findings (in the background)."""
    c = load(cid)
    if not c:
        raise ValueError("no such case")
    if busy(cid):
        raise ValueError("already working on this case")
    if not c["files"]:
        raise ValueError("add some evidence first")
    if llm is None or not llm.available():
        raise ValueError("the language model isn't running")
    _spawn(c["id"], _analyse, c["id"], llm)


def _spawn(cid, fn, *args):
    def run():
        try:
            fn(*args)
        except Exception as e:
            _update(cid, status="failed", message=f"Stopped: {e}"[:300])
    t = threading.Thread(target=run, daemon=True)
    _jobs[cid] = t
    t.start()


def _analyse(cid: str, llm):
    say = lambda m: _update(cid, message=m[:200])  # noqa: E731
    _update(cid, status="reading", message="choosing the model")
    model = model_for(llm, say)
    c = load(cid)
    todo = [f for f in c["files"] if not f.get("read")]
    for i, f in enumerate(todo, 1):
        _update(cid, step=i, total=len(todo))
        try:
            got = _read_file(c, f, llm, model, say)
        except Exception as e:
            got, f["error"] = [], str(e)[:200]
        with _lock:
            cur = load(cid)
            n = 1 + max([int(x["id"][1:]) for x in cur["facts"] if re.match(r"F\d+$", x["id"])] or [0])
            for j, x in enumerate(got):
                x["id"] = f"F{n + j}"
            cur["facts"] += got
            for g in cur["files"]:
                if g["name"] == f["name"]:
                    g.update(read=True, facts=len(got), **{k: f[k] for k in ("photo", "error") if k in f})
            _save(cur)
        c = load(cid)
    c = load(cid)
    if not c["facts"]:
        _update(cid, status="done", message="Nothing readable was found in the evidence.")
        return
    facts = c["facts"]
    byid = {f["id"]: f for f in facts}
    # 1. what code can do reliably: a properly sorted timeline, links between files, rule-based conflicts
    _update(cid, status="analysing", message="sorting the timeline and checking times and places", step=0, total=0)
    tl = cc.timeline(facts)
    links = cc.shared_identifiers(facts)
    candidates = cc.rule_conflicts(facts)
    # 2. focused comparison: a few related facts at a time, reasoning first
    grs = cc.groups(facts)
    for i, (title, fs) in enumerate(grs, 1):
        _update(cid, message=f"comparing {title}", step=i, total=len(grs))
        try:
            d = _json(_reason(llm, f"Case: {c['name']}\nGroup: {title}\n\nFacts:\n{record_block(c, facts=fs)}",
                              CONTRA_SYSTEM, model))
        except Exception:
            continue
        for x in d.get("contradictions") or []:
            if isinstance(x, dict) and x.get("issue"):
                ids = _valid_ids(c, x.get("facts"))
                if ids:
                    candidates.append({"facts": ids, "issue": str(x["issue"])[:400], "source": "model",
                                       "severity": x.get("severity") if x.get("severity") in ("high", "medium", "low") else "medium"})
    # 3. a critic re-checks every claimed contradiction against the quotes; the ones that don't hold are dropped
    co, seen = [], set()
    candidates = [x for x in candidates if not (frozenset(x["facts"]) in seen or seen.add(frozenset(x["facts"])))]
    for i, x in enumerate(candidates[:MAX_CRITIC], 1):
        _update(cid, message="double-checking each contradiction", step=i, total=min(len(candidates), MAX_CRITIC))
        cited = "\n".join(f"{fid} [{byid[fid].get('source')}] {byid[fid].get('fact')} | when: {byid[fid].get('when') or '?'}"
                          f" | where: {byid[fid].get('where') or '?'} | quote: “{byid[fid].get('quote') or ''}”"
                          for fid in x["facts"] if fid in byid)
        try:
            v = _json(_reason(llm, f"Claimed contradiction: {x['issue']}\n\nCited facts:\n{cited}", CRITIC_SYSTEM, model, 0.1))
        except Exception:
            v = {}
        if v.get("holds") is False:
            continue
        if v.get("holds") is True:
            x["checked"] = True
            if v.get("severity") in ("high", "medium", "low"):
                x["severity"] = v["severity"]
            if str(v.get("issue", "")).strip():
                x["issue"] = str(v["issue"])[:400]
        co.append(x)
    co.sort(key=lambda x: {"high": 0, "medium": 1, "low": 2}[x["severity"]])
    # 4. details and open questions over the whole record, with the code's findings in front of it
    _update(cid, message="looking for details that are easy to miss", step=0, total=0)
    known = "\n".join(f"- {e['kind']} {e['value']} appears in {', '.join(e['sources'])} ({', '.join(e['facts'][:6])})"
                      for e in links) or "- none"
    d = _json(_reason(llm, f"Case: {c['name']}\n\nEvidence record:\n{record_block(c)}\n\nFound by code — identifiers "
                           f"shared between files:\n{known}\nContradictions already found: {len(co)}", ANALYSE_SYSTEM, model))
    de = [{"detail": f"The same {e['kind']} ({e['value']}) appears in {len(e['sources'])} files: {', '.join(e['sources'])}.",
           "why": "A link between sources: check that it means what it seems to.", "facts": e["facts"][:12]} for e in links]
    de += [{"detail": str(x.get("detail", ""))[:300], "why": str(x.get("why", ""))[:300], "facts": _valid_ids(c, x.get("facts"))}
           for x in (d.get("details") or []) if isinstance(x, dict) and x.get("detail")]
    qs = [{"question": str(x.get("question", ""))[:300], "where": str(x.get("where", ""))[:200]}
          for x in (d.get("questions") or []) if isinstance(x, dict) and x.get("question")]
    undated = sum(1 for f in facts if f.get("when") and cc.parse_when(f["when"]) == (None, None))
    if undated:
        qs.append({"question": f"{undated} fact(s) have times ORACLE couldn't place on the timeline (e.g. 'that evening').",
                   "where": "Facts tab: look for the 'when' that isn't a date or clock time"})
    unverified = sum(1 for f in facts if not f.get("verified") and f.get("kind") != "observation")
    _update(cid, status="done", timeline=tl, contradictions=co, details=de, questions=qs, people=people(c),
            model=model, analysed=time.time(), step=0, total=0,
            message=f"Read {len(c['files'])} item(s): {len(facts)} facts, {len(co)} contradiction(s) after double-checking"
                    f" ({len(candidates) - len(co)} rejected)."
                    + (f" {unverified} fact(s) had quotes that couldn't be found in the file; treat those with care."
                       if unverified else ""))


# ------------------------------------------------------------------ theories and questions

def test_theory(cid: str, theory: str, llm):
    c = load(cid)
    theory = (theory or "").strip()[:600]
    if not c or not theory:
        raise ValueError("give a theory to test")
    if not c.get("facts"):
        raise ValueError("analyse the evidence first")
    if busy(cid):
        raise ValueError("already working on this case")
    _spawn(c["id"], _test, c["id"], theory, llm)


def _test(cid: str, theory: str, llm):
    _update(cid, status="testing", message=f"testing: {theory[:80]}")
    model = model_for(llm)
    c = load(cid)
    rel = cc.relevant(c["facts"], theory, limit=120)
    raw = _reason(llm, f"Evidence record (the facts that bear on the theory, {len(rel)} of {len(c['facts'])}):\n"
                       f"{record_block(c, facts=rel)}\n\nTheory to test: {theory}", THEORY_SYSTEM, model)
    d = _json(raw)
    pts = lambda k: [{"facts": _valid_ids(c, x.get("facts")), "why": str(x.get("why", ""))[:400]}  # noqa: E731
                     for x in (d.get(k) or []) if isinstance(x, dict) and x.get("why")]
    lst = lambda k: [str(x)[:300] for x in (d.get(k) or []) if str(x).strip()][:10]  # noqa: E731
    verdict = d.get("verdict") if d.get("verdict") in ("supported", "weak", "ruled out", "undetermined") else "undetermined"
    t = {"theory": theory, "verdict": verdict, "summary": str(d.get("summary", ""))[:800], "requires": lst("requires"),
         "for": pts("for"), "against": pts("against"), "missing": lst("missing"), "alternatives": lst("alternatives"),
         "when": time.time()}
    with _lock:
        cur = load(cid)
        cur["theories"] = [x for x in cur.get("theories", []) if x["theory"] != theory] + [t]
        cur.update(status="done", message=f"Theory tested: {verdict}.")
        _save(cur)


def suggest(cid: str, llm) -> list:
    c = load(cid)
    if not c or not c.get("facts"):
        raise ValueError("analyse the evidence first")
    raw = _reason(llm, f"Evidence record:\n{record_block(c)}", SUGGEST_SYSTEM, model_for(llm), 0.5)
    return [str(t)[:300] for t in (_json(raw).get("theories") or []) if str(t).strip()][:4]


def ask(cid: str, question: str, llm):
    c = load(cid)
    question = (question or "").strip()[:800]
    if not c or not question:
        raise ValueError("ask a question")
    if not c.get("facts"):
        raise ValueError("analyse the evidence first")
    if busy(cid):
        raise ValueError("already working on this case")

    def run():
        _update(cid, status="testing", message="thinking about your question")
        cur = load(cid)
        rel = cc.relevant(cur["facts"], question, limit=120)
        ans = _reason(llm, f"Evidence record (the facts that bear on the question, {len(rel)} of {len(cur['facts'])}):\n"
                           f"{record_block(cur, facts=rel)}\n\nQuestion: {question}", ASK_SYSTEM, model_for(llm))
        with _lock:
            cur = load(cid)
            cur["qa"] = (cur.get("qa", []) + [{"q": question, "a": ans.strip()[:6000], "when": time.time()}])[-30:]
            cur.update(status="done", message="Answered.")
            _save(cur)
    _spawn(c["id"], run)
