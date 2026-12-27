"""Collections: named folders you dump anything into, which ORACLE studies ahead of time and draws on when you
mention them.

  folder     data folder/collections/<Name>/ — drop documents, notes, lore, game data, spreadsheets, photos, in
             sub-folders too, from the window or straight into the folder. A collection's name and its other names
             ("Sarah", "my wife") are how a request calls on it.
  digest     in the background, whenever the folder changes, ORACLE:
               · indexes every document for search (rag: meaning + keywords);
               · reads all of them, section by section, and writes a brief: what it is, the key facts, the people,
                 places, factions and terms, the tone, recurring themes and ideas worth using;
               · looks at every picture with the vision model; when they show one person, it writes a likeness
                 (the features that stay the same from photo to photo) and, where this computer can train,
                 learns a small picture add-on of them (subjects.py), so pictures of them look like them.
  use        any request that names the collection gets its brief and the passages that bear on the request
             (chat, writing, songs, research); a picture request gets the likeness, the add-on and up to four
             face references.

A real person's likeness is never used for nude or sexual pictures, and the under-18 guard applies as everywhere.
Stored as <folder>/.oracle/meta.json (name, other names) and digest.json (what was learned).
"""

import hashlib
import json
import re
import shutil
import threading
import time
from pathlib import Path

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
MAX_FILE = 200 * 2**20
BRIEF_MAX = 7000
LIKENESS_MAX = 1500
_lock = threading.RLock()
_queue: list = []
_worker = {"thread": None}
_llm = {"llm": None}
_progress: dict = {}

BRIEF_QUESTION = ("Build a reference brief of everything in this collection so it can be drawn on later for any "
                  "request (ideas, writing, songs, streams, pictures, answers): what it is about, the key facts, every "
                  "named person, character, faction, place, item, weapon, enemy and term with what it is, numbers and "
                  "stats, events and history, the tone, voice and slang, running jokes, recurring themes, and "
                  "anything unusual or memorable.")
BRIEF_SYSTEM = """You write the reference brief for a collection of the user's material, from notes taken on all of it.
Markdown, in this order, leaving out any heading with nothing under it:
## What this is
## Key facts
## People, characters and factions
## Places, items and terms   (a glossary: **Name**: what it is)
## Tone, voice and style
## Themes, hooks and ideas worth using
Be dense and specific: names, numbers, quotes and details, not generalities. Only what the notes say; no introduction."""
LOOK_ASK = ("First line, one word: PERSON if exactly one person is the clear subject and their face is visible, GROUP "
            "if several people are, otherwise OTHER. Then, in 2-4 sentences, describe what is shown for an "
            "illustrator. For a person: apparent age range, face shape, eyes, eyebrows, nose, lips, skin tone, hair "
            "(colour, length, texture, style), build, and distinctive marks, then what they wear. Visual facts only.")
LIKENESS_SYSTEM = """These are descriptions of several photos of the same person. Write their likeness for a portrait
painter: the features that stay the same from photo to photo (apparent age range, face shape, eyes, eyebrows, nose,
lips, skin tone, hair colour, length and texture, build, distinctive marks), in 3-6 dense sentences. Where photos
disagree, give the most common. Leave out clothes, poses, expressions and settings. No introduction."""
VISUAL_SYSTEM = """These are descriptions of the pictures in a collection about one subject. Merge them into visual
reference notes for an illustrator: the recurring look, shapes, materials, colours, markings, gear, creatures and
settings, in 4-8 dense sentences. No introduction."""


# ---------------------------------------------------------------- folders and settings

def root() -> Path:
    from .setup import data_dir
    d = data_dir() / "collections"
    d.mkdir(parents=True, exist_ok=True)
    return d


def safe_name(name: str) -> str:
    n = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", str(name or "")).strip(" .")
    return re.sub(r"\s+", " ", n)[:60]


def cid_of(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", safe_name(name).lower()).strip("-")[:60]


def folder(cid: str) -> Path | None:
    cid = cid_of(cid)
    if not cid:
        return None
    for d in root().iterdir():
        if d.is_dir() and not d.name.startswith(".") and cid_of(d.name) == cid:
            return d
    return None


def _meta_dir(d: Path) -> Path:
    m = d / ".oracle"
    m.mkdir(exist_ok=True)
    return m


def _read(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write(p: Path, data: dict):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(p)


def meta(d: Path) -> dict:
    m = _read(_meta_dir(d) / "meta.json")
    return {"name": m.get("name") or d.name, "aliases": [a for a in m.get("aliases") or [] if isinstance(a, str)],
            "created": m.get("created") or d.stat().st_mtime}


def digest(d: Path) -> dict:
    return _read(_meta_dir(d) / "digest.json")


def _set_digest(d: Path, **kw) -> dict:
    with _lock:
        g = digest(d)
        g.update(kw)
        _write(_meta_dir(d) / "digest.json", g)
        return g


def create(name: str, aliases=None) -> dict:
    n = safe_name(name)
    if not cid_of(n):
        raise ValueError("give the collection a name")
    if folder(n):
        raise ValueError(f"there's already a collection called {n}")
    d = root() / n
    d.mkdir(parents=True)
    _write(_meta_dir(d) / "meta.json", {"name": n, "aliases": _clean_aliases(aliases, n), "created": time.time()})
    return summary(d)


def _clean_aliases(aliases, name: str) -> list:
    if isinstance(aliases, str):
        aliases = re.split(r"[,;\n]", aliases)
    out = []
    for a in aliases or []:
        a = re.sub(r"\s+", " ", str(a)).strip(" .,'\"")[:60]
        if len(a) >= 2 and a.lower() != name.lower() and a.lower() not in [x.lower() for x in out]:
            out.append(a)
    return out[:12]


def update(cid: str, name: str | None = None, aliases=None) -> dict:
    d = folder(cid)
    if not d:
        raise ValueError("no such collection")
    m = meta(d)
    if name is not None and safe_name(name) and safe_name(name) != m["name"]:
        n = safe_name(name)
        other = folder(n)
        if other and other != d:
            raise ValueError(f"there's already a collection called {n}")
        new = root() / n
        if new != d:
            d.rename(new)
            d = new
        m["name"] = n
    if aliases is not None:
        m["aliases"] = _clean_aliases(aliases, m["name"])
    _write(_meta_dir(d) / "meta.json", m)
    return summary(d)


def delete(cid: str) -> bool:
    d = folder(cid)
    if not d:
        return False
    g = digest(d)
    if g.get("subject"):
        try:
            from . import subjects
            subjects.forget(g["subject"])
        except Exception:
            pass
    shutil.rmtree(d, ignore_errors=True)
    return True


def files(d: Path) -> dict:
    """{'documents': [...], 'pictures': [...], 'other': [...]} of a collection folder (paths)."""
    from . import attachments as att
    out = {"documents": [], "pictures": [], "other": []}
    for p in sorted(d.rglob("*")):
        rel = p.relative_to(d).parts
        if not p.is_file() or any(x.startswith(".") for x in rel):
            continue
        if p.name.endswith(".vision.jpg"):  # an older ORACLE's copy for the vision model, not the user's file
            try:
                p.unlink()
            except OSError:
                pass
            continue
        try:
            if p.stat().st_size > MAX_FILE:
                out["other"].append(p)
                continue
        except OSError:
            continue
        if p.suffix.lower() in IMG_EXT:
            out["pictures"].append(p)
        elif att.kind_of(p.name) == "document" or (att.kind_of(p.name) == "other" and att.looks_like_text(p)):
            out["documents"].append(p)
        else:
            out["other"].append(p)
    return out


def add_files(cid: str, paths: list) -> dict:
    """Copy uploaded files into a collection (kept under their own names)."""
    d = folder(cid)
    if not d:
        raise ValueError("no such collection")
    have = {hashlib.sha1(p.read_bytes()).hexdigest() for p in d.rglob("*")
            if p.is_file() and not any(x.startswith(".") for x in p.relative_to(d).parts)
            and not p.name.endswith(".vision.jpg") and p.stat().st_size < 50 * 2**20}
    added = 0
    for src in paths:
        src = Path(src)
        if not src.is_file():
            continue
        h = hashlib.sha1(src.read_bytes()).hexdigest()
        if h in have:
            continue
        have.add(h)
        name = src.name
        dest, n = d / name, 1
        while dest.exists():
            n += 1
            dest = d / f"{Path(name).stem} ({n}){Path(name).suffix}"
        shutil.copy(src, dest)
        added += 1
    if added:
        digest_soon(cid_of(d.name))
    return dict(summary(d), added=added)


def remove_file(cid: str, rel: str) -> dict:
    d = folder(cid)
    if not d:
        raise ValueError("no such collection")
    p = (d / rel).resolve()
    if d.resolve() not in p.parents or ".oracle" in p.parts or not p.is_file():
        raise ValueError("no such file")
    p.unlink()
    digest_soon(cid_of(d.name))
    return summary(d)


def file_path(cid: str, rel: str) -> Path | None:
    d = folder(cid)
    if not d:
        return None
    p = (d / rel).resolve()
    return p if d.resolve() in p.parents and ".oracle" not in p.parts and p.is_file() else None


def _signature(fs: dict) -> str:
    h = hashlib.sha1()
    for k in ("documents", "pictures"):
        for p in fs[k]:
            st = p.stat()
            h.update(f"{k}|{p.name}|{st.st_size}|{int(st.st_mtime)}\n".encode())
    return h.hexdigest()


def summary(d: Path) -> dict:
    m, g, fs = meta(d), digest(d), files(d)
    cid = cid_of(d.name)
    person = bool(g.get("likeness"))
    sub = None
    if g.get("subject"):
        try:
            from . import subjects
            s = subjects.load(g["subject"])
            if s:
                sub = {"status": s.get("status"), "message": s.get("message", ""), "error": s.get("error", ""),
                       "step": s.get("step", 0), "total": s.get("total", 0)}
                if sub["status"] in ("collecting", "training") and not subjects.busy(g["subject"]):
                    sub.update(status="failed", error="it was interrupted (ORACLE was closed while it learned)")
        except Exception:
            pass
    stale = g.get("sig") != _signature(fs)
    return {"id": cid, "name": m["name"], "aliases": m["aliases"], "folder": str(d),
            "documents": len(fs["documents"]), "pictures": len(fs["pictures"]), "unread": len(fs["other"]),
            "files": [str(p.relative_to(d)).replace("\\", "/") for p in (fs["pictures"] + fs["documents"])][:400],
            "brief": g.get("brief", ""), "likeness": g.get("likeness", ""), "visual": g.get("visual", ""),
            "person": person, "faces": len(g.get("faces") or []), "subject": sub,
            "status": "working" if cid in _progress else "queued" if stale and _queue_has(cid) else
                      g["status"] if g.get("status") in ("waiting", "failed") else "stale" if stale else
                      (g.get("status") or "ready"),
            "message": _progress.get(cid) or g.get("message", ""), "updated": g.get("updated")}


def _queue_has(cid: str) -> bool:
    return cid in _queue


def listing() -> list:
    out = []
    for d in sorted(root().iterdir(), key=lambda x: x.name.lower()):
        if d.is_dir() and not d.name.startswith("."):
            try:
                out.append(summary(d))
            except Exception:
                pass
    return out


# ---------------------------------------------------------------- the background digest

def attach(llm):
    """The language model the digest uses (the server's)."""
    _llm["llm"] = llm


def digest_soon(cid: str | None = None):
    """Study a collection (or every one that changed) in the background."""
    with _lock:
        ids = [cid] if cid else [cid_of(d.name) for d in root().iterdir() if d.is_dir() and not d.name.startswith(".")]
        for i in ids:
            if i and i not in _queue:
                _queue.append(i)
        t = _worker["thread"]
        if not (t and t.is_alive()):
            t = threading.Thread(target=_work, daemon=True, name="oracle-collections")
            _worker["thread"] = t
            t.start()


def rescan_changed():
    """Queue every collection whose files changed since it was last studied (and that isn't known to fail)."""
    for d in root().iterdir():
        if not d.is_dir() or d.name.startswith("."):
            continue
        g, sig = digest(d), _signature(files(d))
        if g.get("sig") != sig and g.get("failed_sig") != sig:
            digest_soon(cid_of(d.name))


def _work():
    while True:
        with _lock:
            if not _queue:
                return
            cid = _queue.pop(0)
        d = folder(cid)
        if not d:
            continue
        try:
            _progress[cid] = "starting"
            study(d)
        except Exception as e:
            _set_digest(d, status="failed", message=str(e)[:300], failed_sig=_signature(files(d)))
        finally:
            _progress.pop(cid, None)


def study(d: Path, llm=None, force: bool = False):
    """Bring a collection's digest up to date (runs in the background worker)."""
    try:
        return _study(d, llm, force)
    finally:
        _progress.pop(cid_of(d.name), None)


def _study(d: Path, llm=None, force: bool = False):
    cid = cid_of(d.name)
    say = lambda m: _progress.__setitem__(cid, str(m)[:200])
    llm = llm or _llm["llm"]
    fs = files(d)
    sig = _signature(fs)
    g = digest(d)
    if g.get("sig") == sig and not force and g.get("status") == "ready":
        return g
    name = meta(d)["name"]
    usable = llm is not None and getattr(llm, "available", lambda: False)()
    from . import attachments as att, rag
    # 1. index the documents (search works even without a language model)
    indexes = []
    for i, p in enumerate(fs["documents"], 1):
        say(f"indexing document {i} of {len(fs['documents'])}")
        label = f"{name}/{p.relative_to(d)}"
        try:
            ix = rag.cached(p, label) or rag.index(p, label, att.text_of)
            if ix and ix.get("chunks"):
                indexes.append(ix)
        except Exception:
            pass
    if not usable:
        _set_digest(d, status="waiting", message="indexed for search; the brief and the pictures are studied once "
                                                 "the language model is running")
        return digest(d)
    doc_sig = hashlib.sha1("|".join(ix.get("key", ix["name"]) + str(len(ix["chunks"])) for ix in indexes).encode()
                           ).hexdigest()
    # 2. the brief, from all of it
    brief = g.get("brief", "") if g.get("doc_sig") == doc_sig else ""
    if indexes and not brief:
        say("reading everything to write the brief")
        notes, _ = rag.overview(indexes, BRIEF_QUESTION, llm, 12000, progress=say)
        say("writing the brief")
        brief = llm.generate(f"Collection: {name}\n\nNotes on all of it:\n\n{notes[:30000]}", system=BRIEF_SYSTEM,
                             temperature=0.2).strip()[:BRIEF_MAX]
    if not indexes:
        brief = ""
    _set_digest(d, brief=brief, doc_sig=doc_sig)
    # 3. the pictures
    caps = dict(g.get("captions") or {})
    keys = {str(p.relative_to(d)): p for p in fs["pictures"]}
    caps = {k: v for k, v in caps.items() if k in keys}
    todo = [k for k in keys if k not in caps]
    if todo:
        from .solvers.vision import VisionSolver
        v = VisionSolver(llm)
        for i, k in enumerate(todo, 1):
            say(f"looking at picture {i} of {len(todo)}")
            try:
                txt = v.describe([{"kind": "image", "path": keys[k], "name": keys[k].name}], None, ask=LOOK_ASK).strip()
            except Exception:
                txt = ""
            if txt:
                first, _, rest = txt.partition("\n")
                tag = re.sub(r"[^A-Z]", "", first.upper())[:6]
                caps[k] = {"kind": "person" if tag.startswith("PERSON") else "group" if tag.startswith("GROUP")
                           else "other", "text": (rest.strip() or first)[:900]}
            if i % 5 == 0:
                _set_digest(d, captions=caps)
        _set_digest(d, captions=caps)
    solo = [k for k, c in caps.items() if c.get("kind") == "person"]
    pic_sig = hashlib.sha1("|".join(sorted(caps)).encode()).hexdigest()
    likeness, visual = (g.get("likeness", ""), g.get("visual", "")) if g.get("pic_sig") == pic_sig else ("", "")
    person = len(solo) >= 2 and len(solo) >= 0.5 * max(1, len(caps))
    if person and not likeness:
        say("working out what they look like")
        likeness = llm.generate(f"Person: {name}\n\n" + "\n".join(f"Photo {i}: {caps[k]['text']}" for i, k in
                                                                    enumerate(solo[:24], 1)),
                                system=LIKENESS_SYSTEM, temperature=0.2).strip()[:LIKENESS_MAX]
    if not person:
        likeness = ""
    if caps and not person and not visual:
        say("combining what the pictures show")
        visual = llm.generate(f"Subject: {name}\n\n" + "\n".join(f"Picture {i}: {c['text']}" for i, c in
                                                                 enumerate(list(caps.values())[:30], 1)),
                              system=VISUAL_SYSTEM, temperature=0.2).strip()[:LIKENESS_MAX]
    if not caps:
        visual = ""
    faces = sorted(solo, key=lambda k: -keys[k].stat().st_size)[:4] if person else []
    _set_digest(d, likeness=likeness, visual=visual, faces=faces, pic_sig=pic_sig)
    # 4. a picture add-on of the person, where this computer can train one
    sub_note = ""
    if person and len(solo) >= 4:
        sub_note = _learn_subject(d, name, [keys[k] for k in solo], llm, say)
    msg = ", ".join(x for x in (
        f"{len(indexes)} document{'s' if len(indexes) != 1 else ''} read" if indexes else "",
        f"{len(caps)} picture{'s' if len(caps) != 1 else ''} studied" if caps else "",
        "likeness written" if likeness else "", sub_note) if x)
    return _set_digest(d, sig=sig, status="ready", message=msg or "empty: add files", updated=time.time())


def _learn_subject(d: Path, name: str, pics: list, llm, say) -> str:
    from . import subjects, taste_train, imagemodels
    g = digest(d)
    sid = g.get("subject") or subjects.slug("col-" + cid_of(d.name))
    arch = subjects.train_arch(imagemodels.get(None))
    cap = taste_train.capacity(arch)
    if not cap["ok"]:
        _set_digest(d, subject_note=cap["reason"])
        return "no picture add-on (" + cap["reason"] + "); face references are used instead"
    trained = set(g.get("subject_pics") or [])
    new = [p for p in pics if str(p.relative_to(d)) not in trained]
    if subjects.busy(sid):
        return "picture add-on learning"
    if not new and (subjects.load(sid) or {}).get("status") == "done":
        return "picture add-on learned"
    # otherwise (new pictures, or it failed or was interrupted last time) it learns again
    try:
        say("preparing the picture add-on")
        if not subjects.load(sid):
            subjects._set(sid, id=sid, name=name, status="ready", message="from the collection " + name)
        try:
            subjects.add_pictures(sid, new)
        except ValueError:
            pass  # all already there
        subjects.start(sid, llm, web=False, arch=arch)
        _set_digest(d, subject=sid, subject_pics=sorted(trained | {str(p.relative_to(d)) for p in pics}))
        return "learning a picture add-on in the background"
    except Exception as e:
        return f"couldn't learn a picture add-on ({str(e)[:120]})"


# ---------------------------------------------------------------- using them

def _variants(n: str) -> list:
    n = n.strip().lower()
    out = {n}
    base = re.sub(r"\s+\d+$", "", n)
    if len(base) > 3:
        out.add(base)
    if n.startswith("the ") and len(n) > 6:
        out.add(n[4:])
    return [x for x in out if len(x) >= 2]


def named(name: str, aliases: list, text: str) -> bool:
    t = (text or "").lower()
    for n in [name] + list(aliases or []):
        for v in _variants(n):
            if re.search(r"(?<![\w])" + re.escape(v) + r"(?:'?s|es)?(?![\w])", t):
                return True
    return False


def matching(question: str) -> list:
    """Collections the request names: [(folder, meta, digest)]."""
    out = []
    if not (question or "").strip():
        return out
    for d in sorted(root().iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        m = meta(d)
        if named(m["name"], m["aliases"], question):
            out.append((d, m, digest(d)))
    return out


def context(question: str, budget: int = 9000) -> tuple:
    """(background text, sources, trace note) from the collections the request names, or ("", [], None)."""
    hits = matching(question)
    if not hits:
        return "", [], None
    from . import rag
    parts, srcs, used = [], [], 0
    per = max(2500, budget // len(hits))
    for d, m, g in hits:
        names = m["name"] + (f" (also called {', '.join(m['aliases'])})" if m["aliases"] else "")
        block = [f"### Collection: {names}"]
        if g.get("likeness"):
            block.append(f"What {m['name']} looks like (from their photos):\n{g['likeness']}")
        if g.get("visual"):
            block.append(f"What the pictures show:\n{g['visual']}")
        if g.get("brief"):
            block.append(g["brief"][: per * 2 // 3])
        room = per - sum(len(b) for b in block)
        fs = files(d)
        indexes = [ix for p in fs["documents"] if (ix := rag.cached(p, f"{m['name']}/{p.relative_to(d)}"))
                   and ix.get("chunks")]
        if indexes and room > 600:
            found = rag.hits(indexes, question, force=True, limit=10)
            got = []
            for _, i, j in found:
                c = indexes[i]["chunks"][j]
                if len(c["text"]) > room:
                    continue
                room -= len(c["text"])
                n = len(srcs) + 1
                srcs.append({"n": f"C{n}", "title": indexes[i]["name"] + (f" ({c['where']})" if c.get("where") else ""),
                             "kind": "collection"})
                got.append(f"[C{n}] {indexes[i]['name']}:\n{c['text']}")
            if got:
                block.append("Passages that bear on the request:\n\n" + "\n\n".join(got))
        if len(block) > 1:
            parts.append("\n\n".join(block))
            used += 1
    if not parts:
        return "", [], None
    note = "Drew on your collection" + ("s " if used > 1 else " ") + ", ".join(f"“{m['name']}”" for _, m, _ in hits)
    if not any(g.get("sig") for _, _, g in hits):
        note += " (still being studied: only what's ready so far)"
    return "\n\n".join(parts), srcs, note


def with_context(question: str, budget: int = 9000) -> tuple:
    """The request with the named collections' background appended, plus (sources, note)."""
    text, srcs, note = context(question, budget)
    if not text:
        return question, [], None
    return (question + "\n\n(Background from the user's own collections. Use it: it is what they mean by these "
                       "names, and their material comes before general knowledge. Cite passages as [C1], [C2]… "
                       "when you use them.\n\n" + text + ")"), srcs, note


# A real person's likeness is kept out of nude and sexual pictures only: "sexy", "lingerie", "swimsuit" etc. are fine.
_NUDE_SEX = re.compile(r"\b(nsfw|nude|nudes|nudity|naked|topless|bottomless|undress(?:ed|ing)?|unclothed|explicit|"
                       r"sex|sexual|sexually|intercourse|porn|porno|pornographic|hentai|erotic|lewd|xxx|nipples?|"
                       r"genitals?|penis|vagina|pussy|orgasm|masturbat\w*|blowjob|cum|bare\s+(?:breasts?|chest))\b", re.I)
NO_NUDE = "nude, naked, nipples, genitals, sex"


def real_people(question: str) -> list:
    """Names of the real people (collections with a learned likeness) that the request names."""
    try:
        return [m["name"] for d, m, g in matching(question) if g.get("likeness")]
    except Exception:
        return []


def for_picture(question: str, model: dict) -> dict:
    """What a picture request gets from the collections it names:
    {'notes': text for the prompt writer, 'loras': [...], 'faces': [paths], 'said': [status lines], 'trigger': str}."""
    from . import adult
    out = {"notes": "", "loras": [], "faces": [], "said": [], "triggers": [], "blocked": [], "negative": ""}
    hits = matching(question)
    if not hits:
        return out
    explicit = bool(_NUDE_SEX.search(adult._NEGATED.sub(" ", question or "")))
    notes = []
    for d, m, g in hits:
        if g.get("likeness"):
            if explicit:
                out["said"].append(f"not using {m['name']}'s likeness: ORACLE doesn't put a real person into "
                                   "nude or sexual pictures")
                out["blocked"].append(m["name"].lower())
                continue
            notes.append(f"{m['name']} is a real person; paint them exactly as they look: {g['likeness']}. "
                         f"Keep {m['name']} clothed: no nudity.")
            out["negative"] = NO_NUDE
            out["said"].append(f"using what I learned about {m['name']}")
            out["faces"] += [str(d / f) for f in g.get("faces") or [] if (d / f).exists()]
            if g.get("subject"):
                try:
                    from . import imagemodels, subjects
                    s = subjects.load(g["subject"])
                    lo = subjects.loras(s or {}).get(model.get("arch"))
                    if lo and (imagemodels.loras_dir() / lo["file"]).exists():
                        out["loras"].append({"id": lo["id"], "name": f"Subject: {m['name']}",
                                             "weight": lo.get("weight", 0.9)})
                        out["triggers"].append(f"{lo['trigger']} {s['name']}")
                except Exception:
                    pass
        else:
            bits = [x for x in (g.get("visual", ""), (g.get("brief") or "")[:1800]) if x]
            if bits:
                notes.append(f"About “{m['name']}” (the user's own collection):\n" + "\n".join(bits))
                out["said"].append(f"using your collection “{m['name']}”")
    out["notes"] = "\n\n".join(notes)
    out["faces"] = out["faces"][:4]
    return out
