"""Retrieval-augmented generation: answering from documents far bigger than the model's memory.

  index     each document is split into overlapping passages (~1,200 characters, tagged with their page,
            slide or sheet) and each passage is embedded by a small local embedding model
            (nomic-embed-text through Ollama, ~270 MB, downloaded on first use). The index is saved on
            disk, keyed by the file's contents, so a book is read and embedded once.
  retrieve  for a question, passages are scored two ways, by meaning (embeddings) and by keywords (BM25),
            and the scores are blended. The best passages, a little of their surroundings, and the opening
            of each document fill the room the model has, in document order, each marked with its source
            so the answer can cite it. Without the embedding model, keywords alone are used.
  overview  questions about a whole document ("summarise this book", "list every…") can't be answered
            from a few passages: the document is read in sections that fit the model, each section is
            boiled down with the question in mind, and the answer is written from those notes (map-reduce).
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import struct
import urllib.request
from pathlib import Path

from . import setup

EMBED_MODEL = "nomic-embed-text"
CHUNK = 1200
OVERLAP = 200
_STOP = set("""a an and are as at be but by can could did do does for from had has have how i if in into is it its
me my no not of on or our out so than that the their them then there these they this to up us was we were what when
where which who why will with would you your about tell say says please summarise summarize document file pdf""".split())
_OVERVIEW = re.compile(r"\b(summari[sz]e|summary|overview|tl;?dr|gist|main (points|ideas|themes|arguments)|key "
                       r"(points|takeaways|findings|themes)|outline|whole (book|document|file|thing)|entire|every|all "
                       r"(the|of the) (chapters|sections|mentions|names|dates|characters|people|places)|list (all|every)|"
                       r"table of contents|chapter by chapter|what is (this|it) about|themes)\b", re.I)


def wants_overview(question: str) -> bool:
    return bool(_OVERVIEW.search(question or ""))


def _store() -> Path:
    d = setup.data_dir() / "rag"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _key(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- splitting

_MARK = re.compile(r"^\[(page|slide|sheet:?) ?([^\]]*)\]", re.M)


def chunk(text: str, size: int = CHUNK, overlap: int = OVERLAP) -> list:
    """Overlapping passages that break at paragraph/sentence ends, each tagged with the page/slide/sheet it's on."""
    marks = [(m.start(), f"{m.group(1).rstrip(':')} {m.group(2).strip()}".strip()) for m in _MARK.finditer(text)]
    out, i, n = [], 0, len(text)
    while i < n:
        end = min(n, i + size)
        if end < n:
            window = text[i + size // 2:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if cut > 0:
                end = i + size // 2 + cut + 1
        piece = text[i:end].strip()
        if piece:
            where = ""
            for pos, label in marks:
                if pos <= i + len(piece) // 3:
                    where = label
                else:
                    break
            out.append({"text": piece, "where": where, "pos": i})
        if end >= n:
            break
        i = max(end - overlap, i + 1)
    return out


# ---------------------------------------------------------------- embeddings

def _embed(texts: list, prefix: str, progress=None) -> list | None:
    """Vectors from Ollama's embedding endpoint, or None when the embedding model can't be used."""
    if not texts:
        return []
    try:
        if not setup.has_model(EMBED_MODEL):
            setup._say(progress, "fetching the document search model (one time, ~270 MB)")
            setup.pull_model(EMBED_MODEL, progress)
    except Exception:
        return None
    out = []
    try:
        for b in range(0, len(texts), 32):
            from . import jobs
            jobs.check()
            batch = [prefix + t[:4000] for t in texts[b:b + 32]]
            req = urllib.request.Request(setup.host() + "/api/embed",
                                         json.dumps({"model": EMBED_MODEL, "input": batch}).encode(),
                                         {"Content-Type": "application/json"})
            vecs = json.loads(urllib.request.urlopen(req, timeout=300).read()).get("embeddings") or []
            if len(vecs) != len(batch):
                return None
            out += [_unit(v) for v in vecs]
            if len(texts) > 64:
                setup._say(progress, f"indexing the documents: {min(len(texts), b + 32)} of {len(texts)} passages")
    except Exception as e:
        if e.__class__.__name__ == "Cancelled":
            raise
        return None
    return out


def _unit(v: list) -> list:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _pack(vecs: list) -> str:
    return base64.b64encode(b"".join(struct.pack(f"{len(v)}f", *v) for v in vecs)).decode() if vecs else ""


def _unpack(data: str, dim: int) -> list:
    raw = base64.b64decode(data)
    n = len(raw) // 4
    flat = struct.unpack(f"{n}f", raw)
    return [list(flat[i:i + dim]) for i in range(0, n, dim)]


# ---------------------------------------------------------------- the index

def index(path: Path, name: str, text_of, progress=None) -> dict:
    """{name, chunks, vectors|None}: built once per file contents and kept on disk."""
    key = _key(path)
    f = _store() / f"{key}.json"
    if f.exists():
        try:
            d = json.loads(f.read_text())
            vecs = _unpack(d["vectors"], d["dim"]) if d.get("vectors") else None
            if vecs is None and d.get("embed_failed") is not True:
                raise ValueError("no vectors yet")
            return {"name": name, "chunks": d["chunks"], "vectors": vecs}
        except Exception:
            pass
    setup._say(progress, f"reading {name}")
    text = text_of(path, limit=50_000_000)
    chunks = chunk(text)
    if len(chunks) > 8:
        setup._say(progress, f"indexing {name} ({len(chunks):,} passages)")
    vecs = _embed([c["text"] for c in chunks], "search_document: ", progress) if len(chunks) > 3 else None
    d = {"chunks": chunks, "model": EMBED_MODEL, "dim": len(vecs[0]) if vecs else 0, "vectors": _pack(vecs or []),
         "embed_failed": vecs is None}
    try:
        f.write_text(json.dumps(d))
    except OSError:
        pass
    return {"name": name, "chunks": chunks, "vectors": vecs}


def cached(path: Path, name: str) -> dict | None:
    """The saved index of this file, if it has been built (never builds one)."""
    try:
        d = json.loads((_store() / f"{_key(path)}.json").read_text())
        vecs = _unpack(d["vectors"], d["dim"]) if d.get("vectors") else None
        return {"name": name, "chunks": d["chunks"], "vectors": vecs}
    except Exception:
        return None


def _dots(qv: list, vecs: list) -> list:
    try:
        import numpy as np
        return (np.asarray(vecs, dtype=np.float32) @ np.asarray(qv, dtype=np.float32)).tolist()
    except ImportError:
        return [sum(a * b for a, b in zip(qv, v)) for v in vecs]


def hits(indexes: list, question: str, force: bool = False, limit: int = 12) -> list:
    """Passages from many sources that clearly bear on the question: [(score, index_no, chunk_no)], best first.
    Without force, weak matches are dropped (an unrelated library shouldn't pad every answer)."""
    pool = [(i, j) for i, ix in enumerate(indexes) for j in range(len(ix["chunks"]))]
    if not pool:
        return []
    terms = _terms(question)
    kw = _bm25(terms, [indexes[i]["chunks"][j]["text"] for i, j in pool])
    sem = [None] * len(pool)
    q = _embed([question], "search_query: ") if any(ix.get("vectors") for ix in indexes) else None
    if q:
        k = 0
        for i, ix in enumerate(indexes):
            n = len(ix["chunks"])
            if ix.get("vectors") and len(ix["vectors"]) == n:
                sem[k:k + n] = _dots(q[0], ix["vectors"])
            k += n
    qset = set(terms)
    out = []
    for n, (i, j) in enumerate(pool):
        s, b = sem[n], kw[n]
        have = set(_terms(indexes[i]["chunks"][j]["text"])) & qset
        cover = len(have) / max(1, len(qset))  # share of the question's key words the passage contains
        strong = (s is not None and s >= 0.62) or (len(have) >= 2 and cover >= 0.5) or \
            (s is not None and s >= 0.55 and cover >= 0.34)
        weak = (s is not None and s >= 0.45) or b > 0
        if strong or (force and weak):
            out.append(((s or 0) + b / 12, i, j))
    out.sort(key=lambda x: -x[0])
    return out[:limit]


def _terms(s: str) -> list:
    return [w for w in re.findall(r"[a-z0-9][a-z0-9'-]{1,}", s.lower()) if w not in _STOP]


def _bm25(query_terms: list, docs: list) -> list:
    """BM25 scores of each passage for the query terms."""
    if not query_terms:
        return [0.0] * len(docs)
    toks = [_terms(d) for d in docs]
    N = len(docs)
    avg = sum(len(t) for t in toks) / max(1, N)
    df = {q: sum(1 for t in toks if q in t) for q in set(query_terms)}
    scores = []
    for t in toks:
        tf = {}
        for w in t:
            if w in df:
                tf[w] = tf.get(w, 0) + 1
        s = 0.0
        for q in set(query_terms):
            if q in tf:
                idf = math.log(1 + (N - df[q] + 0.5) / (df[q] + 0.5))
                s += idf * tf[q] * 2.2 / (tf[q] + 1.2 * (0.25 + 0.75 * len(t) / max(1, avg)))
        scores.append(s)
    return scores


def _norm(xs: list) -> list:
    if not xs:
        return xs
    lo, hi = min(xs), max(xs)
    return [0.0] * len(xs) if hi - lo < 1e-9 else [(x - lo) / (hi - lo) for x in xs]


def retrieve(indexes: list, question: str, budget: int, progress=None) -> tuple:
    """The best passages from all the documents for `question`, within `budget` characters.
    Returns (text block with sources marked, notes)."""
    pool = [(i, j, c) for i, ix in enumerate(indexes) for j, c in enumerate(ix["chunks"])]
    if not pool:
        return "", []
    kw = _norm(_bm25(_terms(question), [c["text"] for _, _, c in pool]))
    sem = None
    if all(ix.get("vectors") for ix in indexes):
        q = _embed([question], "search_query: ")
        if q:
            qv = q[0]
            sem = _norm([x for ix in indexes for x in _dots(qv, ix["vectors"])])
    score = [0.65 * s + 0.35 * k for s, k in zip(sem, kw)] if sem else kw
    order = sorted(range(len(pool)), key=lambda n: -score[n])
    chosen, size = set(), 0
    for i, ix in enumerate(indexes):  # every document's opening: what it is, who wrote it, its contents page
        n = next(k for k, (a, b, _) in enumerate(pool) if a == i and b == 0)
        chosen.add(n)
        size += len(pool[n][2]["text"])
    for n in order:
        if size >= budget:
            break
        if score[n] <= 0 and n not in chosen:
            break
        for m in (n, n + 1):  # the passage, then what follows it (answers often continue)
            if 0 <= m < len(pool) and m not in chosen and pool[m][0] == pool[n][0]:
                L = len(pool[m][2]["text"])
                if size + L > budget:
                    continue
                chosen.add(m)
                size += L
    parts, last = [], None
    for n in sorted(chosen):
        i, j, c = pool[n]
        if last is None or last[0] != i or last[1] != j - 1:
            parts.append(f"\n--- {indexes[i]['name']}" + (f", {c['where']}" if c["where"] else "") + " ---")
        parts.append(c["text"])
        last = (i, j)
    total = sum(len(ix["chunks"]) for ix in indexes)
    how = "by meaning and keywords" if sem else "by keywords"
    return "\n".join(parts).strip(), [f"Searched {total:,} passages {how}; used the {len(chosen)} most relevant."]


def overview(indexes: list, question: str, llm, room: int, progress=None, model=None) -> tuple:
    """Map-reduce over whole documents: notes on each section that fits the model, then those notes.
    Returns (notes text for the final answer, trace notes)."""
    say = progress or (lambda m: None)
    sections = []
    for ix in indexes:
        cur, start = "", None
        for c in ix["chunks"]:
            if len(cur) + len(c["text"]) > room and cur:
                sections.append((ix["name"], start, cur))
                cur, start = "", None
            cur += c["text"][OVERLAP if cur else 0:] + "\n"
            start = start or c["where"]
        if cur:
            sections.append((ix["name"], start, cur))
    if len(sections) > 60:  # keep it to a sensible number of passes on very large inputs
        k = math.ceil(len(sections) / 60)
        sections = [(s[0][0], s[0][1], "\n".join(x[2] for x in s)[:room]) for s in
                    (sections[i:i + k] for i in range(0, len(sections), k))]
    notes = []
    for n, (name, where, text) in enumerate(sections, 1):
        from . import jobs
        jobs.check()
        say(f"reading section {n} of {len(sections)}")
        got = llm.generate(f"Question about the whole document: {question}\n\nSection {n} of {len(sections)} of "
                           f"{name}" + (f" (from {where})" if where else "") + f":\n\n{text}",
                           system="Take notes on this section for answering the question about the whole document: "
                                  "every relevant fact, name, number, event and argument, briefly, in order. Mention "
                                  "the page/section when shown. No introduction.", temperature=0.1, model=model)
        notes.append(f"[{name}, section {n}" + (f", {where}" if where else "") + f"]\n{got.strip()}")
    joined = "\n\n".join(notes)
    while len(joined) > room and len(notes) > 1:  # too many notes for one answer: combine them in rounds
        say("combining the notes")
        groups, cur = [], []
        for x in notes:
            if cur and sum(len(y) for y in cur) + len(x) > room:
                groups.append(cur)
                cur = []
            cur.append(x)
        groups.append(cur)
        if len(groups) == len(notes):  # each note alone is too big: cut them
            notes = [x[: room // len(notes)] for x in notes]
            break
        notes = [llm.generate(f"Question: {question}\n\nNotes:\n\n" + "\n\n".join(g),
                              system="Merge these notes into one set, keeping every fact relevant to the question "
                                     "and the section/page references. No introduction.", temperature=0.1, model=model)
                 for g in groups]
        joined = "\n\n".join(notes)
    return joined, [f"Read all {len(sections)} sections of the document(s) and took notes on each, then "
                                "answered from the notes."]
