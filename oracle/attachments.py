"""Files the user attaches to a question: photos, videos and documents.

Uploads are stored under ORACLE's data folder (uploads/<id>/<name>). Each is sorted
into a kind that decides how ORACLE uses it:

  image     looked at by a local vision model, restyled (img2img) or animated
  video     sampled into frames for the vision model
  document  PDF (scanned ones are read by the vision model), Word (.docx/.doc), Excel (.xlsx/.xls),
            PowerPoint (.pptx), OpenDocument, e-books (.epub), emails (.eml), zip archives, text,
            code and data: its text is given to the model. Long documents: the parts most relevant
            to the question are picked, so a 300-page PDF still works
  audio     transcribed on this computer (Whisper, see transcribe.py); video speech is transcribed too
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path

from . import setup

MAX_UPLOAD = 512 * 1024 * 1024          # 512 MB per file
TEXT_PER_FILE = 60_000                  # characters per document when there's no model to size it to
TEXT_TOTAL = 420_000                    # at most ~128k tokens of documents; the model's memory decides

IMAGE = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
VIDEO = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".wmv"}
AUDIO = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".opus", ".wma"}
DOCUMENT = {".pdf", ".docx", ".doc", ".xlsx", ".xlsm", ".xls", ".ods", ".pptx", ".odp", ".odt", ".epub", ".eml",
            ".zip", ".pages"}
TEXT = {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", ".xml", ".yaml", ".yml", ".toml", ".ini",
        ".cfg", ".log", ".html", ".htm", ".css", ".scss", ".js", ".jsx", ".ts", ".tsx", ".py", ".ipynb", ".java",
        ".kt", ".c", ".h", ".cpp", ".hpp", ".cc", ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".sh", ".bash",
        ".ps1", ".bat", ".sql", ".r", ".lua", ".dart", ".vue", ".svelte", ".tex", ".srt", ".vtt", ".rtf"}


class AttachmentError(Exception):
    pass


def uploads_dir() -> Path:
    d = setup.data_dir() / "uploads"
    d.mkdir(parents=True, exist_ok=True)
    return d


def kind_of(name: str) -> str:
    ext = Path(name).suffix.lower()
    if ext in IMAGE:
        return "image"
    if ext in VIDEO:
        return "video"
    if ext in AUDIO:
        return "audio"
    if ext in DOCUMENT or ext in TEXT:
        return "document"
    return "other"


def safe_name(name: str) -> str:
    name = Path(str(name).replace("\\", "/")).name
    name = re.sub(r"[^\w.\- ()]+", "_", name).strip(" .") or "file"
    return name[:120]


def save(name: str, stream, size: int) -> dict:
    """Store an upload. stream is a file-like object to read `size` bytes from."""
    if size > MAX_UPLOAD:
        raise AttachmentError(f"{name} is larger than {MAX_UPLOAD // 2**20} MB")
    aid = uuid.uuid4().hex[:12]
    d = uploads_dir() / aid
    d.mkdir()
    path = d / safe_name(name)
    left = size
    with open(path, "wb") as f:
        while left > 0:
            chunk = stream.read(min(1 << 20, left))
            if not chunk:
                break
            f.write(chunk); left -= len(chunk)
    if left:
        shutil.rmtree(d, ignore_errors=True)
        raise AttachmentError(f"the upload of {name} was cut short")
    return describe(aid)


def find(aid: str) -> Path | None:
    if not re.fullmatch(r"[0-9a-f]{12}", aid or ""):
        return None
    d = uploads_dir() / aid
    files = [f for f in d.iterdir() if f.is_file() and not f.name.startswith(".")] if d.is_dir() else []
    return files[0] if files else None


def describe(aid: str) -> dict:
    p = find(aid)
    if not p:
        raise AttachmentError("that attachment no longer exists")
    k = kind_of(p.name)
    if k == "other" and looks_like_text(p):
        k = "document"
    return {"id": aid, "name": p.name, "kind": k, "size": p.stat().st_size,
            "url": f"/api/upload/{aid}/{p.name}", "supported": k in ("image", "video", "audio", "document")}


def load(ids: list) -> list:
    out = []
    for aid in ids or []:
        try:
            info = describe(str(aid))
            info["path"] = find(str(aid))
            out.append(info)
        except AttachmentError:
            continue
    return out


def cleanup(days: int = 30):
    """Forget uploads older than `days` (they're copies; the originals stay where they were)."""
    cutoff = time.time() - days * 86400
    for d in uploads_dir().iterdir():
        try:
            if d.is_dir() and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


# ---------------------------------------------------------------- reading documents

def _docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8", "replace")
    xml = re.sub(r"</w:p>", "\n", xml)
    xml = re.sub(r"<w:tab/>", "\t", xml)
    xml = re.sub(r"<w:br/>", "\n", xml)
    import html
    return html.unescape(re.sub(r"<[^>]+>", "", xml))


def _pdf_text(path: Path, limit: int = TEXT_PER_FILE) -> str:
    try:
        import pypdf
    except ImportError:
        if getattr(sys, "frozen", False) or not setup.ensure_packages({"pypdf": "pypdf>=4"}):
            raise AttachmentError("the PDF reader (pypdf) is missing")
        import pypdf
    reader = pypdf.PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            raise AttachmentError(f"{path.name} is password-protected")
    pages = []
    for i, page in enumerate(reader.pages, 1):
        t = (page.extract_text() or "").strip()
        if t:
            pages.append(f"[page {i}]\n{t}")
        if sum(len(p) for p in pages) > limit:
            break
    if not pages:
        raise AttachmentError(f"{path.name} has no selectable text (it may be a scanned image)")
    return "\n\n".join(pages)


def _ipynb_text(path: Path) -> str:
    import json
    nb = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    cells = []
    for c in nb.get("cells", []):
        src = "".join(c.get("source", []))
        cells.append(f"```python\n{src}\n```" if c.get("cell_type") == "code" else src)
    return "\n\n".join(cells)


def looks_like_text(path: Path) -> bool:
    """An unknown file type that is really text (config files, logs, code without a known extension)."""
    try:
        raw = path.read_bytes()[:4096]
    except OSError:
        return False
    if not raw or b"\0" in raw:
        return False
    try:
        raw.decode("utf-8")
        return True
    except UnicodeDecodeError:
        printable = sum(32 <= b < 127 or b in (9, 10, 13) for b in raw)
        return printable / len(raw) > 0.95


def _xml_text(xml: str, para: str = r"</(?:\w+:)?p>") -> str:
    import html
    xml = re.sub(para, "\n", xml)
    xml = re.sub(r"<(?:\w+:)?(?:tab|br|line-break)\b[^>]*/>", " ", xml)
    return html.unescape(re.sub(r"<[^>]+>", "", xml))


def _col(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def _xlsx_text(path: Path, limit: int) -> str:
    import html
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            for si in re.findall(r"<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode("utf-8", "replace"), re.S):
                shared.append(html.unescape("".join(re.findall(r"<t[^>]*>(.*?)</t>", si, re.S))))
        titles = re.findall(r'<sheet [^>]*name="([^"]+)"', z.read("xl/workbook.xml").decode("utf-8", "replace")) \
            if "xl/workbook.xml" in names else []
        sheets = sorted((n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)),
                        key=lambda n: int(re.search(r"(\d+)", n.rsplit("/", 1)[1]).group(1)))
        out, size = [], 0
        for i, sh in enumerate(sheets):
            xml = z.read(sh).decode("utf-8", "replace")
            rows = []
            for row in re.findall(r"<row[^>]*>(.*?)</row>", xml, re.S):
                cells = {}
                for attrs, body in re.findall(r"<c ([^>]*?)(?:/>|>(.*?)</c>)", row, re.S):
                    ref = re.search(r'r="([A-Z]+)\d+"', attrs)
                    v = re.search(r"<v>(.*?)</v>", body or "", re.S)
                    t = re.search(r't="(\w+)"', attrs)
                    if t and t.group(1) == "inlineStr":
                        val = html.unescape("".join(re.findall(r"<t[^>]*>(.*?)</t>", body or "", re.S)))
                    elif not v:
                        continue
                    elif t and t.group(1) == "s":
                        val = shared[int(v.group(1))] if int(v.group(1)) < len(shared) else ""
                    else:
                        val = html.unescape(v.group(1))
                    cells[_col(ref.group(1)) if ref else len(cells)] = val.replace("\t", " ").replace("\n", " ")
                if cells:
                    rows.append("\t".join(cells.get(c, "") for c in range(max(cells) + 1)))
                    size += len(rows[-1])
                if size > limit:
                    break
            name = titles[i] if i < len(titles) else f"Sheet {i + 1}"
            out.append(f"[sheet: {name}] ({len(rows)} rows, tab-separated)\n" + "\n".join(rows))
            if size > limit:
                break
    return "\n\n".join(out)


def _xls_text(path: Path, limit: int) -> str:
    try:
        import xlrd
    except ImportError:
        if getattr(sys, "frozen", False) or not setup.ensure_packages({"xlrd": "xlrd>=2"}):
            raise AttachmentError("the old Excel reader (xlrd) is missing; save it as .xlsx")
        import xlrd
    book, out, size = xlrd.open_workbook(str(path)), [], 0
    for sh in book.sheets():
        rows = []
        for r in range(sh.nrows):
            rows.append("\t".join(str(v) for v in sh.row_values(r)))
            size += len(rows[-1])
            if size > limit:
                break
        out.append(f"[sheet: {sh.name}] ({sh.nrows} rows, tab-separated)\n" + "\n".join(rows))
        if size > limit:
            break
    return "\n\n".join(out)


def _pptx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        slides = sorted((n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                        key=lambda n: int(re.search(r"(\d+)\.xml", n).group(1)))
        out = []
        for i, sl in enumerate(slides, 1):
            body = _xml_text(z.read(sl).decode("utf-8", "replace"), r"</a:p>").strip()
            note = f"ppt/notesSlides/notesSlide{i}.xml"
            if note in z.namelist():
                n = _xml_text(z.read(note).decode("utf-8", "replace"), r"</a:p>").strip()
                body += f"\n(speaker notes: {n})" if n else ""
            out.append(f"[slide {i}]\n{body}")
    return "\n\n".join(out)


def _odf_text(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        xml = z.read("content.xml").decode("utf-8", "replace")
    xml = re.sub(r"</table:table-cell>", "\t", xml)
    xml = re.sub(r"</table:table-row>|</draw:page>", "\n", xml)
    return _xml_text(xml, r"</text:(?:p|h)>")


def _epub_text(path: Path, limit: int) -> str:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        opf = next((n for n in names if n.endswith(".opf")), None)
        order = []
        if opf:
            x = z.read(opf).decode("utf-8", "replace")
            items = dict(re.findall(r'<item [^>]*id="([^"]+)"[^>]*href="([^"]+)"', x))
            items.update({k: v for v, k in re.findall(r'<item [^>]*href="([^"]+)"[^>]*id="([^"]+)"', x)})
            base = opf.rsplit("/", 1)[0] + "/" if "/" in opf else ""
            order = [base + items[i] for i in re.findall(r'<itemref [^>]*idref="([^"]+)"', x) if i in items]
        order = [n for n in order if n in names] or sorted(n for n in names if n.endswith((".xhtml", ".html", ".htm")))
        out, size = [], 0
        for n in order:
            t = html_to_text(z.read(n).decode("utf-8", "replace"))
            if t.strip():
                out.append(t)
                size += len(t)
            if size > limit:
                break
    return "\n\n".join(out)


def html_to_text(src: str) -> str:
    import html
    src = re.sub(r"(?is)<(script|style|head)\b.*?</\1>", "", src)
    src = re.sub(r"(?i)<br\s*/?>|</(p|div|h\d|li|tr|section|article)>", "\n", src)
    src = re.sub(r"(?i)<li\b[^>]*>", "• ", src)
    return html.unescape(re.sub(r"<[^>]+>", "", src))


def _eml_text(path: Path) -> str:
    from email import policy
    from email.parser import BytesParser
    msg = BytesParser(policy=policy.default).parse(path.open("rb"))
    head = "\n".join(f"{h}: {msg[h]}" for h in ("From", "To", "Cc", "Date", "Subject") if msg[h])
    body = msg.get_body(preferencelist=("plain", "html"))
    text = ""
    if body is not None:
        text = body.get_content()
        if body.get_content_type() == "text/html":
            text = html_to_text(text)
    files = [p.get_filename() for p in msg.iter_attachments() if p.get_filename()]
    return head + "\n\n" + text + (f"\n\n(attached: {', '.join(files)})" if files else "")


def _doc_text(path: Path) -> str:
    """Old binary Word: pull out the runs of readable text."""
    raw = path.read_bytes()
    best = ""
    for enc, pat in (("utf-16-le", rb"(?:[\x20-\x7e\n\r\t]\x00){6,}"), ("latin-1", rb"[\x20-\x7e\n\r\t]{6,}")):
        t = "\n".join(m.decode(enc, "replace") for m in re.findall(pat, raw))
        if len(t) > len(best):
            best = t
    if len(best.strip()) < 20:
        raise AttachmentError(f"{path.name} is an old Word file ORACLE couldn't read; save it as .docx")
    return best


def _zip_text(path: Path, limit: int) -> str:
    out, size = [], 0
    with zipfile.ZipFile(path) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        out.append("Contents:\n" + "\n".join(f"- {i.filename} ({i.file_size:,} bytes)" for i in infos[:300]))
        tmp = uploads_dir() / f"zip-{uuid.uuid4().hex[:8]}"
        try:
            for i in infos:
                ext = Path(i.filename).suffix.lower()
                if ext == ".zip" or i.file_size > 50 * 2**20 or (ext not in TEXT and ext not in DOCUMENT):
                    continue
                if ".." in i.filename or i.filename.startswith("/"):
                    continue
                dest = tmp / Path(i.filename).name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(i))
                try:
                    t = text_of(dest, limit=max(2000, limit - size))
                except Exception:
                    continue
                out.append(f"--- {i.filename} ---\n{t}")
                size += len(t)
                if size > limit:
                    break
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return "\n\n".join(out)


def scanned_pages(path: Path, max_pages: int = 6) -> list:
    """A PDF with no text (a scan): its page pictures, saved as PNGs for the vision model to read."""
    try:
        import pypdf
    except ImportError:
        return []
    out = []
    try:
        reader = pypdf.PdfReader(str(path))
        if reader.is_encrypted:
            reader.decrypt("")
        dest = path.parent / "pages"
        for i, page in enumerate(reader.pages[:max_pages], 1):
            imgs = list(page.images)
            if not imgs:
                continue
            big = max(imgs, key=lambda im: len(im.data))
            dest.mkdir(exist_ok=True)
            p = dest / f"page-{i}{Path(big.name).suffix.lower() or '.png'}"
            p.write_bytes(big.data)
            if p.suffix not in IMAGE:
                try:
                    from PIL import Image
                    q = p.with_suffix(".png")
                    Image.open(p).save(q)
                    p = q
                except Exception:
                    continue
            out.append(p)
    except Exception:
        return out
    return out


def text_of(path: Path, limit: int = TEXT_PER_FILE) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        t = _pdf_text(path, limit)
    elif ext == ".docx":
        t = _docx_text(path)
    elif ext == ".doc":
        t = _doc_text(path)
    elif ext in (".xlsx", ".xlsm"):
        t = _xlsx_text(path, limit)
    elif ext == ".xls":
        t = _xls_text(path, limit)
    elif ext == ".pptx":
        t = _pptx_text(path)
    elif ext in (".odt", ".ods", ".odp"):
        t = _odf_text(path)
    elif ext == ".epub":
        t = _epub_text(path, limit)
    elif ext == ".eml":
        t = _eml_text(path)
    elif ext == ".zip":
        t = _zip_text(path, limit)
    elif ext == ".pages":
        raise AttachmentError(f"{path.name} is an Apple Pages file; export it as PDF or Word first")
    elif ext == ".ipynb":
        t = _ipynb_text(path)
    else:
        raw = path.read_bytes()[: limit * 4]
        # UTF-16 only when the file says so (BOM): nearly any bytes "decode" as UTF-16
        encs = ("utf-16",) if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ()
        for enc in encs + ("utf-8-sig", "cp1252", "latin-1"):
            try:
                t = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if ext == ".rtf":
            t = re.sub(r"\\[a-z]+-?\d* ?|[{}]", "", t)
    t = re.sub(r"[ \t]+\n", "\n", t.replace("\r\n", "\n"))
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    if len(t) > limit:
        t = t[:limit] + f"\n… [{len(t) - limit:,} more characters not shown]"
    return t


def relevant_parts(text: str, question: str, budget: int) -> str:
    """For a document too long to give whole: its start, plus the passages that best match the question,
    kept in their original order."""
    if len(text) <= budget:
        return text
    chunks, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        if len(cur) + len(para) > 1500 and cur:
            chunks.append(cur)
            cur = ""
        cur += para + "\n\n"
    if cur:
        chunks.append(cur)
    stop = {"the", "a", "an", "and", "or", "of", "to", "in", "is", "it", "this", "that", "what", "for", "on", "with",
            "me", "my", "about", "does", "do", "how", "why", "are", "be", "can", "you", "please", "document", "file",
            "pdf", "summarise", "summarize", "tell", "say", "says"}
    terms = {w for w in re.findall(r"[a-z0-9]{3,}", question.lower()) if w not in stop}
    import math
    df = {t: sum(1 for c in chunks if t in c.lower()) for t in terms}
    def score(c):
        lc = c.lower()
        return sum(lc.count(t) and (1 + math.log(lc.count(t))) * math.log(1 + len(chunks) / (1 + df[t])) for t in terms)
    keep, size = {0}, len(chunks[0])
    if terms:
        for i in sorted(range(len(chunks)), key=lambda i: -score(chunks[i])):
            if score(chunks[i]) <= 0 or size + len(chunks[i]) > budget:
                continue
            keep.add(i)
            size += len(chunks[i])
    else:  # no question to match: spread evenly through the document
        step = max(1, len(chunks) * 1500 // budget)
        for i in range(0, len(chunks), step):
            if size + len(chunks[i]) > budget:
                break
            keep.add(i)
            size += len(chunks[i])
    out, last = [], -1
    for i in sorted(keep):
        if i != last + 1:
            out.append("[… skipped …]")
        out.append(chunks[i].strip())
        last = i
    if last != len(chunks) - 1:
        out.append("[… skipped …]")
    return "\n\n".join(out)


def documents_block(items: list, question: str = "", room: int | None = None, progress=None) -> tuple:
    """Text of attached documents for the model, plus notes about anything skipped.
    room: characters that fit in the model's memory (all documents together). When the documents are bigger
    than that, the passages that best answer the question are retrieved (rag.retrieve)."""
    parts, notes, total = [], [], 0
    docs = [a for a in items if a["kind"] == "document"]
    limit = min(TEXT_TOTAL, room) if room else TEXT_TOTAL
    if room and docs:
        big = _too_big(docs, limit)
        if big:
            try:
                from . import rag
                idx = [rag.index(a["path"], a["name"], text_of, progress) for a in big]
                text, rnotes = rag.retrieve(idx, question, limit, progress)
                small, snotes = documents_block([a for a in items if a not in big], question, None) \
                    if len(big) < len(docs) else ("", [])
                return "\n\n".join(x for x in (small, "=== Passages from " + ", ".join(a["name"] for a in big) +
                                                 " (most relevant to the question) ===\n" + text) if x), \
                    snotes + rnotes + [f"Read {a['name']}" for a in big]
            except Exception as e:
                if e.__class__.__name__ == "Cancelled":
                    raise
                notes.append(f"Document search unavailable ({e}); used keyword matching instead")
    per = max(3000, (limit if room else min(TEXT_PER_FILE * len(docs), limit)) // max(1, len(docs)))
    for a in docs:
        try:
            full = text_of(a["path"], limit=2_000_000)
        except Exception as e:
            if a["path"].suffix.lower() == ".pdf" and a.get("scanned"):
                continue  # read from its page pictures instead
            notes.append(f"Couldn't read {a['name']}: {e}")
            continue
        t = relevant_parts(full, question, per)
        if len(t) < len(full):
            notes.append(f"{a['name']} is long ({len(full):,} characters): used the start and the parts that match the "
                         "question")
        if total + len(t) > limit:
            t = t[: max(0, limit - total)] + "\n… [cut: too much attached text]"
        total += len(t)
        lang = a["path"].suffix.lstrip(".").lower()
        fence = lang if lang in ("py", "js", "ts", "html", "css", "json", "sql", "java", "go", "rs", "c", "cpp", "cs",
                                 "rb", "php", "sh", "yaml", "yml", "xml", "csv") else ""
        parts.append(f"=== Attached file: {a['name']} ===\n```{fence}\n{t}\n```" if fence
                     else f"=== Attached file: {a['name']} ===\n{t}")
        notes.append(f"Read {a['name']} ({len(t):,} characters)")
    return "\n\n".join(parts), notes


def _too_big(docs: list, limit: int) -> list:
    """The documents to search instead of reading whole: all of them, when together they don't fit."""
    total = 0
    for a in docs:
        try:
            size = a["path"].stat().st_size
        except OSError:
            continue
        ext = a["path"].suffix.lower()
        if ext in TEXT:
            total += size
        elif size > 200_000 or ext in (".pdf", ".epub", ".zip", ".xlsx", ".xls", ".docx"):
            try:
                total += len(text_of(a["path"], limit=limit + 1))
            except Exception:
                pass
        else:
            total += size // 4
        if total > limit:
            return [d for d in docs if d["path"].suffix.lower() != ".pdf" or not d.get("scanned")]
    return []


# ---------------------------------------------------------------- images and video frames

def _ffmpeg():
    from .videogen import ffmpeg
    return ffmpeg()


def video_frames(path: Path, n: int = 6) -> list:
    """n evenly spaced frames as JPEG files (for the vision model), plus the clip length."""
    from .videogen import probe
    info = probe(path)
    dur = info.get("seconds") or 10
    out_dir = path.parent / "frames"
    out_dir.mkdir(exist_ok=True)
    frames = []
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    for i in range(n):
        t = dur * (i + 0.5) / n
        f = out_dir / f"frame_{i}.jpg"
        if not f.exists():
            subprocess.run([_ffmpeg(), "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1",
                            "-vf", "scale='min(896,iw)':-2", "-q:v", "3", str(f)], capture_output=True, **kw)
        if f.exists():
            frames.append((round(t, 1), f))
    return frames


VISION_SIDE = 1280  # long side sent to the vision model: ~1,600 image tokens, sharp enough to read small text


def vision_image(path: Path) -> Path:
    """The picture as the vision model should see it: turned upright (phone photos store their rotation separately),
    at most VISION_SIDE px on the long side, as a JPEG. A full-size 12-megapixel photo is ~15,000 image tokens, far
    more than the model's memory holds, so most of it was cut off and the model barely saw the picture."""
    path = Path(path)
    if path.name.endswith(".vision.jpg"):
        return path
    # kept in a hidden folder beside the picture, so a folder of the user's own files (a collection) doesn't list it
    out = path.parent / ".vision" / (path.stem + path.suffix.lower().replace(".", "-") + ".vision.jpg")
    out.parent.mkdir(exist_ok=True)
    if out.exists() and out.stat().st_mtime >= path.stat().st_mtime:
        return out
    try:
        from PIL import Image, ImageOps
        with Image.open(path) as im:
            im.seek(0)
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGBA")
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im, mask=im.split()[3])
                im = bg
            im = im.convert("RGB")
            im.thumbnail((VISION_SIDE, VISION_SIDE), Image.LANCZOS)
            im.save(out, "JPEG", quality=90)
        return out
    except Exception:
        pass
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    subprocess.run([_ffmpeg(), "-y", "-loglevel", "error", "-i", str(path), "-frames:v", "1",
                    "-vf", f"scale='min({VISION_SIDE},iw)':-2", "-q:v", "3", str(out)], capture_output=True, **kw)
    if not out.exists():
        if path.suffix.lower() in (".png", ".jpg", ".jpeg"):
            return path
        raise AttachmentError(f"couldn't read the image {path.name}")
    return out


def vision_tokens(path) -> int:
    """About how many tokens the vision model spends on this picture (Qwen-VL: one per 28x28 pixel patch)."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            w, h = im.size
        return -(-w // 28) * -(-h // 28) + 64
    except Exception:
        return 1800
