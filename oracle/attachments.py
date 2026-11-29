"""Files the user attaches to a question: photos, videos and documents.

Uploads are stored under ORACLE's data folder (uploads/<id>/<name>). Each is sorted
into a kind that decides how ORACLE uses it:

  image     looked at by a local vision model, restyled (img2img) or animated
  video     sampled into frames for the vision model
  document  PDF, Word, text, code, data: its text is given to the model
  audio     not understood yet (no speech/music recognition engine)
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
TEXT_PER_FILE = 60_000                  # characters given to the model per document
TEXT_TOTAL = 120_000

IMAGE = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
VIDEO = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".wmv"}
AUDIO = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".opus", ".wma"}
DOCUMENT = {".pdf", ".docx"}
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
    return {"id": aid, "name": p.name, "kind": k, "size": p.stat().st_size,
            "url": f"/api/upload/{aid}/{p.name}", "supported": k in ("image", "video", "document")}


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


def _pdf_text(path: Path) -> str:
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
        if sum(len(p) for p in pages) > TEXT_PER_FILE:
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


def text_of(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        t = _pdf_text(path)
    elif ext == ".docx":
        t = _docx_text(path)
    elif ext == ".ipynb":
        t = _ipynb_text(path)
    else:
        raw = path.read_bytes()[: TEXT_PER_FILE * 4]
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
    t = re.sub(r"\n{3,}", "\n\n", t.replace("\r\n", "\n")).strip()
    if len(t) > TEXT_PER_FILE:
        t = t[:TEXT_PER_FILE] + f"\n… [{len(t) - TEXT_PER_FILE:,} more characters not shown]"
    return t


def documents_block(items: list) -> tuple:
    """Text of attached documents for the model, plus notes about anything skipped."""
    parts, notes, total = [], [], 0
    for a in items:
        if a["kind"] != "document":
            continue
        try:
            t = text_of(a["path"])
        except Exception as e:
            notes.append(f"Couldn't read {a['name']}: {e}")
            continue
        if total + len(t) > TEXT_TOTAL:
            t = t[: max(0, TEXT_TOTAL - total)] + "\n… [cut: too much attached text]"
        total += len(t)
        lang = a["path"].suffix.lstrip(".").lower()
        fence = lang if lang in ("py", "js", "ts", "html", "css", "json", "sql", "java", "go", "rs", "c", "cpp", "cs",
                                 "rb", "php", "sh", "yaml", "yml", "xml", "csv") else ""
        parts.append(f"=== Attached file: {a['name']} ===\n```{fence}\n{t}\n```" if fence
                     else f"=== Attached file: {a['name']} ===\n{t}")
        notes.append(f"Read {a['name']} ({len(t):,} characters)")
    return "\n\n".join(parts), notes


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


def vision_image(path: Path) -> Path:
    """A JPEG/PNG the vision model can read, at most ~1344 px (converts webp/gif/bmp/tiff)."""
    if path.suffix.lower() in (".png", ".jpg", ".jpeg") and path.stat().st_size < 6 * 2**20:
        return path
    out = path.parent / (path.stem + ".vision.jpg")
    if not out.exists():
        kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
        subprocess.run([_ffmpeg(), "-y", "-loglevel", "error", "-i", str(path), "-frames:v", "1",
                        "-vf", "scale='min(1344,iw)':-2", "-q:v", "3", str(out)], capture_output=True, **kw)
    if not out.exists():
        raise AttachmentError(f"couldn't read the image {path.name}")
    return out
