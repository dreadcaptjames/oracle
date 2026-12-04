"""Saved logos for graphics (e.g. a game's logo for its thumbnails).

Attach a PNG (ideally with a transparent background) and say it's a logo ("save this as the Helldivers 2
logo", "use this logo"), or drop files into the logos folder. A thumbnail whose request mentions a saved
logo's name (or whose game theme matches it) puts that logo in the top-left corner automatically.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from . import setup

EXT = (".png", ".webp", ".jpg", ".jpeg")


def logos_dir() -> Path:
    d = setup.data_dir() / "logos"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")[:60] or "logo"


def save(src: Path, name: str) -> str:
    """Store a logo under `name`. Returns the stored file name."""
    from PIL import Image
    src = Path(src)
    dest = logos_dir() / f"{_slug(name)}.png"
    im = Image.open(src).convert("RGBA")
    bbox = im.getbbox()  # trim empty transparent margins
    if bbox:
        im = im.crop(bbox)
    im.save(dest)
    return dest.name


def listing() -> list:
    return sorted(p.name for p in logos_dir().iterdir() if p.suffix.lower() in EXT)


def path(name: str | None) -> Path | None:
    if not name:
        return None
    p = logos_dir() / Path(str(name)).name
    if p.is_file():
        return p
    p = logos_dir() / f"{_slug(name)}.png"
    return p if p.is_file() else None


def match(text: str) -> str | None:
    """The saved logo a request refers to: every word of the logo's name appears in the text."""
    words = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
    best = None
    for name in listing():
        parts = [w for w in Path(name).stem.split("-") if w and w != "logo"]
        if parts and all(w in words for w in parts) and (best is None or len(parts) > best[1]):
            best = (name, len(parts))
    return best[0] if best else None


def remove(name: str):
    p = path(name)
    if p:
        p.unlink()


def save_from_request(question: str, image: Path) -> str | None:
    """'save this as the Helldivers 2 logo' / 'this is my channel logo' -> stored name, or None."""
    m = re.search(r"\b(?:save|use|store|remember|keep)\b.{0,20}?\bas\b\s+(?:the|my|our)?\s*(.+?)\s+logo\b", question, re.I) \
        or re.search(r"\b(?:this is|here'?s|it'?s)\s+(?:the|my|our)?\s*(.+?)\s+logo\b", question, re.I)
    if not m:
        return None
    return save(image, m.group(1).strip(" .'\""))


def copy_in(src: Path) -> str:
    dest = logos_dir() / Path(src).name
    shutil.copy(src, dest)
    return dest.name
