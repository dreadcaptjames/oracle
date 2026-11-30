"""Fonts for graphics: bundled ones, a catalogue of ~150 free display fonts (downloaded on
first use from the Google Fonts repository), fonts you add yourself, and fonts installed on
your computer.

Looking a font up by name tries, in order: your own fonts (Settings → Fonts, or the fonts
folder), fonts installed on the computer, the bundled fonts, then the catalogue.
"""
from __future__ import annotations

import functools
import json
import os
import re
import sys
import urllib.parse
from importlib import resources
from pathlib import Path

from . import setup

RAW = "https://raw.githubusercontent.com/google/fonts/main/"
FONT_EXT = (".ttf", ".otf", ".ttc")


def bundled_dir() -> Path:
    return Path(str(resources.files("oracle").joinpath("fonts")))


def user_dir() -> Path:
    d = setup.data_dir() / "fonts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir() -> Path:
    d = setup.data_dir() / "fonts-cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


@functools.lru_cache(maxsize=1)
def catalog() -> dict:
    try:
        return json.loads((bundled_dir() / "catalog.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def catalog_text() -> str:
    return "\n".join(f"{k}: {v.get('tags', '')}" for k, v in catalog().items())


def system_dirs() -> list:
    home = Path.home()
    if sys.platform == "win32":
        return [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
                Path(os.environ.get("LOCALAPPDATA", home)) / "Microsoft" / "Windows" / "Fonts"]
    if sys.platform == "darwin":
        return [Path("/System/Library/Fonts"), Path("/Library/Fonts"), home / "Library" / "Fonts"]
    return [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), home / ".local" / "share" / "fonts",
            home / ".fonts"]


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _family_of(path: Path) -> tuple:
    try:
        from PIL import ImageFont
        f = ImageFont.truetype(str(path), 12)
        fam, style = f.getname()
        return fam or path.stem, style or ""
    except Exception:
        return path.stem, ""


_index = {"key": None, "fonts": {}}


def installed(refresh: bool = False) -> dict:
    """{normalised name: path} for your fonts and the computer's fonts. Your fonts win."""
    dirs = [user_dir()] + system_dirs()
    files = []
    for d in dirs:
        if d.is_dir():
            try:
                files += [p for p in d.rglob("*") if p.suffix.lower() in FONT_EXT][:6000]
            except OSError:
                continue
    key = (len(files), sum(int(p.stat().st_mtime) for p in files[:400]))
    if not refresh and _index["key"] == key:
        return _index["fonts"]
    cache = setup.data_dir() / "fonts-index.json"
    known = {}
    if cache.exists() and not refresh:
        try:
            known = json.loads(cache.read_text())
        except Exception:
            known = {}
    fonts, seen = {}, {}
    for p in reversed(files):  # user fonts last, so they win
        k = str(p)
        fam, style = known.get(k) or _family_of(p)
        seen[k] = [fam, style]
        regular = style.lower() in ("regular", "book", "normal", "roman", "")
        for name in {fam, f"{fam} {style}".strip(), p.stem}:
            n = _norm(name)
            if n and (n not in fonts or regular or name != fam):
                fonts[n] = k
    try:
        cache.write_text(json.dumps(seen))
    except OSError:
        pass
    _index.update(key=key, fonts=fonts)
    return fonts


def user_fonts() -> list:
    return [{"file": p.name, "name": _family_of(p)[0]} for p in sorted(user_dir().iterdir())
            if p.suffix.lower() in FONT_EXT]


def add_user_font(src: Path, name: str) -> dict:
    from .attachments import safe_name
    name = safe_name(name)
    if Path(name).suffix.lower() not in FONT_EXT:
        raise ValueError("fonts must be .ttf, .otf or .ttc files")
    dest = user_dir() / name
    if src.resolve() != dest.resolve():
        src.replace(dest)
    try:
        from PIL import ImageFont
        ImageFont.truetype(str(dest), 12)
    except Exception:
        dest.unlink(missing_ok=True)
        raise ValueError(f"{name} isn't a font file ORACLE can read")
    fam, _ = _family_of(dest)
    installed(refresh=True)
    return {"file": dest.name, "name": fam}


def _download(family: str, progress=None) -> Path | None:
    entry = catalog().get(family)
    if not entry:
        return None
    dest = cache_dir() / Path(entry["path"]).name
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    from .imagegen import download
    try:
        download(RAW + urllib.parse.quote(entry["path"]), dest, progress, f"downloading the font {family}")
        return dest
    except Exception:
        return None


def find(name: str | None, prefer: list | None = None, progress=None) -> tuple:
    """(path, weight) for a font name, or (None, None). prefer: names to try first (e.g. a game's real
    logo font, used only if you have it)."""
    from .graphics import FONTS
    fonts = None
    for cand in list(prefer or []) + [name]:
        if not cand:
            continue
        if cand in FONTS:  # a bundled style key
            return str(bundled_dir() / FONTS[cand]), None
        n = _norm(cand)
        if fonts is None:
            try:
                fonts = installed()
            except Exception:
                fonts = {}
        if n in fonts:  # yours (or the computer's) first
            return fonts[n], None
        for k, f in FONTS.items():  # bundled, by family name ("Anton")
            if _norm(Path(f).stem.split("-")[0]) == n:
                return str(bundled_dir() / f), None
        fam = next((k for k in catalog() if _norm(k) == n), None)
        if fam:
            p = _download(fam, progress)
            if p:
                return str(p), catalog()[fam].get("wght")
    return None, None


@functools.lru_cache(maxsize=256)
def make_font(path: str, size: int, weight: int | None = None):
    from PIL import ImageFont
    f = ImageFont.truetype(path, size)
    if weight:
        try:
            axes = f.get_variation_axes()
            vals = []
            for a in axes:
                nm = a.get("name", b"")
                nm = nm.decode("latin-1", "ignore") if isinstance(nm, bytes) else str(nm)
                default = a.get("default", a.get("minimum", 0))
                vals.append(max(a["minimum"], min(weight, a["maximum"])) if nm.lower().startswith("weight") or
                            nm.lower() == "wght" else default)
            if vals:
                f.set_variation_by_axes(vals)
        except Exception:
            pass  # not a variable font
    return f
