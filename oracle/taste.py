"""The taste engine: ORACLE learns a design style from examples (Settings → Taste engine).

Optional, and off until the user picks a tier. The tiers match what the computer can do:

  off       nothing changes, nothing is downloaded
  lite      examples are measured from their pixels (palette, brightness, contrast, saturation, where the
            subject sits, which side is calm), which works on any computer
  standard  lite + a local vision model describes each example (mood, lighting, composition, typography,
            effects), so profiles capture what pixels can't
  full      standard + training a style add-on (LoRA) per profile; needs a strong graphics card

A style profile is a named set of examples ("My gaming thumbnails"). Each example is analysed once; the profile
combines them into a summary that the user can read and add notes to. When a profile is in use, its summary
steers picture prompts, thumbnail layout, lettering and colours (see brief()).

Everything stays on this computer: <data>/taste/settings.json and <data>/taste/<profile id>/.
"""
from __future__ import annotations

import json
import re
import shutil
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

from . import setup

TIERS = ("off", "lite", "standard", "full")
TIER_INFO = {
    "off": "Off: nothing changes and nothing is downloaded.",
    "lite": "Lite: learns palette, contrast and layout from the pixels of your examples. Works on any computer.",
    "standard": "Standard: Lite plus a vision model that understands mood, lighting, effects and lettering. "
                "Needs about 6 GB of graphics memory (or a strong processor, slower) and a 3–8 GB download.",
    "full": "Full: Standard plus training a style add-on for each profile, which copies a look much more closely. "
            "Needs a strong graphics card. (Training arrives in a later update.)",
}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
MAX_EXAMPLES = 60

_lock = threading.RLock()
_busy: set = set()


# ---------------------------------------------------------------- hardware & settings

def ram_gb() -> float:
    try:
        return float(setup.total_ram_gb())
    except Exception:
        return 8.0


def hardware() -> dict:
    """The graphics card as ORACLE sees it, plus what the taste engine can do with it."""
    import sys
    try:
        from .imagegen import gpu
        g = gpu()
    except Exception:
        g = {"vendor": None, "name": "CPU only"}
    return {"gpu": g, "ram_gb": round(ram_gb()), "platform": sys.platform, **limits(g, ram_gb(), sys.platform)}


def limits(g: dict, ram: float, platform: str) -> dict:
    """{'max': highest tier this computer can run, 'recommended': ..., 'notes': [...]}"""
    vendor, vram = g.get("vendor"), int(g.get("vram_mb") or 0)
    notes = []
    if vendor == "nvidia":
        best = "full" if vram >= 10000 else "standard" if vram >= 5500 else "lite"
    elif vendor == "amd":
        if platform.startswith("linux"):
            best = "full" if vram >= 10000 else "standard" if vram >= 5500 else "lite"
            if best == "full":
                notes.append("Training on AMD cards uses ROCm on Linux; it works on most recent cards.")
        else:
            best = "standard" if vram >= 5500 else "lite"
            notes.append("Training isn't available for AMD cards on Windows.")
    elif vendor == "apple":
        best = "full" if ram >= 32 else "standard" if ram >= 16 else "lite"
        if best == "full":
            notes.append("Training on Apple Silicon works but is slow.")
    else:
        best = "standard" if ram >= 16 else "lite"
        notes.append("No usable graphics card: Standard runs on the processor (analysing an example takes a minute "
                     "or two)." if best == "standard" else "No usable graphics card and limited memory: Lite fits best.")
    rec = "standard" if best == "full" else best
    if vendor is None:
        rec = "lite"
    return {"max": best, "recommended": rec, "notes": notes}


def root() -> Path:
    d = setup.data_dir() / "taste"
    d.mkdir(parents=True, exist_ok=True)
    return d


def settings() -> dict:
    try:
        d = json.loads((root() / "settings.json").read_text())
    except Exception:
        d = {}
    tier = d.get("tier") if d.get("tier") in TIERS else "off"
    return {"tier": tier, "active": d.get("active") or ""}


def _save_settings(d: dict):
    (root() / "settings.json").write_text(json.dumps(d))


def set_tier(tier: str) -> dict:
    if tier not in TIERS:
        raise ValueError("unknown tier")
    if TIERS.index(tier) > TIERS.index(hardware()["max"]):
        raise ValueError("this computer can't run that tier")
    d = settings()
    d["tier"] = tier
    _save_settings(d)
    return d


def set_active(pid: str) -> dict:
    d = settings()
    d["active"] = _pid(pid) if pid else ""
    if d["active"] and not (root() / d["active"] / "profile.json").is_file():
        raise ValueError("no such style")
    _save_settings(d)
    return d


def enabled() -> bool:
    return settings()["tier"] != "off"


# ---------------------------------------------------------------- profiles

def _pid(pid: str) -> str:
    pid = re.sub(r"[^\w-]", "", str(pid or ""))[:40]
    if not pid:
        raise ValueError("no style id")
    return pid


def _dir(pid: str) -> Path:
    return root() / _pid(pid)


def load(pid: str) -> dict | None:
    try:
        return json.loads((_dir(pid) / "profile.json").read_text())
    except Exception:
        return None


def _write(p: dict):
    d = _dir(p["id"])
    (d / "examples").mkdir(parents=True, exist_ok=True)
    tmp = d / "profile.json.tmp"
    tmp.write_text(json.dumps(p))
    tmp.replace(d / "profile.json")


def profiles() -> list:
    out = []
    for f in sorted(root().glob("*/profile.json")):
        try:
            out.append(json.loads(f.read_text()))
        except Exception:
            pass
    out.sort(key=lambda p: p.get("created", 0))
    return out


def create(name: str) -> dict:
    name = (name or "").strip()[:60] or "My style"
    p = {"id": "s" + uuid.uuid4().hex[:10], "name": name, "created": time.time(), "notes": "", "examples": [],
         "summary": {}}
    with _lock:
        _write(p)
        if not settings()["active"]:
            set_active(p["id"])
    return p


def rename(pid: str, name: str) -> dict:
    with _lock:
        p = load(pid) or _missing()
        p["name"] = (name or "").strip()[:60] or p["name"]
        _write(p)
    return p


def set_notes(pid: str, notes: str) -> dict:
    with _lock:
        p = load(pid) or _missing()
        p["notes"] = str(notes or "")[:2000]
        _write(p)
    return p


def delete(pid: str):
    with _lock:
        shutil.rmtree(_dir(pid), ignore_errors=True)
        if settings()["active"] == _pid(pid):
            others = profiles()
            set_active(others[0]["id"] if others else "")


def _missing():
    raise ValueError("no such style")


def add_example(pid: str, src: Path, name: str | None = None) -> dict:
    """Copy a picture into a profile; it's analysed in the background (see analyse_soon)."""
    src = Path(src)
    if src.suffix.lower() not in IMAGE_EXT:
        raise ValueError(f"{src.name} isn't a picture")
    with _lock:
        p = load(pid) or _missing()
        if len(p["examples"]) >= MAX_EXAMPLES:
            raise ValueError(f"a style can hold up to {MAX_EXAMPLES} examples")
        from PIL import Image
        eid = uuid.uuid4().hex[:10]
        out = _dir(pid) / "examples" / f"{eid}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.thumbnail((1600, 1600))
            im.save(out)
        ex = {"id": eid, "file": out.name, "name": (name or src.name)[:120], "added": time.time(),
              "status": "waiting", "pixels": None, "vision": None, "error": ""}
        p["examples"].append(ex)
        _write(p)
    return ex


def remove_example(pid: str, eid: str) -> dict:
    with _lock:
        p = load(pid) or _missing()
        for e in [e for e in p["examples"] if e["id"] == eid]:
            (_dir(pid) / "examples" / e["file"]).unlink(missing_ok=True)
        p["examples"] = [e for e in p["examples"] if e["id"] != eid]
        p["summary"] = summarise(p)
        _write(p)
    return p


def example_path(pid: str, file: str) -> Path | None:
    if not re.fullmatch(r"[0-9a-f]{10}\.png", file or ""):
        return None
    f = _dir(pid) / "examples" / file
    return f if f.is_file() else None


# ---------------------------------------------------------------- analysis

def _hex(c) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in c[:3])


def pixels(path: Path) -> dict:
    """What can be measured from the picture itself (no model needed)."""
    import numpy as np
    from PIL import Image, ImageFilter
    with Image.open(path) as im:
        im = im.convert("RGB")
        w0, h0 = im.size
        im.thumbnail((320, 320))
    a = np.asarray(im).astype(np.float32)
    # palette: the main colours and how much of the picture each covers
    q = im.quantize(colors=8, method=Image.Quantize.MEDIANCUT)
    pal = q.getpalette()[:24]
    counts = sorted(q.getcolors() or [], reverse=True)
    total = sum(c for c, _ in counts) or 1
    palette = [{"hex": _hex(pal[i * 3:i * 3 + 3]), "share": round(c / total, 3)} for c, i in counts if i * 3 + 2 < len(pal)]
    hsv = np.asarray(im.convert("HSV")).astype(np.float32)
    lum = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    # where the detail is: edges in a 3×3 grid; the subject sits where detail concentrates
    edges = np.asarray(im.convert("L").filter(ImageFilter.FIND_EDGES)).astype(np.float32)
    h, w = edges.shape
    grid = [[float(edges[r * h // 3:(r + 1) * h // 3, c * w // 3:(c + 1) * w // 3].mean()) for c in range(3)]
            for r in range(3)]
    cols = [sum(grid[r][c] for r in range(3)) for c in range(3)]
    rows = [sum(grid[r]) for r in range(3)]
    tot = sum(cols) or 1.0
    cx = (cols[2] - cols[0]) / tot  # -1 left … +1 right
    cy = (rows[2] - rows[0]) / (sum(rows) or 1.0)
    subject_x = "left" if cx < -0.08 else "right" if cx > 0.08 else "center"
    subject_y = "top" if cy < -0.08 else "bottom" if cy > 0.08 else "middle"
    calm = ("left" if cols[0] < cols[2] else "right") if abs(cols[0] - cols[2]) / tot > 0.06 else "none"
    sat = float(hsv[..., 1].mean() / 255)
    ar = w0 / h0 if h0 else 1.0
    return {"width": w0, "height": h0, "aspect": round(ar, 3),
            "shape": "wide" if ar > 1.45 else "landscape" if ar > 1.1 else "portrait" if ar < 0.9 else "square",
            "palette": palette[:8], "brightness": round(float(lum.mean() / 255), 3),
            "contrast": round(float(lum.std() / 128), 3), "saturation": round(sat, 3),
            "warmth": round(float((a[..., 0].mean() - a[..., 2].mean()) / 255), 3),
            "detail": round(float(edges.mean() / 64), 3), "subject_x": subject_x, "subject_y": subject_y,
            "calm_side": calm}


VISION_ASK = """You are an art director studying an example of a style the user wants to learn. Look closely and reply
with JSON only, no prose:
{"kind": "thumbnail|poster|logo|cover|photo|illustration|web|app|other",
 "subject": "what the main subject is and how it's framed",
 "composition": "where things sit: subject position, text position, depth, balance",
 "mood": "2-5 words", "lighting": "how it's lit", "colour": "how colour is used (grading, accents)",
 "typography": {"present": true, "words": 0, "style": "e.g. heavy condensed sans / brush script / stencil",
                "case": "upper|lower|mixed|none", "treatment": "outline, shadow, glow, box, gradient, tilt…",
                "size": "huge|large|medium|small|none", "position": "where the text sits"},
 "effects": ["visual effects, e.g. rim light, motion blur, glow, film grain, halftone"],
 "keywords": ["6-12 short style keywords a picture prompt could use"]}"""


def describe(path: Path, llm, on_status=None) -> dict:
    """The vision model's reading of the example (Standard and Full tiers)."""
    from . import attachments
    model = setup.recommended_vision_model()
    if llm is None:
        raise RuntimeError("no language model")
    if getattr(llm, "auto_setup", True):
        setup.ensure_llm(model, on_status)
    raw = llm.generate("Study this example.", system=VISION_ASK, model=model,
                       images=[attachments.vision_image(Path(path))], temperature=0.2)
    m = re.search(r"\{.*\}", raw or "", re.S)
    data = json.loads(m.group(0)) if m else {}
    return clean_vision(data)


def clean_vision(d: dict) -> dict:
    s = lambda v, n=200: str(v).strip()[:n] if isinstance(v, (str, int, float)) else ""
    t = d.get("typography") if isinstance(d.get("typography"), dict) else {}
    lst = lambda v, n: [s(x, 40) for x in v if s(x, 40)][:n] if isinstance(v, list) else []
    return {"kind": s(d.get("kind"), 20).lower(), "subject": s(d.get("subject")), "composition": s(d.get("composition")),
            "mood": s(d.get("mood"), 80), "lighting": s(d.get("lighting"), 120), "colour": s(d.get("colour"), 160),
            "typography": {"present": bool(t.get("present")), "style": s(t.get("style"), 80),
                           "case": s(t.get("case"), 10).lower(), "treatment": s(t.get("treatment"), 120),
                           "size": s(t.get("size"), 10).lower(), "position": s(t.get("position"), 80)},
            "effects": lst(d.get("effects"), 8), "keywords": [k.lower() for k in lst(d.get("keywords"), 14)]}


def analyse(pid: str, llm=None, on_status=None):
    """Analyse every example of a profile that hasn't been yet, then refresh the summary."""
    tier = settings()["tier"]
    while True:
        with _lock:
            p = load(pid)
            if not p:
                return
            todo = [e for e in p["examples"] if e["status"] in ("waiting", "analysing")
                    or (tier in ("standard", "full") and e["status"] == "done" and not e.get("vision") and not e.get("error"))]
            if not todo:
                p["summary"] = summarise(p)
                _write(p)
                return
            e = todo[0]
            e["status"] = "analysing"
            _write(p)
        f = _dir(pid) / "examples" / e["file"]
        px, vis, err = e.get("pixels"), e.get("vision"), ""
        try:
            px = px or pixels(f)
            if tier in ("standard", "full") and not vis:
                vis = describe(f, llm, on_status)
        except Exception as ex:
            err = str(ex)[:300] or ex.__class__.__name__
        with _lock:
            p = load(pid)
            if not p:
                return
            for x in p["examples"]:
                if x["id"] == e["id"]:
                    x.update(pixels=px, vision=vis, status="done" if px else "error", error=err)
            p["summary"] = summarise(p)
            _write(p)


def analyse_soon(pid: str, llm=None):
    """Analyse in the background (one worker per profile)."""
    pid = _pid(pid)
    with _lock:
        if pid in _busy:
            return
        _busy.add(pid)

    def work():
        try:
            analyse(pid, llm)
        finally:
            with _lock:
                _busy.discard(pid)
    threading.Thread(target=work, daemon=True, name=f"taste-{pid}").start()


def busy(pid: str) -> bool:
    return _pid(pid) in _busy


# ---------------------------------------------------------------- summary

def _dist(a: str, b: str) -> float:
    x, y = (int(a[i:i + 2], 16) for i in (1, 3, 5)), (int(b[i:i + 2], 16) for i in (1, 3, 5))
    return sum((p - q) ** 2 for p, q in zip(x, y)) ** 0.5


def _sat(h: str) -> float:
    import colorsys
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return colorsys.rgb_to_hsv(r, g, b)[1] * max(r, g, b)


def _word(v: float, lo: float, hi: float, words=("low", "medium", "high")) -> str:
    return words[0] if v < lo else words[2] if v > hi else words[1]


def summarise(p: dict) -> dict:
    """What the examples have in common."""
    ex = [e for e in p.get("examples", []) if e.get("pixels")]
    if not ex:
        return {}
    n = len(ex)
    # palette: merge similar colours across examples, weighted by how much of each picture they cover
    merged = []
    for e in ex:
        for c in e["pixels"]["palette"]:
            for m in merged:
                if _dist(m["hex"], c["hex"]) < 48:
                    m["w"] += c["share"]
                    break
            else:
                merged.append({"hex": c["hex"], "w": c["share"]})
    merged.sort(key=lambda m: -m["w"])
    palette = [m["hex"] for m in merged[:6]]
    accent = max(palette, key=_sat) if palette else "#ffd400"
    avg = lambda k: sum(e["pixels"][k] for e in ex) / n
    most = lambda k: Counter(e["pixels"][k] for e in ex).most_common(1)[0][0]
    out = {"examples": n, "palette": palette, "accent": accent, "dark": min(palette, key=_lum) if palette else "#000000",
           "light": max(palette, key=_lum) if palette else "#ffffff",
           "brightness": _word(avg("brightness"), 0.35, 0.62, ("dark", "balanced", "bright")),
           "contrast": _word(avg("contrast"), 0.38, 0.55), "saturation": _word(avg("saturation"), 0.3, 0.55,
                                                                                 ("muted", "moderate", "vivid")),
           "warmth": _word(avg("warmth"), -0.04, 0.06, ("cool", "neutral", "warm")),
           "detail": _word(avg("detail"), 0.35, 0.7, ("clean", "moderate", "busy")),
           "subject_x": most("subject_x"), "calm_side": most("calm_side"), "shape": most("shape")}
    vis = [e["vision"] for e in p.get("examples", []) if e.get("vision")]
    if vis:
        kw = Counter(k for v in vis for k in v.get("keywords", []))
        fx = Counter(k.lower() for v in vis for k in v.get("effects", []))
        out["keywords"] = [k for k, _ in kw.most_common(12)]
        out["effects"] = [k for k, _ in fx.most_common(6)]
        out["kind"] = Counter(v["kind"] for v in vis if v.get("kind")).most_common(1)[0][0] if any(
            v.get("kind") for v in vis) else ""
        common = lambda key: Counter(v[key] for v in vis if v.get(key)).most_common(2)
        out["mood"] = "; ".join(x for x, _ in common("mood"))
        out["lighting"] = "; ".join(x for x, _ in common("lighting"))
        out["composition"] = "; ".join(x for x, _ in common("composition"))
        out["colour"] = "; ".join(x for x, _ in common("colour"))
        ty = [v["typography"] for v in vis if v.get("typography", {}).get("present")]
        if ty:
            tc = lambda key: Counter(t[key] for t in ty if t.get(key)).most_common(1)
            out["typography"] = {k: (tc(k)[0][0] if tc(k) else "") for k in ("style", "case", "treatment", "size",
                                                                             "position")}
            out["text_share"] = round(len(ty) / len(vis), 2)
    out["text"] = describe_summary(out)
    return out


def _lum(h: str) -> float:
    return 0.299 * int(h[1:3], 16) + 0.587 * int(h[3:5], 16) + 0.114 * int(h[5:7], 16)


def describe_summary(s: dict) -> str:
    """The summary in plain words (shown to the user and given to the planners)."""
    if not s:
        return ""
    parts = [f"{s['brightness']}, {s['saturation']} colour, {s['contrast']} contrast, {s['warmth']} tones, "
             f"{s['detail']} detail"]
    parts.append("palette " + ", ".join(s["palette"]) + f" (accent {s['accent']})")
    if s["subject_x"] != "center":
        parts.append(f"main subject usually on the {s['subject_x']}"
                     + (f", the {s['calm_side']} side kept calm" if s["calm_side"] not in ("none", s["subject_x"]) else ""))
    else:
        parts.append("main subject usually centred")
    for k, label in (("mood", "mood"), ("lighting", "lighting"), ("composition", "composition"), ("colour", "colour use")):
        if s.get(k):
            parts.append(f"{label}: {s[k]}")
    t = s.get("typography")
    if t:
        parts.append("lettering: " + ", ".join(x for x in (t.get("size"), t.get("style"), t.get("case") and
                                                            t["case"] + "case", t.get("treatment"),
                                                            t.get("position") and "at " + t["position"]) if x))
    if s.get("effects"):
        parts.append("effects: " + ", ".join(s["effects"]))
    if s.get("keywords"):
        parts.append("keywords: " + ", ".join(s["keywords"]))
    return "; ".join(parts) + "."


# ---------------------------------------------------------------- using a profile

def _match_name(question: str, ps: list) -> dict | None:
    ql = (question or "").lower()
    for p in sorted(ps, key=lambda p: -len(p["name"])):
        nm = p["name"].lower().strip()
        if len(nm) >= 3 and re.search(r"(?<!\w)" + re.escape(nm) + r"(?!\w)", ql):
            return p
    return None


def for_request(question: str) -> dict | None:
    """The style profile to use for a request: one named in it ("in my Neon posters style"), else the active one.
    None when the engine is off, the user said not to, or no profile has analysed examples yet."""
    if not enabled():
        return None
    if re.search(r"\b(no|without|ignore)( my)? (saved |learned )?style\b|\bplain style\b", question or "", re.I):
        return None
    ps = profiles()
    p = _match_name(question, ps) or next((x for x in ps if x["id"] == settings()["active"]), None)
    return p if p and p.get("summary") else None


def brief(p: dict, purpose: str = "picture") -> str:
    """Instructions for the planners: follow this learned style."""
    s = p.get("summary") or {}
    if not s:
        return ""
    out = [f"Follow the user's saved style \"{p['name']}\", learned from {s['examples']} example(s): {s['text']}"]
    if p.get("notes"):
        out.append(f"The user's own notes on this style (these win): {p['notes']}")
    if purpose == "graphic":
        out.append("Match its layout, colours and lettering treatment while doing what the request asks; the request's "
                   "own words, subject and exact text always win.")
    else:
        out.append("Match its look (colours, lighting, mood, composition, effects); the request's subject always wins.")
    return "\n".join(out)


def prompt_words(p: dict) -> str:
    """Short style words to add to a picture prompt when no language model rewrites it."""
    s = p.get("summary") or {}
    words = list(s.get("keywords", [])[:8]) or []
    words += [f"{s.get('saturation', '')} colours", f"{s.get('contrast', '')} contrast", f"{s.get('warmth', '')} tones"]
    if s.get("lighting"):
        words.append(s["lighting"].split(";")[0])
    return ", ".join(w.strip() for w in words if w.strip() and not w.startswith(" "))


def status() -> dict:
    hw = hardware()
    st = settings()
    ps = profiles()
    for p in ps:
        p["busy"] = busy(p["id"])
    return {"settings": st, "hardware": hw, "tiers": [{"id": t, "info": TIER_INFO[t],
                                                       "allowed": TIERS.index(t) <= TIERS.index(hw["max"])}
                                                      for t in TIERS], "profiles": ps}
