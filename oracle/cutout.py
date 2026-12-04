"""Cutting a person (or any subject) out of a photo, for thumbnails.

Uses rembg (free software) with the IS-Net general-use model (~170 MB, downloaded once) in ORACLE's private
Python environment. It runs on the processor in a few seconds, so it works on any computer.

dress(): before cutting out, the photo editor (FLUX Kontext) can put the person in an outfit ("Helldiver armour",
"a space marine suit"), keeping their face, hair, beard, glasses and expression exactly.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from . import imagegen, setup
from .imagegen import ImageError

MODEL = os.environ.get("ORACLE_CUTOUT_MODEL", "isnet-general-use")

WORKER = r'''
import json, sys
job = json.load(open(sys.argv[1], encoding="utf-8"))
print("ORACLE cutting out the subject", flush=True)
from rembg import new_session, remove
from PIL import Image
session = new_session(job["model"])
img = Image.open(job["image"]).convert("RGB")
out = remove(img, session=session, post_process_mask=True)
bbox = out.getbbox()
if bbox:
    out = out.crop(bbox)
out.save(job["out"])
print("ORACLE done", flush=True)
'''


def _ensure(progress=None) -> Path:
    from . import songgen
    py = songgen.ensure_python(progress)
    stamp = songgen.env_dir() / "cutout.json"
    if not stamp.exists():
        songgen._pip(py, ["rembg>=2.0.50", "onnxruntime>=1.17"], progress,
                     "installing the background remover (one time)")
        stamp.write_text(json.dumps({"when": time.time()}))
    return py


def cut(image, progress=None) -> Path:
    """The subject of `image` on a transparent background (PNG, trimmed to the subject)."""
    from . import enhance
    py = _ensure(progress)
    image = Path(image)
    out = imagegen.images_dir() / f"cutout-{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 10000}.png"
    models = imagegen.root() / "models" / "helpers"
    models.mkdir(parents=True, exist_ok=True)
    setup._say(progress, "cutting you out of the photo (the first time also downloads the cut-out model, ~170 MB)")
    enhance._run_worker(WORKER, "cutout", {"image": str(image), "model": MODEL, "out": str(out)}, progress,
                        "cutting out the subject", {"U2NET_HOME": str(models), "OMP_NUM_THREADS": str(os.cpu_count() or 4)})
    if not out.exists():
        raise ImageError("the background remover didn't produce a picture")
    return out


_GEAR = re.compile(r"\b(?:in|wearing|dressed (?:in|as)|as)\s+(?:a |an |the |my |full |some )?([\w' -]{3,60}?)"
                   r"\s*(armou?r|outfit|gear|suit|uniform|costume|cape|helmet|kit)\b", re.I)


def gear_of(question: str) -> str | None:
    """'me in Helldiver armour' -> 'Helldiver armour'; None when no outfit is asked for."""
    m = _GEAR.search(question or "")
    if not m:
        return None
    what = f"{m.group(1).strip()} {m.group(2)}".strip()
    return None if re.match(r"(?i)^(the |a )?(photo|picture|thumbnail)", what) else what


def dress(image, gear: str, game: str = "", progress=None) -> Path:
    """The person from the photo, wearing `gear`, same face. Returns the edited photo."""
    from . import imageedit
    ctx = f" from the video game {game}" if game else ""
    instruction = (f"Dress this person in {gear}{ctx}, detailed, battle-worn and heroic, as worn in the game. Keep the "
                   "person's face, identity, skin tone, hair, beard, glasses, expression and head pose exactly the same. "
                   "Cinematic dramatic lighting. Plain dark background behind them.")
    res = imageedit.edit(Path(image), instruction, progress=progress)
    return Path(res["path"])


def wants_me(question: str) -> bool:
    return bool(re.search(r"\b(me|myself|my (photo|picture|face|selfie)|of me|i'?m|with me|put me|my headshot)\b",
                          question or "", re.I))


def pick_subject(images: list, progress=None) -> int:
    """Which attached image is the person: the one with the biggest face (0 if it can't tell)."""
    if len(images) < 2:
        return 0
    from . import enhance
    best, area = 0, 0.0
    for i, p in enumerate(images):
        try:
            from PIL import Image
            w, h = Image.open(p).size
            faces = enhance.find_faces(Path(p), progress)
            a = max((f["w"] * f["h"] for f in faces), default=0) / max(1, w * h)
        except Exception:
            a = 0
        if a > area:
            best, area = i, a
    return best


def place(img, subject_path: Path, side: str = "center", height: float = 0.98):
    """Composite the cut-out subject onto the (finished) background: big, bottom-anchored, with a rim light in the
    background's own colours, a soft shadow and a slight colour match so it looks lit by the scene."""
    from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageStat
    W, H = img.size
    sub = Image.open(subject_path).convert("RGBA")
    k = H * height / sub.height
    if sub.width * k > W * 0.62:
        k = W * 0.62 / sub.width
    sub = sub.resize((max(1, round(sub.width * k)), max(1, round(sub.height * k))), Image.LANCZOS)
    alpha = sub.split()[3]
    x = {"left": round(W * 0.06), "right": W - sub.width - round(W * 0.06)}.get(side, (W - sub.width) // 2)
    y = H - sub.height + round(H * 0.02)
    # colours of the scene on each side, for the rim light and the colour match
    lcol = tuple(int(v) for v in ImageStat.Stat(img.crop((0, 0, W // 3, H)).convert("RGB")).mean)
    rcol = tuple(int(v) for v in ImageStat.Stat(img.crop((W * 2 // 3, 0, W, H)).convert("RGB")).mean)
    bright = lambda c: tuple(min(255, int(v * 255 / max(1, max(c)))) for v in c)  # noqa: E731
    lcol, rcol = bright(lcol), bright(rcol)
    rgb = ImageEnhance.Contrast(sub.convert("RGB")).enhance(1.08)
    tint = Image.new("RGB", sub.size)
    for xx in range(sub.width):
        t = xx / max(1, sub.width - 1)
        tint.paste(tuple(round(a * (1 - t) + b * t) for a, b in zip(lcol, rcol)), (xx, 0, xx + 1, sub.height))
    rgb = Image.blend(rgb, ImageChops.multiply(rgb, tint), 0.18)  # lit by the scene
    # rim light: the edge of the silhouette, glowing in the scene's colours
    edge = ImageChops.subtract(alpha, alpha.filter(ImageFilter.MinFilter(9)))
    rim = Image.composite(tint, Image.new("RGB", sub.size), edge.filter(ImageFilter.GaussianBlur(2)))
    rgb = ImageChops.screen(rgb, rim)
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gsub = tint.convert("RGBA")
    gsub.putalpha(alpha.point(lambda v: v * 3 // 5))
    glow.alpha_composite(gsub, (x, y))
    glow = glow.filter(ImageFilter.GaussianBlur(max(8, W // 70)))
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh = Image.new("RGBA", sub.size, (0, 0, 0, 0))
    sh.putalpha(alpha.point(lambda v: v * 2 // 3))
    shadow.alpha_composite(sh, (x + round(W * 0.012), y + round(H * 0.01)))
    shadow = shadow.filter(ImageFilter.GaussianBlur(max(6, W // 90)))
    out = img.convert("RGBA")
    out = Image.alpha_composite(out, glow)
    out = Image.alpha_composite(out, shadow)
    s = rgb.convert("RGBA")
    s.putalpha(alpha)
    out.alpha_composite(s, (x, y))
    return out
