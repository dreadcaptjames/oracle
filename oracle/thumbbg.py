"""Epic thumbnail backgrounds: two contrasting scenes in one frame, like game key art.

Picture models are poor at "fire on the left, aliens on the right" in one picture, so each side is painted as
its own full scene and the two are blended with a soft fade through the middle. A person placed in the middle
covers the seam; without one, a light repaint pass (img2img) unifies the join into one picture.

The best installed picture model is used (FLUX dev > Qwen-Image > FLUX schnell > the default): never one that
still has to be downloaded.
"""
from __future__ import annotations

import re
import shutil
import time
from pathlib import Path

from . import imagegen

STYLE = ("epic cinematic video game key art, dramatic volumetric lighting, god rays, smoke, embers and sparks in the "
         "air, deep atmospheric perspective, rich saturated colour, extreme detail, sharp focus, 4k, AAA game poster")
CENTER_CLEAR = "the centre of the frame open, no person in the middle, the action at the sides and far background"
BEST = ("flux-dev", "qwen-image", "z-image-turbo", "flux-schnell")


def best_model() -> str | None:
    """The strongest picture model already installed (None: use the default)."""
    from . import imagemodels
    try:
        lst = {m["id"]: m for m in imagemodels.listing()["models"]}
    except Exception:
        return None
    for mid in BEST:
        if lst.get(mid, {}).get("installed"):
            return mid
    return None


_SPLIT = [
    re.compile(r"(?P<l>[^,.;]{3,120}?)\s+on the left(?:\s+side)?\s*(?:,|and|with|while|&)?\s*(?P<r>[^,.;]{3,120}?)\s+on the right",
               re.I),
    re.compile(r"left(?:\s+side)?\s*[:=-]\s*(?P<l>[^,.;]{3,120}?)\s*[,;]\s*right(?:\s+side)?\s*[:=-]\s*(?P<r>[^,.;]{3,120})", re.I),
    re.compile(r"\bhalf\s+(?P<l>[^,.;]{3,120}?)\s*,?\s*half\s+(?P<r>[^,.;]{3,120})", re.I),
]


def split_of(question: str) -> tuple | None:
    """'fire on the left and the Illuminate on the right' -> ('fire', 'the Illuminate')."""
    for pat in _SPLIT:
        m = pat.search(question or "")
        if m:
            clean = lambda s: re.sub(r"^(?:and|with|,|\s)+|\b(?:background|scene)\b", "", s, flags=re.I).strip()  # noqa: E731
            l, r = clean(m.group("l")), clean(m.group("r"))
            l = re.split(r"\b(?:thumbnail|title|subtitle|tag|with me|of me)\b", l, flags=re.I)[-1].strip(" ,")
            if l and r:
                return l, r
    return None


def prompt_for(scene: str, game: str, side: str, has_subject: bool) -> str:
    world = f"in the world of the video game {game}, " if game else ""
    light = {"left": "warm fiery orange and red light", "right": "cold eerie purple and electric blue light"}.get(side, "")
    return ", ".join(x for x in (f"{world}{scene}", light, STYLE, CENTER_CLEAR if has_subject else "") if x)


def _blend(left: Path, right: Path, dest: Path, feather: float = 0.22) -> Path:
    from PIL import Image
    a, b = Image.open(left).convert("RGB"), Image.open(right).convert("RGB").resize(Image.open(left).size)
    W, H = a.size
    mask = Image.new("L", (W, 1))
    lo, hi = W * (0.5 - feather), W * (0.5 + feather)
    for x in range(W):
        t = 0 if x <= lo else 255 if x >= hi else round(255 * (1 - (1 + __import__("math").cos(
            __import__("math").pi * (x - lo) / (hi - lo))) / 2))
        mask.putpixel((x, 0), t)
    out = Image.composite(b, a, mask.resize((W, H)))
    out.save(dest)
    return dest


def paint(spec: dict, size: tuple, progress=None, model_id: str | None = None) -> tuple:
    """(background path, trace lines). spec: scene_left/scene_right (or image_prompt), theme, subject."""
    say = progress or (lambda m: None)
    model_id = model_id or best_model()
    game = (spec.get("theme") or {}).get("name", "")
    has_subject = bool(spec.get("subject"))
    neg = "text, letters, words, typography, logo, watermark, signature, ui, hud, " + imagegen.DEFAULT_NEGATIVE
    trace = [f"Background model: {model_id or 'the default'}" + (" (the best one installed)" if model_id else "")]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = imagegen.images_dir() / f"graphic-bg-{stamp}.png"
    left, right = spec.get("scene_left"), spec.get("scene_right")
    if left and right:
        pl, pr = prompt_for(left, game, "left", has_subject), prompt_for(right, game, "right", has_subject)
        trace += [f"Left scene: {pl}", f"Right scene: {pr}"]
        say("painting the left side of the scene")
        a = imagegen.generate(pl, neg, size[0], size[1], progress=lambda m: say(f"left side · {m}"), model_id=model_id)
        say("painting the right side of the scene")
        b = imagegen.generate(pr, neg, size[0], size[1], seed=a["seed"] + 1, progress=lambda m: say(f"right side · {m}"),
                              model_id=model_id)
        _blend(Path(a["path"]), Path(b["path"]), dest)
        if not has_subject:  # nothing covers the seam: one light repaint pass makes it one picture
            say("blending the two sides into one scene")
            h = imagegen.generate(f"{left} on the left, {right} on the right, " + STYLE, neg, size[0], size[1],
                                  seed=a["seed"], init_image=str(dest), strength=0.32,
                                  progress=lambda m: say(f"blending · {m}"), model_id=model_id)
            shutil.copy(h["path"], dest)
            trace.append("Blended the two halves with a light repaint pass.")
        else:
            trace.append("Blended the two halves; you cover the seam.")
        return dest, trace
    prompt = ", ".join(x for x in (spec.get("image_prompt", ""), STYLE, CENTER_CLEAR if has_subject else "") if x)
    trace.append("Background prompt: " + prompt)
    img = imagegen.generate(prompt, neg, size[0], size[1], progress=lambda m: say(f"background · {m}"), model_id=model_id)
    shutil.copy(img["path"], dest)
    return dest, trace
