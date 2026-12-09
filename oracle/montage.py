"""Movie-poster montages: several photos spliced into one big poster, the way blockbuster posters stack a giant hero
at the top, other characters and moments around them, and an action scene along the bottom, all melting into each
other under one colour grade.

The photos themselves are kept (cut out or blended with soft fading edges), not repainted, so faces, vehicles and
places stay exactly as photographed. The vision model studies each photo, the language model plays art director
(which photo is the hero, the backdrop, the side moments, the bottom scene, and the colour grade), and the layers are
composited here with Pillow and numpy.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

W, H = 1600, 2400  # 2:3, a one-sheet poster
TW, TH = 1920, 1080  # 16:9, a video thumbnail (lettered at 1280x720)

_MONTAGE = re.compile(r"\b(movie|film|cinematic|blockbuster|star wars|marvel|epic|theatrical|one[- ]sheet)[\w -]{0,20}"
                      r"poster|\bposter\b[\w ,-]{0,40}\b(splic\w*|montage|combin\w*|merg\w*|blend\w*|together|all (three|"
                      r"four|of them|the (photos|pictures|scenes)))|\b(montage|splice|splic\w+)\b", re.I)

ROLES = ("hero", "backdrop", "side", "scene")

SEE = """Study this photo for a movie-poster designer who has to use it. Reply with JSON only:
{"what": "a precise, detailed description: every main subject (for people: apparent age, gender presentation, hair,
          face, expression, clothing, pose; for vehicles, animals, buildings, objects: the exact type/model/species
          if recognisable, colours, details), what they are doing, the setting, the light and time of day, the
          camera angle and distance. 3-6 sentences. Only what is really visible.",
 "subject": "the main subject in a few words",
 "kind": "person|group|creature|vehicle|object|landscape|cityscape|interior|action|screenshot",
 "text_heavy": true if the picture is mostly text, a menu, a HUD, a map or other interface (a game or app screenshot),
 "framing": "close-up|medium|wide",
 "subject_box": [left, top, right, bottom] the main subject as fractions 0-1 of the width/height,
 "mood": "a few words", "palette": "the main colours"}"""

DIRECTOR = """You are the art director of a blockbuster movie poster montage (think the classic painted Star Wars and
Marvel one-sheets: a giant hero at the top, other characters and moments stacked around them, an action scene along
the bottom, everything melting together under one colour grade). You get the user's request and a description of each
photo. Give every photo one role:
- "hero": the biggest element, top and centre. The most important person or subject, ideally a close-up or medium shot.
- "backdrop": the full-poster background (a wide landscape, sky, city, space or setting). At most one.
- "side": a secondary character or moment, placed left or right, smaller, behind the hero.
- "scene": the action moment along the bottom (wide shots, vehicles in action, battles, crowds).
Exactly one hero. A text-heavy screenshot (menus, briefings, HUDs, maps) is never the hero and never cut out: make it the
backdrop (it will be blurred so its words don't fight the title) or a scene. Follow the user's wishes about which photo goes where.
Also pick the colour grade: "teal_orange" (modern blockbuster), "golden" (warm epic), "cold" (blue, icy, sci-fi),
"crimson" (red, intense), "noir" (moody, desaturated), "dusk" (purple and orange) or "natural".
Reply with JSON only: {"roles": ["hero", ...one per photo, in order], "sides": ["left"|"right" for each side photo, in
order], "cut_out": [true/false per photo: cut the subject out of its background (people, creatures, vehicles) or false
to blend the whole photo with soft edges (landscapes, busy scenes)], "grade": "...", "why": "one sentence"}"""


def wants_montage(question: str) -> bool:
    return bool(_MONTAGE.search(question or ""))


def wants_wide(question: str) -> bool:
    """A thumbnail / banner / 16:9 montage rather than a tall poster."""
    return bool(re.search(r"thumbnail|yt thumb|youtube|16:9|landscape|widescreen|banner|cover photo", question or "", re.I))


def _json(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except Exception:
        return {}


def _upright(path):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


# ---------------------------------------------------------------- planning

def guess_roles(seen: list) -> dict:
    """Without a language model (or when its plan is unusable): people/close-ups are the hero, wide landscapes the
    backdrop, wide action the bottom scene, the rest go to the sides."""
    n = len(seen)
    kinds = [(s.get("kind") or "").lower() for s in seen]
    framing = [(s.get("framing") or "").lower() for s in seen]

    texty = [bool(s.get("text_heavy")) or kinds[i] == "screenshot" for i, s in enumerate(seen)]

    def hero_score(i):
        return -10 * texty[i] + (2 if kinds[i] in ("person", "creature", "group") else 1 if kinds[i] in ("vehicle", "object") else 0) * 2 \
            + {"close-up": 2, "medium": 1}.get(framing[i], 0)
    roles = ["side"] * n
    hero = max(range(n), key=hero_score)
    roles[hero] = "hero"
    rest = [i for i in range(n) if i != hero]
    back = [i for i in rest if texty[i]] + [i for i in rest if kinds[i] in ("landscape", "cityscape", "interior")]
    if back:
        roles[back[0]] = "backdrop"
        rest.remove(back[0])
    wide = [i for i in rest if framing[i] == "wide" or kinds[i] in ("action", "vehicle", "group")]
    if wide or len(rest) >= 2:
        roles[(wide or rest)[-1]] = "scene"
    cut = [kinds[i] in ("person", "creature", "vehicle", "object") and framing[i] != "wide" and not texty[i]
           for i in range(n)]
    return {"roles": roles, "cut_out": cut, "grade": "teal_orange"}


def clean_plan(plan: dict, seen: list) -> dict:
    n = len(seen)
    base = guess_roles(seen)
    roles = [r if r in ROLES else "side" for r in (plan.get("roles") or [])][:n]
    if len(roles) != n or roles.count("hero") != 1:
        roles = base["roles"]
    while roles.count("backdrop") > 1:
        roles[len(roles) - 1 - roles[::-1].index("backdrop")] = "side"
    while roles.count("scene") > 1:
        roles[len(roles) - 1 - roles[::-1].index("scene")] = "side"
    cut = plan.get("cut_out")
    cut = [bool(c) for c in cut][:n] if isinstance(cut, list) and len(cut) >= n else base["cut_out"]
    nsides = roles.count("side")
    sides = [s if s in ("left", "right") else "" for s in (plan.get("sides") or [])][:nsides]
    sides += [""] * (nsides - len(sides))
    sides = [s or ("left" if k % 2 == 0 else "right") for k, s in enumerate(sides)]
    texty = [bool((s or {}).get("text_heavy")) or (s or {}).get("kind") == "screenshot" for s in seen]
    if texty[roles.index("hero")] and not all(texty):
        roles = base["roles"]
    cut = [c and not texty[i] for i, c in enumerate(cut)]
    nsides = roles.count("side")
    sides = (sides + ["left", "right"] * n)[:nsides]
    grade = plan.get("grade") if plan.get("grade") in GRADES else base["grade"]
    return {"roles": roles, "cut_out": cut, "sides": sides, "grade": grade, "why": str(plan.get("why") or "")}


# ---------------------------------------------------------------- compositing

GRADES = {  # shadows tint, highlights tint, saturation
    "teal_orange": ((0, 70, 90), (255, 170, 90), 1.05),
    "golden": ((60, 30, 10), (255, 205, 120), 1.05),
    "cold": ((10, 30, 70), (190, 225, 255), 0.9),
    "crimson": ((60, 5, 10), (255, 140, 110), 1.1),
    "noir": ((15, 20, 30), (230, 225, 210), 0.55),
    "dusk": ((45, 20, 80), (255, 160, 110), 1.05),
    "natural": ((20, 20, 25), (255, 245, 230), 1.0),
}


def cover(img, w, h, focus=(0.5, 0.45)):
    """Scale to fill w x h, cropping around the focus point (fractions of the picture)."""
    from PIL import Image
    k = max(w / img.width, h / img.height)
    img = img.resize((max(w, round(img.width * k)), max(h, round(img.height * k))), Image.LANCZOS)
    x = min(max(0, round(img.width * focus[0] - w / 2)), img.width - w)
    y = min(max(0, round(img.height * focus[1] - h / 2)), img.height - h)
    return img.crop((x, y, x + w, y + h))


def soft_mask(w, h, top=0.0, bottom=0.35, sides=0.18, oval=False):
    """An alpha mask that fades out towards the edges (fractions of the size), for blending whole photos."""
    import numpy as np
    from PIL import Image
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]

    def ramp(d, width):
        return np.clip(d / width, 0, 1) if width > 0 else np.ones_like(d)
    a = ramp(x, sides) * ramp(1 - x, sides) * ramp(y, top) * ramp(1 - y, bottom)
    if oval:
        r = np.sqrt(((x - 0.5) / 0.5) ** 2 + ((y - 0.45) / 0.55) ** 2)
        a = a * np.clip((1.05 - r) / 0.35, 0, 1)
    a = a * a * (3 - 2 * a)  # smoothstep: no visible edge where the fade starts
    return Image.fromarray((a * 255).astype("uint8"), "L")


def fade_bottom(alpha, start=0.7):
    """Multiply an alpha channel by a fade over its lowest part, so a cut-out melts into what's below it."""
    import numpy as np
    from PIL import Image
    a = np.asarray(alpha).astype("float32") / 255
    h = a.shape[0]
    y = np.linspace(0, 1, h)[:, None]
    f = np.clip((1 - y) / max(1e-3, 1 - start), 0, 1)
    f = f * f * (3 - 2 * f)
    return Image.fromarray((a * f * 255).astype("uint8"), "L")


def grade(img, name="teal_orange", strength=0.55):
    """One colour grade over everything (split toning, contrast, saturation), plus glow, vignette and fine grain,
    so photos from different cameras read as one poster."""
    import numpy as np
    from PIL import Image, ImageFilter
    sh, hi, sat = GRADES.get(name, GRADES["teal_orange"])
    a = np.asarray(img.convert("RGB")).astype("float32") / 255
    lum = (a * [0.299, 0.587, 0.114]).sum(2, keepdims=True)
    gray = np.repeat(lum, 3, 2)
    a = gray + (a - gray) * sat
    tone = (np.array(sh) / 255) * (1 - lum) + (np.array(hi) / 255) * lum
    blend = np.where(lum < 0.5, 2 * a * tone, 1 - 2 * (1 - a) * (1 - tone))  # overlay
    a = a + (blend - a) * strength
    a = np.clip(a, 0, 1)
    a = a * a * (3 - 2 * a) * 0.35 + a * 0.65  # gentle S-curve: deeper shadows, brighter highlights
    out = Image.fromarray((np.clip(a, 0, 1) * 255).astype("uint8"))
    glow = out.point(lambda v: max(0, v - 170) * 3).filter(ImageFilter.GaussianBlur(out.width / 60))
    a = np.asarray(out).astype("float32") + np.asarray(glow).astype("float32") * 0.35
    h, w = a.shape[:2]
    y = np.linspace(-1, 1, h)[:, None]
    x = np.linspace(-1, 1, w)[None, :]
    vig = np.clip(1 - 0.45 * ((x * 0.9) ** 2 + (y * 0.8) ** 2) ** 1.3, 0.35, 1)[..., None]
    a = a * vig
    rng = np.random.default_rng(7)
    a = a + rng.normal(0, 3.2, a.shape[:2])[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype("uint8"))


def _match(layer, target_rgb, amount=0.35):
    """Pull a layer's average colour towards the poster's, so it sits in the same light."""
    import numpy as np
    from PIL import Image
    a = np.asarray(layer).astype("float32")
    rgb = a[..., :3]
    if a.shape[2] == 4:
        m = a[..., 3] > 128
        mean = rgb[m].mean(0) if m.any() else rgb.reshape(-1, 3).mean(0)
    else:
        mean = rgb.reshape(-1, 3).mean(0)
    rgb = rgb + (np.array(target_rgb) - mean) * amount
    a[..., :3] = np.clip(rgb, 0, 255)
    return Image.fromarray(a.astype("uint8"), "RGBA" if a.shape[2] == 4 else "RGB")


def looks_texty(photo) -> bool:
    """A UI/text screenshot by its pixels: lots of small sharp high-contrast edges on a flat, dark or light ground."""
    import numpy as np
    from PIL import ImageFilter
    g = photo.convert("L").resize((480, round(480 * photo.height / max(1, photo.width))))
    e = np.asarray(g.filter(ImageFilter.FIND_EDGES)).astype("float32")
    a = np.asarray(g).astype("float32")
    flat = np.mean(np.abs(a - np.median(a)) < 18)
    return bool(np.mean(e > 80) > 0.06 and flat > 0.45)


def good_cutout(path) -> bool:
    """Reject a broken cut-out (specks and fragments, or almost nothing): most of it must be one solid piece."""
    import numpy as np
    from PIL import Image
    try:
        al = Image.open(path).convert("RGBA").split()[3]
    except Exception:
        return False
    bb = al.getbbox()
    if not bb:
        return False
    sm = al.crop(bb).resize((64, 64))
    m = np.asarray(sm) > 128
    total = int(m.sum())
    if total < 64 * 64 * 0.12:  # a sliver or a scatter of dust in its box
        return False
    seen = np.zeros_like(m)
    best = 0
    for y0, x0 in zip(*np.nonzero(m)):
        if seen[y0, x0]:
            continue
        stack, n = [(y0, x0)], 0
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            n += 1
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < 64 and 0 <= xx < 64 and m[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    stack.append((yy, xx))
        best = max(best, n)
    return best >= 0.8 * total


def _lift(layer, target=125):
    """Brighten a dark subject so it reads as the lit star of the picture (keeps its alpha)."""
    import numpy as np
    from PIL import Image
    a = np.asarray(layer).astype("float32")
    m = a[..., 3] > 128 if a.shape[2] == 4 else np.ones(a.shape[:2], bool)
    if not m.any():
        return layer
    lum = (a[..., :3][m] @ np.array([0.299, 0.587, 0.114])).mean()
    if lum >= target:
        return layer
    gain = min(1.9, target / max(lum, 1))
    g = 1 / (1 + 0.6 * (gain - 1))  # lift the shadows with a gamma more than a flat gain
    a[..., :3] = np.clip(255 * (a[..., :3] / 255) ** g * (1 + 0.25 * (gain - 1)), 0, 255)
    return Image.fromarray(a.astype("uint8"), "RGBA" if a.shape[2] == 4 else "RGB")


def _subject_layer(photo, cutout_path, box, w_max, h_max):
    """The subject as an RGBA layer no bigger than w_max x h_max: the cut-out when there is one, otherwise the photo
    cropped around the subject with an oval soft edge."""
    from PIL import Image
    if cutout_path:
        sub = Image.open(cutout_path).convert("RGBA")
        bb = sub.split()[3].getbbox()
        if bb:
            sub = sub.crop(bb)
    else:
        l, t, r, b = box if isinstance(box, (list, tuple)) and len(box) == 4 else (0.15, 0.05, 0.85, 0.95)
        try:
            l, t, r, b = (min(max(float(v), 0), 1) for v in (l, t, r, b))
        except Exception:
            l, t, r, b = 0.15, 0.05, 0.85, 0.95
        if r - l < 0.2 or b - t < 0.2:
            l, t, r, b = 0.1, 0.05, 0.9, 0.95
        pw, ph = photo.size
        pad = 0.12
        crop = photo.crop((round(max(0, l - pad) * pw), round(max(0, t - pad) * ph),
                           round(min(1, r + pad) * pw), round(min(1, b + pad) * ph))).convert("RGBA")
        crop.putalpha(soft_mask(crop.width, crop.height, top=0.12, bottom=0.3, sides=0.22, oval=True))
        sub = crop
    k = min(w_max / sub.width, h_max / sub.height)
    return sub.resize((max(1, round(sub.width * k)), max(1, round(sub.height * k))), Image.LANCZOS)


def compose(photos: list, plan: dict, seen: list, cutouts: dict, dest: Path, title_room: bool = True) -> Path:
    """photos: PIL RGB images; plan from clean_plan; seen: the vision notes (for subject boxes); cutouts: index ->
    RGBA cut-out path. Writes the poster to dest."""
    from PIL import Image, ImageEnhance, ImageFilter, ImageStat
    roles = plan["roles"]
    idx = {r: [i for i, x in enumerate(roles) if x == r] for r in ROLES}
    hero = idx["hero"][0]
    box = lambda i: (seen[i] or {}).get("subject_box") if i < len(seen) else None  # noqa: E731

    # 1. the backdrop: its photo, or a darkened, blurred, enlarged copy of the scene or the hero
    src = idx["backdrop"][0] if idx["backdrop"] else (idx["scene"][0] if idx["scene"] else hero)
    back = cover(photos[src], W, H, (0.5, 0.4))
    blur = (22 if plan.get("texty", [False] * len(roles))[src] else 3) if idx["backdrop"] else 18
    back = back.filter(ImageFilter.GaussianBlur(blur))
    back = ImageEnhance.Brightness(back).enhance(0.7 if idx["backdrop"] else 0.45)
    canvas = back.convert("RGBA")
    tint = tuple(int(v) for v in ImageStat.Stat(back).mean)

    # 2. side characters and moments, behind the hero, at the poster's middle height
    sides = plan.get("sides") or []
    for k, i in enumerate(idx["side"]):
        side = sides[k] if k < len(sides) else ("left" if k % 2 == 0 else "right")
        row = k // 2
        layer = _subject_layer(photos[i], cutouts.get(i), box(i), int(W * 0.56), int(H * (0.42 - 0.06 * row)))
        layer = _match(layer, tint, 0.3)
        a = layer.split()[3]
        layer.putalpha(fade_bottom(a, 0.6))
        x = round(W * 0.02) if side == "left" else W - layer.width - round(W * 0.02)
        y = round(H * (0.30 + 0.14 * row))
        canvas.alpha_composite(layer, (max(0, x), min(H - layer.height, y)))

    # 3. the action scene along the bottom, fading up into the poster
    for i in idx["scene"]:
        sh = round(H * 0.36)
        scene = cover(photos[i], W, sh, (0.5, 0.55)).convert("RGBA")
        scene.putalpha(soft_mask(W, sh, top=0.55, bottom=0.0, sides=0.0))
        canvas.alpha_composite(_match(scene, tint, 0.2), (0, H - sh - (round(H * 0.1) if title_room else 0)))

    # 4. the hero: huge, top and centre, melting into everything below
    layer = _subject_layer(photos[hero], cutouts.get(hero), box(hero), int(W * 0.96), int(H * 0.66))
    layer = _lift(_match(layer, tint, 0.12))
    layer.putalpha(fade_bottom(layer.split()[3], 0.62))
    glow = Image.new("RGBA", layer.size, (255, 230, 200, 0))
    glow.putalpha(layer.split()[3].filter(ImageFilter.GaussianBlur(W / 50)).point(lambda v: v // 3))
    x, y = (W - layer.width) // 2, round(H * 0.03)
    canvas.alpha_composite(glow, (x, y))
    canvas.alpha_composite(layer, (x, y))

    # 5. room for a title at the bottom: a dark fade
    if title_room:
        import numpy as np
        yy = np.linspace(0, 1, H)[:, None]
        dark = np.clip((yy - 0.8) / 0.2, 0, 1) * 0.85
        shade = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        shade.putalpha(Image.fromarray((np.repeat(dark, W, 1) * 255).astype("uint8"), "L"))
        canvas.alpha_composite(shade)

    out = grade(canvas.convert("RGB"), plan.get("grade", "teal_orange"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.save(dest, "PNG")
    return dest


def compose_wide(photos: list, plan: dict, seen: list, cutouts: dict, dest: Path, title_room: bool = True) -> Path:
    """The 16:9 thumbnail version: hero big on the right, side moments behind it, the action scene along the bottom,
    and (with title_room) the left side darkened for the lettering."""
    from PIL import Image, ImageEnhance, ImageFilter, ImageStat
    import numpy as np
    w, h = TW, TH
    roles = plan["roles"]
    idx = {r: [i for i, x in enumerate(roles) if x == r] for r in ROLES}
    hero = idx["hero"][0]
    box = lambda i: (seen[i] or {}).get("subject_box") if i < len(seen) else None  # noqa: E731

    src = idx["backdrop"][0] if idx["backdrop"] else (idx["scene"][0] if idx["scene"] else hero)
    texty = plan.get("texty", [False] * len(roles))
    back = cover(photos[src], w, h, (0.5, 0.45)).filter(
        ImageFilter.GaussianBlur((20 if texty[src] else 4) if idx["backdrop"] else 14))
    back = ImageEnhance.Brightness(back).enhance(0.7 if idx["backdrop"] else 0.45)
    canvas = back.convert("RGBA")
    tint = tuple(int(v) for v in ImageStat.Stat(back).mean)

    # side moments: a row behind the hero, filling the middle and left
    for k, i in enumerate(idx["side"]):
        layer = _subject_layer(photos[i], cutouts.get(i), box(i), int(w * 0.42), int(h * 0.78))
        layer = _match(layer, tint, 0.3)
        layer.putalpha(fade_bottom(layer.split()[3], 0.6))
        cx = w * (0.42 - 0.17 * (k % 3)) if title_room else w * (0.18 + 0.64 * (k % 2))
        x = int(min(max(0, cx - layer.width / 2), w - layer.width))
        canvas.alpha_composite(layer, (x, h - layer.height - round(h * 0.08)))

    # the action scene along the bottom
    for i in idx["scene"]:
        sh = round(h * 0.45)
        scene = cover(photos[i], w, sh, (0.5, 0.55)).convert("RGBA")
        scene.putalpha(soft_mask(w, sh, top=0.6, bottom=0.0, sides=0.0))
        canvas.alpha_composite(_match(scene, tint, 0.2), (0, h - sh))

    # the hero: big, on the right (centred if there's no title), running off the bottom edge
    layer = _subject_layer(photos[hero], cutouts.get(hero), box(hero), int(w * (0.58 if title_room else 0.7)), int(h * 1.0))
    layer = _lift(_match(layer, tint, 0.12), 135)
    layer.putalpha(fade_bottom(layer.split()[3], 0.85))
    glow = Image.new("RGBA", layer.size, (255, 230, 200, 0))
    glow.putalpha(layer.split()[3].filter(ImageFilter.GaussianBlur(w / 60)).point(lambda v: v // 3))
    x = (w - layer.width - round(w * 0.02)) if title_room else (w - layer.width) // 2
    y = h - layer.height
    canvas.alpha_composite(glow, (x, y))
    canvas.alpha_composite(layer, (x, y))

    if title_room:  # darken the left for the words
        xx = np.linspace(0, 1, w)[None, :]
        dark = np.clip((0.5 - xx) / 0.5, 0, 1) * 0.6
        shade = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        shade.putalpha(Image.fromarray((np.repeat(dark, h, 0) * 255).astype("uint8"), "L"))
        canvas.alpha_composite(shade)

    out = grade(canvas.convert("RGB"), plan.get("grade", "teal_orange"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.save(dest, "PNG")
    return dest


# ---------------------------------------------------------------- the solver

class MontageSolver:
    name = "montage"

    def __init__(self, llm=None, cut=None, look=None):
        self.llm = llm
        self.cut = cut        # path -> cut-out PNG path (default: cutout.cut)
        self.look = look      # (path, ask) -> text (default: the vision model)

    def _llm_ok(self):
        try:
            return self.llm is not None and self.llm.available()
        except Exception:
            return False

    def see(self, paths, say) -> list:
        out = []
        look = self.look
        if look is None and self._llm_ok():
            from .solvers.vision import VisionSolver
            v = VisionSolver(self.llm)
            look = lambda p, ask: v.describe([{"kind": "image", "path": Path(p), "name": Path(p).name}], say, ask=ask)  # noqa: E731
        for i, p in enumerate(paths, 1):
            say(f"studying photo {i} of {len(paths)}")
            try:
                d = _json(look(p, SEE)) if look else {}
            except Exception as e:
                if e.__class__.__name__ == "Cancelled":
                    raise
                d = {}
            out.append(d)
        return out

    def direct(self, question, seen, say) -> dict:
        raw = {}
        if self._llm_ok():
            say("art-directing the poster")
            listing = "\n".join(f"Photo {i}: {json.dumps(s)}" for i, s in enumerate(seen, 1))
            try:
                raw = _json(self.llm.generate(f"User's request: {question}\n\nThe photos:\n{listing}",
                                              system=DIRECTOR, temperature=0.3))
            except Exception:
                raw = {}
        return clean_plan(raw, seen)

    def solve(self, question, paths, on_status=None, title_room=True, wide=None, hero=None):
        from .core import Answer
        from . import imagegen
        say = on_status or (lambda m: None)
        paths = [str(p) for p in paths][:6]
        seen = self.see(paths, say)
        photos = [_upright(p) for p in paths]
        for i, ph in enumerate(photos):  # trust the pixels too: a menu/briefing screenshot is never the star
            try:
                if looks_texty(ph):
                    seen[i] = dict(seen[i] or {}, text_heavy=True)
            except Exception:
                pass
        plan = self.direct(question, seen, say)
        plan["texty"] = [bool((s or {}).get("text_heavy")) or (s or {}).get("kind") == "screenshot" for s in seen]
        wide = wants_wide(question) if wide is None else wide
        if hero is not None and 0 <= hero < len(plan["roles"]) and plan["roles"][hero] != "hero":
            old = plan["roles"].index("hero")  # the user's own photo ("me") leads
            plan["roles"][old], plan["roles"][hero] = plan["roles"][hero], "hero"
            if plan["roles"][old] == "side" and plan["roles"].count("side") > len(plan["sides"]):
                plan["sides"].append("left")
            plan["cut_out"][hero] = True
        cutouts, notes = {}, []
        cut = self.cut
        if cut is None:
            from . import cutout
            cut = lambda p: cutout.cut(p, on_status)  # noqa: E731
        for i, (role, c) in enumerate(zip(plan["roles"], plan["cut_out"])):
            if c and role in ("hero", "side"):
                say(f"cutting out the subject of photo {i + 1}")
                try:
                    c_path = cut(paths[i])
                    if good_cutout(c_path):
                        cutouts[i] = c_path
                    else:
                        notes.append(f"The cut-out of photo {i + 1} came out broken (bits and specks), so I used a "
                                     "soft-edged crop of it instead.")
                except Exception as e:
                    if e.__class__.__name__ == "Cancelled":
                        raise
                    notes.append(f"Couldn't cut out photo {i + 1} ({e}); blended it with soft edges instead.")
        say("compositing the poster")
        dest = imagegen.images_dir() / f"oracle-{'thumb' if wide else 'poster'}-{time.strftime('%Y%m%d-%H%M%S')}.png"
        try:
            (compose_wide if wide else compose)(photos, plan, seen, cutouts, dest, title_room)
        except Exception as e:
            return Answer(f"I couldn't build the poster: {e}", self.name, 0.0, notes, meta={"kind": "unknown"})
        names = {"hero": "the hero, biggest and in front", "backdrop": "the backdrop", "side": "a side moment",
                 "scene": "the action scene along the bottom"}
        trace = ["What I saw in each photo:"] + [
            f"{i}. {(s.get('what') or s.get('subject') or '(the vision model gave no description)')}"
            for i, s in enumerate(seen, 1)]
        trace.append("Layout: " + "; ".join(f"photo {i + 1} is {names[r]}" + (" (cut out)" if i in cutouts else "")
                                           for i, r in enumerate(plan["roles"])) + ".")
        if plan.get("why"):
            trace.append("Art direction: " + plan["why"])
        trace.append(f"Colour grade: {plan['grade'].replace('_', ' & ')}, with glow, vignette and film grain, so the "
                     "photos read as one picture. Your photos are kept as they are, not repainted.")
        return Answer(question, self.name, 0.85, trace + notes, format="image",
                      meta={"kind": "image", "prompt": question, "negative": "", "width": TW if wide else W, "height": TH if wide else H,
                            "images": [{"file": dest.name, "seed": None, "seconds": 0}],
                            "montage": {"roles": plan["roles"], "grade": plan["grade"], "shape": "wide" if wide else "poster",
                                        "about": " | ".join((s or {}).get("what") or (s or {}).get("subject") or ""
                                                            for s in seen if s)[:1500]}})
