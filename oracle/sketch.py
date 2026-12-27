"""Sketch artist: a face (attached photo or a link to one online) -> a prompt that paints that face.

Works like a police composite artist. The vision model studies the face feature by feature and fills in a
feature sheet. The sheet becomes a prompt. Then, like a witness looking at a draft, the vision model compares
a test painting with the original side by side, lists what is off ("nose too narrow, eyes set too close"),
and the prompt is corrected. The best-scoring draft is kept."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

FEATURES = ("overall", "age", "sex", "skin", "face_shape", "forehead", "hair", "eyebrows", "eyes", "nose",
            "cheeks", "mouth", "jaw_chin", "ears", "facial_hair", "marks", "expression", "accessories", "lighting")

STUDY = """You are a veteran forensic composite artist. Study ONLY the face and head in the photo and fill in a
feature sheet precise enough that another artist could draw this exact person without seeing the photo.
Use measurable, comparative language (e.g. "eyes set slightly wide, about one eye-width apart",
"nose long and straight with a narrow bridge and rounded, slightly bulbous tip", "upper lip thinner than lower").
Never write a name; describe only what is visible. One line per feature, exactly in this format:
overall: <head proportions, build of the face, the 3 most distinctive things a witness would remember>
age: <apparent age range>
sex: <man / woman / unclear>
skin: <tone with undertone, texture, freckles, wrinkles, pores>
face_shape: <oval/round/square/heart/long/diamond, width vs length, fullness>
forehead: <height, width, slope, lines>
hair: <colour, length, texture, parting, hairline shape, recession, volume>
eyebrows: <thickness, arch, shape, spacing, colour, tilt>
eyes: <shape, size, spacing, colour, lid type (hooded/monolid/deep-set), tilt, bags, lashes>
nose: <length, bridge width and shape, tip shape, nostril width, any bump or deviation>
cheeks: <cheekbone height and prominence, fullness, dimples>
mouth: <width, lip fullness upper and lower, cupid's bow, corners, teeth if visible>
jaw_chin: <jaw width and angle, chin shape, cleft, double chin>
ears: <size, protrusion, lobes, or "hidden">
facial_hair: <style, density, colour, or "none">
marks: <moles, scars, tattoos, birthmarks with exact position, or "none">
expression: <expression and head angle>
accessories: <glasses, earrings, piercings, hat, or "none">
lighting: <how the face is lit and the camera angle>"""

COMPOSE = """You turn a forensic feature sheet into ONE prompt for a photorealistic image generator (SDXL / Flux).
Order: a close-up portrait photo of a <age> <sex>, then the most distinctive features FIRST, then every other
feature from the sheet, then hair, expression and head angle, then lighting, then camera and quality
(85mm portrait lens, sharp focus on the eyes, natural skin texture, photorealistic). Keep every concrete detail;
drop filler. Comma-separated phrases. Never a name of a real person.
Reply in exactly this format and nothing else:
PROMPT: <the prompt>
NEGATIVE: <comma-separated things to avoid, including features that would be wrong for this face>"""

COMPARE = """You are the witness checking a police sketch. LEFT is the real person. RIGHT is the draft painted from
the prompt below. Compare ONLY the face, feature by feature: face shape, eyes, brows, nose, mouth, jaw and chin,
hair and hairline, skin, age, marks. Ignore clothes, background and photo quality.
Check every line of the dossier, not only the big features.
Then rewrite the prompt so the next draft looks more like LEFT:
- keep what is right; fix what is off with concrete, comparative words;
- put the features that are off FIRST, and give each one a weight like (wide flat nose:1.3), from 1.1 for small
  misses up to 1.5 for features listed as still wrong in earlier drafts;
- keep it under {words} words: drop filler and anything that is not about the face.
Reply in exactly this format:
SCORE: <likeness 1-10, 10 = the same person>
OFF: <each difference as "feature: what is wrong -> what it should be", separated by ; or "nothing">
PROMPT: <the corrected full prompt>
NEGATIVE: <the corrected negative prompt, including the wrong versions of the features that are off>"""

COMPOSE_FULL = """You turn a complete forensic dossier into ONE exhaustive prompt for a photorealistic image generator that
reads long natural-language prompts (FLUX). Every recorded detail must survive: measured proportions, each
feature's shape and size, asymmetries, every mark with its position, skin, hair, expression, head angle, lighting.
Write flowing, precise sentences, most distinctive features first. Nothing about clothes or background beyond
"plain background". Never a name of a real person.
Reply in exactly this format and nothing else:
PROMPT: <the prompt>
NEGATIVE: <comma-separated things to avoid, including the wrong versions of this face's features>"""

# Forensic close-ups: each region is cropped from the face and studied on its own, so nothing is skimmed.
# box = (left, top, right, bottom) as fractions of the face crop; fields are what the artist must record.
REGIONS = {
    "hair": ((0.0, 0.0, 1.0, 0.42), "colour (base, highlights, greys and where), length, texture (straight/wavy/curly/"
             "coily, strand thickness), density, parting (side and exact position), hairline shape (straight/rounded/M/"
             "widow's peak), recession at each temple, how it falls over the forehead and ears, styling, sideburns"),
    "forehead": ((0.1, 0.12, 0.9, 0.45), "height relative to the face, width, slope, brow ridge, horizontal and "
                 "vertical lines (how many, how deep), temple hollows, skin texture, shine"),
    "brows": ((0.05, 0.28, 0.95, 0.52), "each brow: start, peak position, tail, thickness at start and tail, arch "
              "height, angle, density and hair direction, colour vs hair, gap between brows, distance above the eyes, "
              "asymmetry"),
    "eyes": ((0.05, 0.33, 0.95, 0.62), "shape (almond/round/hooded/deep-set/protruding/monolid/downturned/upturned), "
             "canthal tilt, size vs face, spacing in eye-widths, iris colour and pattern, visible white, upper lid "
             "crease and fold, lower lid, lashes, under-eye bags, dark circles, crow's feet, tear trough, asymmetry"),
    "nose": ((0.25, 0.38, 0.75, 0.75), "length vs face, bridge (width, straight/convex/concave, bump, deviation), "
             "depth between the eyes, tip (pointed/rounded/bulbous/upturned/droopy, width, cleft), nostrils (width vs "
             "eye spacing, flare, shape from the front), columella, alar creases, nasolabial folds beside it"),
    "mouth": ((0.15, 0.62, 0.85, 0.88), "width vs the distance between the pupils, upper and lower lip fullness and "
              "ratio, cupid's bow (sharp/soft/flat), philtrum length and depth, lip line, corners (up/down/level), lip "
              "colour, teeth (visible, shape, gaps, colour), lines around the mouth, marionette lines, asymmetry"),
    "jaw": ((0.0, 0.6, 1.0, 1.0), "jaw width vs cheekbones, jaw angle (sharp/soft/rounded), jowls, chin (width, "
            "length, pointed/square/round, projection, cleft, dimple), fullness under the chin, neck"),
    "cheeks": ((0.0, 0.35, 1.0, 0.8), "cheekbone height and prominence, cheek fullness or hollowness, hollows under "
               "the cheekbones, dimples, smile lines, redness, pores, freckles and where"),
    "ears": ((0.0, 0.3, 1.0, 0.72), "each ear: visible or hidden, size vs nose length, protrusion, top level vs "
             "brows, lobe (attached/free, size), shape, piercings"),
    "skin": ((0.15, 0.3, 0.85, 0.85), "exact tone (light/medium/dark with warm/cool/olive undertone), evenness, "
             "texture, pores, wrinkles and where, moles, scars, spots, freckles, stubble shadow, shine, makeup"),
}

REGION = """You are a forensic composite artist recording ONE region of a face for a police dossier: {region}.
The picture is a close-up of that region of the person's face. Record EVERY visible detail, so precisely that
another artist could reproduce this region of this exact person blind. Use measurable, comparative language
(fractions, "about one eye-width", "slightly wider than", left/right from the person's own point of view).
Write "not visible" for anything you cannot see; never guess, never write a name.
Record these, one per line as "field: detail": {fields}
Then one line "distinctive: <what about this region a witness would remember most>"."""

AUDIT = """You are the senior forensic artist checking a junior's dossier against the photo. Go through the photo
feature by feature. For every line that is wrong, vague, or missing a visible detail, write a corrected line in the
same "key: detail" format with the SAME key. Add lines for anything visible that is not recorded (key "extra.<what>").
Write ONLY the corrected or added lines. If everything is exact, write "none"."""

PROPORTIONS = r"""
import json, sys
job = json.load(open(sys.argv[1], encoding="utf-8"))
import cv2
det = cv2.FaceDetectorYN.create(job["detector"], "", (320, 320), 0.6, 0.3, 50)
img = cv2.imread(job["image"])
out = None
if img is not None:
    det.setInputSize((img.shape[1], img.shape[0]))
    _, f = det.detect(img)
    if f is not None and len(f):
        f = max(f, key=lambda r: r[2] * r[3])
        out = [float(x) for x in f[:14]]
json.dump(out, open(job["out"], "w"))
"""


def measure(lm) -> list:
    """Face proportions measured from YuNet's box and 5 landmarks [x, y, w, h, eye, eye, nose, mouth, mouth]
    -> plain phrases a prompt can use. Ratios, so they hold at any photo size."""
    import math
    if not lm or len(lm) < 14:
        return []
    e1, e2, no, m1, m2 = [(lm[i], lm[i + 1]) for i in range(4, 14, 2)]
    eyes = math.dist(e1, e2)
    if eyes < 1:
        return []
    mid_e = ((e1[0] + e2[0]) / 2, (e1[1] + e2[1]) / 2)
    out = []
    roll = math.degrees(math.atan2(e2[1] - e1[1], e2[0] - e1[0]))
    if abs(roll) > 4:
        out.append(f"head tilted about {abs(round(roll))} degrees")
    off = (no[0] - mid_e[0]) / eyes
    out.append("facing the camera straight on" if abs(off) < 0.08 else
               f"head turned {'slightly ' if abs(off) < 0.2 else ''}to one side")
    # Only landmark-to-landmark ratios: the face box is too loose to measure width or chin length reliably.
    mw = math.dist(m1, m2) / eyes
    out.append("wide mouth, wider than the distance between the pupils" if mw > 1.02 else
               "small, narrow mouth" if mw < 0.78 else "")
    nl = math.dist(mid_e, no) / eyes
    out.append("long nose" if nl > 0.68 else "short nose" if nl < 0.46 else "")
    return [t for t in out if t]


def proportions(face, progress=None) -> list:
    """Measure the face from landmarks; [] if the measurer can't run here."""
    try:
        from . import enhance, imagegen
        det = enhance._ensure_detector(progress)
        if not det.exists():
            imagegen.download(YUNET_HF, det, progress, "downloading the face finder")
        out = imagegen.images_dir() / "work" / f"measure-{time.time_ns()}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        enhance._run_worker(PROPORTIONS, "measure", {"detector": str(det), "image": str(face), "out": str(out)},
                            progress, "measuring the face")
        lm = json.loads(out.read_text())
        out.unlink(missing_ok=True)
        return measure(lm)
    except Exception:
        return []


def region_crop(face: Path, box: tuple, name: str) -> Path:
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(face)).convert("RGB")
    W, H = im.size
    l, t = int(box[0] * W), int(box[1] * H)
    c = im.crop((l, t, max(l + 8, int(box[2] * W)), max(t + 8, int(box[3] * H))))
    if c.width < 768:
        c = c.resize((768, round(768 * c.height / c.width)), Image.LANCZOS)
    out = face.parent / f"{face.stem}.{name}.jpg"
    c.save(out, quality=94)
    return out


def parse_lines(raw: str, prefix: str = "") -> dict:
    """'field: detail' lines -> {prefix.field: detail}, skipping what wasn't visible."""
    out = {}
    for line in (raw or "").splitlines():
        m = re.match(r"\s*[-*]?\s*\**([A-Za-z][A-Za-z_. ()'/-]{1,40}?)\**\s*:\s*(.+)", line)
        if m and not re.match(r"(not visible|n/?a|none visible|unknown)\.?$", m.group(2).strip(), re.I):
            k = m.group(1).strip().lower().replace(" ", "_")
            out[f"{prefix}.{k}" if prefix and not k.startswith(prefix + ".") else k] = m.group(2).strip()
    return out


LIKENESS_WORKER = r'''
import json, sys
job = json.load(open(sys.argv[1], encoding="utf-8"))
import cv2
det = cv2.FaceDetectorYN.create(job["detector"], "", (320, 320), 0.6, 0.3, 50)
rec = cv2.FaceRecognizerSF.create(job["recognizer"], "")
def feat(path):
    img = cv2.imread(path)
    if img is None:
        return None
    s = 1024 / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s)
    det.setInputSize((img.shape[1], img.shape[0]))
    _, f = det.detect(img)
    if f is None or not len(f):
        return None
    f = max(f, key=lambda r: r[2] * r[3])
    return rec.feature(rec.alignCrop(img, f))
ref = feat(job["ref"])
sims = []
for p in job["drafts"]:
    d = feat(p) if ref is not None else None
    sims.append(None if d is None else float(rec.match(ref, d, cv2.FaceRecognizerSF_FR_COSINE)))
json.dump({"ref": ref is not None, "sims": sims}, open(job["out"], "w"))
'''
SFACE_URL = os.environ.get("ORACLE_SFACE_URL", "https://huggingface.co/opencv/face_recognition_sface/resolve/main/"
                           "face_recognition_sface_2021dec.onnx")
YUNET_HF = "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
SAME_PERSON = 0.363  # SFace's cosine threshold for "same person"


def sim_to_score(sim):
    """Face-recognition cosine similarity -> likeness out of 10 (0.36, the same-person line, is about 6)."""
    return None if sim is None else round(max(0.0, min(10.0, sim / 0.6 * 10)), 1)


def likeness(ref, drafts: list, progress=None):
    """Face-recognition likeness of each draft to the reference face, out of 10 (None where no face was found).
    Returns None if the face matcher can't run here."""
    try:
        from . import enhance, imagegen
        det = enhance._ensure_detector(progress)
        if not det.exists():
            imagegen.download(YUNET_HF, det, progress, "downloading the face finder")
        rec = enhance._assets() / "face_recognition_sface_2021dec.onnx"
        if not rec.exists():
            imagegen.download(SFACE_URL, rec, progress, "downloading the face matcher (one time)")
        out = imagegen.images_dir() / "work" / f"likeness-{time.time_ns()}.json"
        enhance._run_worker(LIKENESS_WORKER, "likeness", {"detector": str(det), "recognizer": str(rec), "ref": str(ref),
                                                          "drafts": [str(d) for d in drafts], "out": str(out)},
                            progress, "matching faces")
        r = json.loads(out.read_text())
        out.unlink(missing_ok=True)
        return [sim_to_score(x) for x in r["sims"]] if r["ref"] else None
    except Exception:
        return None


WEIGHT = re.compile(r"\(([^():]+):\s*\d+(?:\.\d+)?\)")


def unweight(prompt: str) -> str:
    """(wide nose:1.3) -> wide nose, for models that read weights as words (FLUX, Qwen)."""
    return WEIGHT.sub(r"\1", prompt)


def tighten(prompt: str, words: int) -> str:
    """Keep whole comma phrases, in order, up to the word budget (SDXL reads ~75 tokens clearly)."""
    out, n = [], 0
    for ph in [x.strip() for x in prompt.split(",") if x.strip()]:
        k = len(ph.split())
        if n + k > words and out:
            break
        out.append(ph)
        n += k
    return ", ".join(out)


LONG_PROMPT = ("flux-dev", "qwen-image", "z-image-turbo", "flux-schnell")


def pick_model(listing: dict) -> dict:
    """The sketch is a long forensic prompt, so it is painted with a model that reads all of it: FLUX dev, then
    Qwen-Image, then FLUX schnell, installed ones first; if none is installed, FLUX dev (it downloads once).
    Only when the listing has no long-prompt model at all does it fall back to SDXL (see short_model)."""
    by = {m["id"]: m for m in listing.get("models", [])}
    for k in LONG_PROMPT:
        if k in by and by[k].get("installed", True):
            return by[k]
    for k in LONG_PROMPT:
        if k in by:
            return by[k]
    return short_model(listing)


def long_prompt(m: dict) -> bool:
    return (m.get("arch") in ("flux", "qwen", "zimage")) or str(m.get("id") or "") in LONG_PROMPT


def short_model(listing: dict) -> dict:
    """Fallback only: the most photoreal installed SDXL model (77-token prompts, so the dossier gets cut)."""
    ms = [m for m in listing.get("models", []) if m.get("installed")]
    by = {m["id"]: m for m in ms}
    real = re.compile(r"real|photo|juggernaut|epic|lustify|cyberreal|dreamshaper|zavy|halcyon|copax|ultra", re.I)
    for m in ms:
        if m.get("arch") == "sdxl" and m.get("preset") in ("sdxl", "lightning") and real.search(m.get("name", "") + m["id"]) and not m.get("builtin"):
            return m
    d = by.get(listing.get("default"))
    if d and d.get("preset") not in ("illustrious", "pony") and not long_prompt(d):
        return d
    return by.get("sdxl-lightning") or {"id": None, "arch": "sdxl", "preset": "lightning"}


IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")


KONTEXT_BOOST = ("A brand-new photorealistic portrait photograph, not a copy of either reference. The person is the "
                 "man or woman from the second reference image: keep their exact identity, face shape, eyes, brows, "
                 "nose, mouth, jaw, skin, hairline and every mark. Use the first reference only for pose, framing and "
                 "lighting. Sharp focus on the eyes, natural skin texture. The face in full detail: {desc}")


QWEN_BOOST = ("A brand-new photorealistic portrait photograph, not a copy of either picture. The person is the one in "
              "Picture 2: keep their exact identity, face shape, eyes, brows, nose, mouth, jaw, skin, hairline and every "
              "mark. Use Picture 1 only for pose, framing and lighting. Sharp focus on the eyes, natural skin texture. "
              "The face in full detail: {desc}")


def sdxl_model(listing: dict) -> dict:
    """The most photoreal installed SDXL model (Likeness boost needs SDXL for the face adapter)."""
    m = short_model({**listing, "models": [x for x in listing.get("models", []) if x.get("arch") == "sdxl"]})
    return m if m.get("arch") == "sdxl" else {"id": None, "arch": "sdxl", "preset": "lightning"}


def is_copy(path, others, limit: float = 8.0) -> bool:
    """True when a painting is (a stretched or squeezed copy of) one of the given pictures."""
    from .imageedit import changed
    for o in others or ():
        if o and 0 <= changed(Path(o), Path(path)) < limit:
            return True
    return False


def boost(face, prompt: str, negative: str, paint_ref, seed: int, tries: int = 4, on_status=None,
          match="default", strengths=(0.55, 0.7, 0.85), copies=()) -> dict:
    """Likeness boost: paint the sketch's prompt with the real face fed straight into the model (IP-Adapter Face),
    on the best draft's seed, at a few face strengths; keep the draft face recognition rates closest.
    paint_ref(prompt, negative, seed, strength) -> path. Returns {best, score, strength, drafts}."""
    say = on_status or (lambda m: None)
    shots = []
    for j in range(max(1, tries)):
        st = strengths[j % len(strengths)]
        say(f"likeness boost: painting {j + 1} of {tries} with the real face (strength {st})")
        try:
            p = paint_ref(prompt, negative, seed + j // len(strengths), st)
        except Exception as e:
            if e.__class__.__name__ == "Cancelled":
                raise
            say(f"couldn't paint ({str(e)[:120]})")
            p = None
        if p and is_copy(p, copies):
            say("that one came back as a copy of an existing picture; discarding it")
            p = None
        if p:
            shots.append((str(p), st, seed + j // len(strengths)))
    if not shots:
        raise RuntimeError("the painter only gave back copies of the existing pictures" if copies
                           else "no picture could be painted from the real face")
    say("likeness boost: matching the faces")
    match = likeness if match == "default" else match
    scores = match(face, [s[0] for s in shots], on_status) if match else None
    scores = scores or [None] * len(shots)
    k = max(range(len(shots)), key=lambda n: scores[n] if scores[n] is not None else -1)
    return {"best": shots[k][0], "score": scores[k], "prompt": prompt, "strength": shots[k][1], "seed": shots[k][2],
            "drafts": [{"path": s[0], "strength": s[1], "seed": s[2], "score": scores[n]} for n, s in enumerate(shots)]}


def find_url(text: str) -> str:
    m = re.search(r"https?://[^\s<>\"']+", text or "")
    return m.group(0).rstrip(").,;]") if m else ""


def _get(url: str, timeout: int = 30) -> tuple:
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ORACLE sketch artist)",
                                               "Accept": "image/*,text/html;q=0.9,*/*;q=0.5"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.headers.get("Content-Type", ""), r.read(25_000_000), r.geturl()


def page_image(html: str, base: str) -> str:
    """The main picture of a web page: its og:image / twitter:image, else the first big <img>."""
    from urllib.parse import urljoin
    for pat in (r'<meta[^>]+(?:property|name)=["\'](?:og:image(?::secure_url)?|twitter:image)["\'][^>]*content=["\']([^"\']+)',
                r'<meta[^>]+content=["\']([^"\']+)["\'][^>]*(?:property|name)=["\'](?:og:image|twitter:image)["\']',
                r'<img[^>]+src=["\']([^"\']+\.(?:jpe?g|png|webp)[^"\']*)'):
        m = re.search(pat, html, re.I)
        if m:
            return urljoin(base, m.group(1).replace("&amp;", "&"))
    return ""


def fetch(url: str, dest_dir: Path) -> Path:
    """Download the picture at url (or the main picture of the page at url)."""
    ctype, data, final = _get(url)
    if not ctype.startswith("image/"):
        img = page_image(data.decode("utf-8", "replace"), final)
        if not img:
            raise ValueError("I couldn't find a picture on that page. Paste a link straight to the image, or attach it.")
        ctype, data, final = _get(img)
        if not ctype.startswith("image/"):
            raise ValueError("That link isn't a picture. Paste a link straight to the image, or attach it.")
    ext = "." + (ctype.split("/")[1].split(";")[0].replace("jpeg", "jpg") or "jpg")
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / f"sketch-source-{time.time_ns()}{ext if ext in IMG_EXT else '.jpg'}"
    out.write_bytes(data)
    return out


def face_crop(path: Path, progress=None) -> Path:
    """A close crop of the biggest face, so the vision model sees the features up close. Whole picture if no face."""
    try:
        from . import enhance
        faces = enhance.find_faces(path, progress)
        if not faces:
            return path
        from PIL import Image, ImageOps
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        f = faces[0]
        cx, cy, s = f["x"] + f["w"] / 2, f["y"] + f["h"] / 2, max(f["w"], f["h"]) * 1.0
        box = (max(0, int(cx - s)), max(0, int(cy - s * 1.15)), min(im.width, int(cx + s)), min(im.height, int(cy + s * 0.95)))
        crop = im.crop(box)
        if crop.width < 512:
            crop = crop.resize((512, round(512 * crop.height / crop.width)), Image.LANCZOS)
        out = path.parent / (path.stem + ".face.jpg")
        crop.save(out, quality=94)
        return out
    except Exception:
        return path


def parse_sheet(raw: str) -> dict:
    sheet = {}
    for line in (raw or "").splitlines():
        m = re.match(r"\s*[-*]?\s*\**([a-z_ ]+?)\**\s*:\s*(.+)", line, re.I)
        if m:
            k = m.group(1).strip().lower().replace(" ", "_")
            if k in FEATURES:
                sheet[k] = m.group(2).strip()
    return sheet


def parse_compare(raw: str) -> dict:
    from .reprompt import parse
    m = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", raw or "", re.I)
    off = re.search(r"OFF:\s*(.+?)(?:\n\s*PROMPT:|$)", raw or "", re.S | re.I)
    p = re.search(r"PROMPT:.*", raw or "", re.S | re.I)
    out = parse(p.group(0)) if p else {"prompt": "", "negative": ""}
    out["score"] = min(10.0, float(m.group(1))) if m else 0.0
    out["off"] = [x.strip() for x in re.split(r";|\n", off.group(1)) if x.strip() and x.strip().lower() != "nothing"] if off else []
    return out


def side_by_side(a: Path, b: Path, dest: Path) -> Path:
    from PIL import Image, ImageOps
    ims = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in (a, b)]
    h = 768
    ims = [i.resize((round(i.width * h / i.height), h)) for i in ims]
    out = Image.new("RGB", (ims[0].width + ims[1].width + 16, h), "white")
    out.paste(ims[0], (0, 0))
    out.paste(ims[1], (ims[0].width + 16, 0))
    out.save(dest, quality=92)
    return dest


def sheet_text(sheet: dict) -> str:
    return "\n".join(f"{k}: {v}" for k, v in sheet.items())


def study(face, llm, model, hint: str = "", say=lambda m: None, deep: bool = True) -> dict:
    """The forensic dossier: the overview sheet, a close-up study of every region, measured proportions,
    and (deep) a senior artist's audit that corrects and fills it in."""
    from . import attachments
    extra = f" The user adds: {hint}" if hint else ""
    sheet = parse_sheet(llm.generate("Fill in the feature sheet for this face." + extra, system=STUDY, model=model,
                                     temperature=0.1, images=[attachments.vision_image(face)]))
    if len(sheet) < 5:
        return sheet
    for n, (name, (box, fields)) in enumerate(REGIONS.items(), 1):
        say(f"close-up {n} of {len(REGIONS)}: studying the {name}")
        try:
            crop = region_crop(Path(face), box, name)
            sheet.update(parse_lines(llm.generate(f"Record the {name} of this person." + extra,
                                                  system=REGION.format(region=name, fields=fields), model=model,
                                                  temperature=0.1, images=[attachments.vision_image(crop)]), name))
        except Exception as e:
            if e.__class__.__name__ == "Cancelled":
                raise
    say("measuring the proportions")
    for i, t in enumerate(proportions(face)):
        sheet[f"measured.{i + 1}"] = t
    if deep:
        say("auditing the dossier against the photo")
        fix = llm.generate("Dossier:\n" + sheet_text(sheet), system=AUDIT, model=model, temperature=0.1,
                           images=[attachments.vision_image(face)])
        if fix and fix.strip().lower() not in ("none", "none."):
            sheet.update(parse_lines(fix))
    return sheet


def run(path, llm, hint: str = "", rounds: int = 2, paint=None, on_status=None, per_round: int = 1,
        words: int = 70, weights: bool = True, match=likeness, deep: bool = True) -> dict:
    """paint(prompt, negative, seed) -> path of a test painting (None/0 rounds: just write the prompt).
    Every round paints per_round drafts on the SAME seeds, so a better score means a better prompt, not luck.
    Drafts are scored by face recognition when it can run here, else by the vision model.
    Returns {sheet, prompt, negative, score, off, best, drafts, face, seed, scorer}."""
    import random
    from . import attachments, setup, adult
    say = on_status or (lambda m: None)
    if llm is None:
        raise RuntimeError("no language model")
    model = setup.recommended_vision_model()
    if getattr(llm, "auto_setup", True):
        setup.ensure_llm(model, on_status)
    path = Path(path)
    say("finding the face")
    face = face_crop(path, on_status)
    say("studying the face feature by feature")
    sheet = study(face, llm, model, hint, say, deep=deep)
    if len(sheet) < 5:
        raise ValueError("I couldn't make out a face in that picture. Try a clearer, closer photo.")
    if sheet.get("age") and re.search(r"\b(child|kid|teen|minor|infant|baby|toddler|boy|girl|1[0-7]\b|[1-9]\s*-\s*1[0-7])",
                                      sheet["age"], re.I) and adult.enabled():
        raise adult.Refused("This looks like someone under 18, so ORACLE won't sketch them with adult content on.")
    say("writing the prompt")
    from .reprompt import parse
    fit = (lambda p: tighten(p, words)) if words else (lambda p: p)
    style = (lambda p: p) if weights else unweight
    full = parse(llm.generate("Forensic dossier:\n" + sheet_text(sheet), system=COMPOSE_FULL, model=model,
                              temperature=0.2))
    cur = parse(llm.generate("Forensic dossier:\n" + sheet_text(sheet) + f"\n\nKeep the prompt under {words} words.",
                             system=COMPOSE, model=model, temperature=0.2)) if words else dict(full)
    cur["prompt"] = fit(style(cur["prompt"]))
    seed = random.randint(1, 2**31 - 1)
    best, drafts, misses, scorer = {**cur, "score": 0.0, "off": []}, [], {}, "vision"
    for i in range(rounds if paint else 0):
        shots = []
        for j in range(max(1, per_round)):
            say(f"round {i + 1} of {rounds}: painting draft {j + 1} of {per_round}")
            try:
                p = paint(cur["prompt"], cur["negative"], seed + j)
            except Exception as e:
                if e.__class__.__name__ == "Cancelled":
                    raise
                say(f"couldn't paint a draft ({str(e)[:100]})")
                p = None
            if p:
                shots.append(str(p))
        if not shots:
            break
        say(f"round {i + 1}: matching the faces")
        scores = match(face, shots, on_status) if match else None
        if scores and any(x is not None for x in scores):
            scorer = "face"
            k = max(range(len(shots)), key=lambda n: scores[n] if scores[n] is not None else -1)
        else:
            scores, k = None, 0
        top = shots[k]
        say(f"round {i + 1}: comparing the best draft with the photo")
        pair = side_by_side(face, Path(top), Path(top).with_suffix(".compare.jpg"))
        still = "; ".join(f"{f} (wrong {n} times)" for f, n in sorted(misses.items(), key=lambda x: -x[1]) if n)
        res = parse_compare(llm.generate(
            f"Prompt used for RIGHT:\n{cur['prompt']}\n\nForensic dossier of LEFT:\n" + sheet_text(sheet)
            + (f"\n\nStill wrong in earlier drafts: {still}" if still else ""),
            system=COMPARE.replace("{words}", str(words or 200)), model=model, temperature=0.1, images=[str(pair)]))
        score = scores[k] if scores else res["score"]
        for o in res["off"]:
            f = o.split(":")[0].strip().lower()
            misses[f] = misses.get(f, 0) + 1
        for n, sh in enumerate(shots):
            drafts.append({"path": sh, "round": i + 1, "seed": seed + n, "prompt": cur["prompt"], "negative": cur["negative"],
                           "score": (scores[n] if scores else (score if n == k else None)),
                           "off": res["off"] if n == k else []})
        if score is not None and (score > best["score"] or not best.get("path")):
            best = {**cur, "score": score, "off": res["off"], "path": top, "seed": seed + k}
        if (score or 0) >= 9.5 or not res["prompt"]:
            break
        cur = {"prompt": fit(style(res["prompt"])), "negative": res["negative"] or cur["negative"]}
    if adult.enabled():
        adult.check(best["prompt"])
    return {"sheet": sheet, "prompt": best["prompt"], "negative": best["negative"], "score": best.get("score", 0.0),
            "off": best.get("off", []), "best": best.get("path"), "drafts": drafts, "face": str(face),
            "seed": best.get("seed"), "scorer": scorer,
            "full_prompt": full.get("prompt", ""), "full_negative": full.get("negative", "")}
