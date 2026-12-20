"""Sketch artist: a face (attached photo or a link to one online) -> a prompt that paints that face.

Works like a police composite artist. The vision model studies the face feature by feature and fills in a
feature sheet. The sheet becomes a prompt. Then, like a witness looking at a draft, the vision model compares
a test painting with the original side by side, lists what is off ("nose too narrow, eyes set too close"),
and the prompt is corrected. The best-scoring draft is kept."""
from __future__ import annotations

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
Reply in exactly this format:
SCORE: <likeness 1-10, 10 = the same person>
OFF: <each difference as "feature: what is wrong -> what it should be", separated by ; or "nothing">
PROMPT: <the corrected full prompt, keeping what is right and fixing what is off>
NEGATIVE: <the corrected negative prompt>"""

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")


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


def run(path, llm, hint: str = "", rounds: int = 2, paint=None, on_status=None) -> dict:
    """paint(prompt, negative) -> path of a test painting, or None to skip the witness rounds.
    Returns {sheet, prompt, negative, score, drafts: [{path, score, off}], best}."""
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
    ask = "Fill in the feature sheet for this face." + (f" The user adds: {hint}" if hint else "")
    sheet = parse_sheet(llm.generate(ask, system=STUDY, model=model, temperature=0.1,
                                     images=[attachments.vision_image(face)]))
    if len(sheet) < 5:
        raise ValueError("I couldn't make out a face in that picture. Try a clearer, closer photo.")
    if sheet.get("age") and re.search(r"\b(child|kid|teen|minor|infant|baby|toddler|boy|girl|1[0-7]\b|[1-9]\s*-\s*1[0-7])",
                                      sheet["age"], re.I) and adult.enabled():
        raise adult.Refused("This looks like someone under 18, so ORACLE won't sketch them with adult content on.")
    say("writing the prompt")
    from .reprompt import parse
    cur = parse(llm.generate("Feature sheet:\n" + sheet_text(sheet), system=COMPOSE, model=model, temperature=0.2))
    cur["score"], cur["off"] = 0.0, []
    best, drafts = dict(cur), []
    for i in range(rounds if paint else 0):
        say(f"painting draft {i + 1} of {rounds}")
        try:
            drawn = paint(cur["prompt"], cur["negative"])
        except Exception as e:
            say(f"couldn't paint a draft ({str(e)[:100]}); keeping the prompt as written")
            break
        if not drawn:
            break
        say(f"comparing draft {i + 1} with the photo")
        pair = side_by_side(face, Path(drawn), Path(drawn).with_suffix(".compare.jpg"))
        res = parse_compare(llm.generate(f"Prompt used for RIGHT:\n{cur['prompt']}\n\nFeature sheet of LEFT:\n"
                                         + sheet_text(sheet), system=COMPARE, model=model, temperature=0.1,
                                         images=[str(pair)]))
        drafts.append({"path": str(drawn), "score": res["score"], "off": res["off"], "prompt": cur["prompt"],
                       "negative": cur["negative"]})
        if res["score"] > best["score"] or not best.get("path"):
            best = dict(cur, score=res["score"], off=res["off"], path=str(drawn))
        if res["score"] >= 9 or not res["prompt"]:
            break
        cur = {"prompt": res["prompt"], "negative": res["negative"] or cur["negative"], "score": 0.0, "off": []}
    if not drafts:  # no painting: the prompt as composed
        best = cur
    if adult.enabled():
        adult.check(best["prompt"])
    return {"sheet": sheet, "prompt": best["prompt"], "negative": best["negative"], "score": best.get("score", 0.0),
            "off": best.get("off", []), "best": best.get("path"), "drafts": drafts, "face": str(face)}
