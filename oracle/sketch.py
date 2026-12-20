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


def pick_model(listing: dict) -> dict:
    """The model that paints real faces best of those installed: FLUX dev, then FLUX schnell, then a photoreal
    SDXL checkpoint, then the default unless it is an anime/tag model, then the built-in."""
    ms = [m for m in listing.get("models", []) if m.get("installed")]
    by = {m["id"]: m for m in ms}
    for k in ("flux-dev", "flux-schnell"):
        if k in by:
            return by[k]
    real = re.compile(r"real|photo|juggernaut|epic|lustify|cyberreal|dreamshaper|zavy|halcyon|copax|ultra", re.I)
    for m in ms:
        if m.get("arch") == "sdxl" and m.get("preset") in ("sdxl", "lightning") and real.search(m.get("name", "") + m["id"]) and not m.get("builtin"):
            return m
    d = by.get(listing.get("default"))
    if d and d.get("preset") not in ("illustrious", "pony"):
        return d
    return by.get("sdxl-lightning") or (ms[0] if ms else {"id": None, "arch": "sdxl", "preset": "lightning"})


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


def run(path, llm, hint: str = "", rounds: int = 2, paint=None, on_status=None, per_round: int = 1,
        words: int = 70, weights: bool = True, match=likeness) -> dict:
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
    fit = (lambda p: tighten(p, words)) if words else (lambda p: p)
    style = (lambda p: p) if weights else unweight
    cur = parse(llm.generate("Feature sheet:\n" + sheet_text(sheet) + (f"\n\nKeep the prompt under {words} words."
                                                                      if words else ""),
                             system=COMPOSE, model=model, temperature=0.2))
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
            f"Prompt used for RIGHT:\n{cur['prompt']}\n\nFeature sheet of LEFT:\n" + sheet_text(sheet)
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
            "seed": best.get("seed"), "scorer": scorer}
