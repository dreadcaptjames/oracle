"""Finishing touches for pictures: face fixing and upscaling.

Face fix (the "detailer" approach): diffusion models paint small faces with few pixels, so eyes come
out smeared or mismatched. ORACLE finds each face with a face detector (OpenCV's YuNet), cuts out the
area around it, enlarges it to the model's full working size, repaints just the face at that size
with a gentle strength (so it stays the same person, pose and lighting) and a prompt that asks for
clear, matching eyes, then shrinks it back and blends it in with a soft edge.

Upscale: Real-ESRGAN (x4plus) enlarges the picture 2× or 4×, adding real detail instead of blur. It
runs in ORACLE's private Python environment (the one used for automatic selection), in tiles so it
fits small graphics cards, on the GPU when there is one.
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

GENDER_URL = os.environ.get("ORACLE_GENDER_URL", "https://huggingface.co/public-data/insightface/resolve/main/models/"
                                                   "buffalo_l/genderage.onnx")
YUNET_URL = os.environ.get("ORACLE_YUNET_URL", "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
                           "face_detection_yunet/face_detection_yunet_2023mar.onnx")
ESRGAN_URL = os.environ.get("ORACLE_ESRGAN_URL",
                            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth")
FACE_PROMPT = ("detailed face, beautiful detailed eyes, sharp focus on the eyes, symmetrical matching eyes, "
               "natural irises and pupils, catchlights, realistic skin texture")
FACE_NEGATIVE = ("deformed eyes, cross-eyed, lazy eye, asymmetrical eyes, mismatched pupils, blurry face, "
                 "melted face, extra eyes, bad anatomy")
_PEOPLE = re.compile(r"\b(person|people|man|men|woman|women|girl|boy|child|kid|baby|lady|guy|portrait|face|selfie|"
                     r"headshot|couple|family|crowd|king|queen|knight|warrior|soldier|wizard|witch|elf|princess|prince|"
                     r"he|she|her|him|they|model|actor|actress|character|human|someone|student|teacher|doctor|"
                     r"astronaut|pilot|chef|samurai|ninja|viking|cowboy|vampire|nurse|bride|groom|mother|father|"
                     r"dad|mom|grandma|grandpa|teen|teenager|1girl|1boy|2girls|2boys)\b", re.I)


def has_people(prompt: str) -> bool:
    return bool(_PEOPLE.search(prompt or ""))


def _pil():
    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        if not setup.ensure_packages({"PIL": "pillow>=10"}):
            raise ImageError("the image library (Pillow) is missing")
    from PIL import Image, ImageDraw, ImageFilter
    return Image, ImageDraw, ImageFilter


def _assets() -> Path:
    d = imagegen.root() / "models" / "helpers"
    d.mkdir(parents=True, exist_ok=True)
    return d


DETECT_WORKER = r'''
import json, sys
job = json.load(open(sys.argv[1], encoding="utf-8"))
import cv2
img = cv2.imread(job["image"])
h, w = img.shape[:2]
faces = []
try:
    det = cv2.FaceDetectorYN.create(job["model"], "", (w, h), 0.6, 0.3, 50)
    _, found = det.detect(img)
    for f in (found if found is not None else []):
        faces.append([float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[14])])
except Exception as e:
    print("ORACLE yunet unavailable: %s" % e, flush=True)
    casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    for (x, y, fw, fh) in casc.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 6, minSize=(20, 20)):
        faces.append([float(x), float(y), float(fw), float(fh), 0.7])
if job.get("gender_model"):  # who each face is: InsightFace's gender model, on the face centred at 96x96
    try:
        import numpy as np
        net = cv2.dnn.readNetFromONNX(job["gender_model"])
        for f in faces:
            x, y, fw, fh = f[:4]
            cx, cy, s = x + fw / 2, y + fh / 2, 96 / (max(fw, fh) * 1.5)
            M = np.array([[s, 0, 48 - cx * s], [0, s, 48 - cy * s]], dtype=np.float32)
            a = cv2.warpAffine(img, M, (96, 96), borderValue=0)
            net.setInput(cv2.dnn.blobFromImage(a, 1.0, (96, 96), (0, 0, 0), swapRB=True))
            p = net.forward()[0]
            f.append(float(p[1] - p[0]))  # > 0 male, < 0 female
    except Exception as e:
        print("ORACLE gender model unavailable: %s" % e, flush=True)
json.dump(faces, open(job["out"], "w"))
'''

UPSCALE_WORKER = r'''
import json, sys
job = json.load(open(sys.argv[1], encoding="utf-8"))
def say(m): print("ORACLE " + m, flush=True)
import torch
from PIL import Image
from spandrel import ModelLoader
import os
dev = os.environ.get("ORACLE_DEVICE") or ("cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"))
if dev != "cpu":
    try:  # a quick test: some graphics cards load but can't run PyTorch's kernels
        (torch.ones(8, device=dev) * 2).sum().item()
    except Exception as e:
        say("graphics card unavailable (%s); using the processor" % str(e)[:80])
        dev = "cpu"
say("upscaling on the " + ("processor" if dev == "cpu" else "graphics card"))
say("loading the upscaler")
model = ModelLoader().load_from_file(job["model"]).to(dev).eval()
half = dev == "cuda"
if half:
    model = model.half()
img = Image.open(job["image"]).convert("RGB")
x = torch.from_numpy(__import__("numpy").array(img)).permute(2, 0, 1).float().div(255).unsqueeze(0)
S, T, O = model.scale, int(job["tile"]), 16
_, _, H, W = x.shape
out = torch.zeros(1, 3, H * S, W * S)
ys = list(range(0, max(H - O, 1), T - 2 * O)) or [0]
xs = list(range(0, max(W - O, 1), T - 2 * O)) or [0]
n, k = len(ys) * len(xs), 0
with torch.no_grad():
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(y0 + T, H), min(x0 + T, W)
            ya, xa = max(0, y1 - T), max(0, x1 - T)
            t = x[:, :, ya:y1, xa:x1].to(dev)
            r = model(t.half() if half else t).float().cpu()
            # keep the centre of each tile (edges are less accurate), except at the picture's border
            cy0 = 0 if ya == 0 else O
            cx0 = 0 if xa == 0 else O
            cy1 = (y1 - ya) if y1 == H else (y1 - ya - O)
            cx1 = (x1 - xa) if x1 == W else (x1 - xa - O)
            out[:, :, (ya + cy0) * S:(ya + cy1) * S, (xa + cx0) * S:(xa + cx1) * S] = \
                r[:, :, cy0 * S:cy1 * S, cx0 * S:cx1 * S]
            k += 1
            say("upscaling: tile %d of %d (%d%%)" % (k, n, k * 100 // n))
res = Image.fromarray((out[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype("uint8"))
want = int(job["scale"])
if want != S:
    res = res.resize((W * want, H * want), Image.LANCZOS)
res.save(job["out"])
say("done")
'''


def amd_env(root: str = "/sys/class/kfd/kfd/topology/nodes") -> dict:
    """ROCm on Linux only ships kernels for some AMD chips, and a processor with its own graphics adds a second
    AMD GPU that PyTorch may pick first. Both end in "HIP error: invalid device function". So: use only the
    biggest AMD GPU, and tell ROCm the nearest supported family for consumer Radeons (RX 6000: 10.3.0,
    RX 7000 / RDNA3: 11.0.0, RX 9000 / RDNA4: 12.0.1). Anything the user set themselves wins."""
    if not sys.platform.startswith("linux"):
        return {}
    gpus = []
    for props in sorted(Path(root).glob("*/properties"), key=lambda p: int(p.parent.name) if p.parent.name.isdigit() else 0):
        vals = {}
        try:
            for line in props.read_text().splitlines():
                k, _, v = line.partition(" ")
                if v.strip().lstrip("-").isdigit():
                    vals[k] = int(v)
        except OSError:
            continue
        if vals.get("gfx_target_version", 0) > 0:  # CPU nodes have 0
            gpus.append(vals)
    if not gpus:
        return {}
    pick = max(range(len(gpus)), key=lambda i: (gpus[i].get("simd_count", 0), gpus[i].get("gfx_target_version", 0)))
    out = {}
    if len(gpus) > 1 and not (os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("ROCR_VISIBLE_DEVICES")):
        out["HIP_VISIBLE_DEVICES"] = str(pick)
    v = gpus[pick]["gfx_target_version"]
    major, minor, step = v // 10000, v // 100 % 100, v % 100
    if not os.environ.get("HSA_OVERRIDE_GFX_VERSION"):
        if major == 10 and minor == 3 and step != 0:
            out["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
        elif major == 11 and (minor, step) not in ((0, 0), (0, 1)):
            out["HSA_OVERRIDE_GFX_VERSION"] = "11.0.0"
        elif major == 12 and (minor, step) not in ((0, 0), (0, 1)):
            out["HSA_OVERRIDE_GFX_VERSION"] = "12.0.1"
    return out


def _run_worker(script_text: str, name: str, job: dict, progress, verb: str, extra_env: dict | None = None):
    from . import jobs, songgen
    py = songgen.ensure_python(progress)
    work = imagegen.images_dir() / "work"
    work.mkdir(exist_ok=True)
    jp = work / f"{name}-{time.time_ns()}.json"
    jp.write_text(json.dumps(job))
    script = songgen.env_dir() / f"oracle_{name}.py"
    script.write_text(script_text, encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", **(extra_env or {}))
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    p = jobs.track(subprocess.Popen([str(py), str(script), str(jp)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1, env=env, start_new_session=sys.platform != "win32", **kw))
    tail = []
    for line in p.stdout:
        line = line.rstrip()
        if line.startswith("ORACLE "):
            setup._say(progress, line[7:])
        elif line:
            tail = (tail + [line])[-6:]
    p.wait()
    jp.unlink(missing_ok=True)
    jobs.check()
    if p.returncode != 0:
        raise ImageError(f"{verb} failed: " + " ".join(tail[-3:])[:500])


def _ensure_detector(progress) -> Path:
    from . import songgen
    py = songgen.ensure_python(progress)
    stamp = songgen.env_dir() / "faces.json"
    if not stamp.exists():
        songgen._pip(py, ["opencv-python-headless>=4.8,<5"], progress, "installing the face finder (one time)")
        stamp.write_text(json.dumps({"when": time.time()}))
    model = _assets() / "face_detection_yunet_2023mar.onnx"
    if not model.exists():
        try:
            imagegen.download(YUNET_URL, model, progress, "downloading the face finder")
        except Exception:
            pass  # the worker falls back to OpenCV's built-in detector
    return model


def find_faces(image: Path, progress=None) -> list:
    """Faces in the picture, biggest first: [{x, y, w, h, score}]."""
    model = _ensure_detector(progress)
    gm = _assets() / "genderage.onnx"
    if not gm.exists():
        try:
            imagegen.download(GENDER_URL, gm, progress, "downloading the face reader")
        except Exception:
            pass  # faces are still fixed, just without knowing who is who
    out = imagegen.images_dir() / "work" / f"faces-{time.time_ns()}.json"
    out.parent.mkdir(exist_ok=True)
    setup._say(progress, "fixing faces: looking for faces")
    _run_worker(DETECT_WORKER, "faces", {"image": str(image), "model": str(model), "out": str(out),
                                          "gender_model": str(gm) if gm.exists() else ""}, progress,
                "finding faces")
    try:
        raw = json.loads(out.read_text())
    finally:
        out.unlink(missing_ok=True)
    faces = [{"x": f[0], "y": f[1], "w": f[2], "h": f[3], "score": f[4],
              "gender": ("male" if f[5] > 0 else "female") if len(f) > 5 and abs(f[5]) >= 1.5 else None}
             for f in raw if f[2] >= 12 and f[3] >= 12]
    return sorted(faces, key=lambda f: -f["w"] * f["h"])


def _box(face: dict, W: int, H: int, pad: float = 1.9) -> tuple:
    cx, cy = face["x"] + face["w"] / 2, face["y"] + face["h"] / 2
    side = min(max(face["w"], face["h"]) * pad, W, H)
    x0 = int(max(0, min(cx - side / 2, W - side)))
    y0 = int(max(0, min(cy - side / 2, H - side)))
    return x0, y0, int(side)


_PAIRS = [("man", "woman"), ("men", "women"), ("boy", "girl"), ("boys", "girls"), ("male", "female"),
          ("husband", "wife"), ("groom", "bride"), ("father", "mother"), ("dad", "mom"), ("king", "queen"),
          ("prince", "princess"), ("actor", "actress"), ("masculine", "feminine"), ("son", "daughter"),
          ("brother", "sister"), ("boyfriend", "girlfriend"), ("gentleman", "lady"), ("gentlemen", "ladies")]
_SWAP = {"male": {f: m for m, f in _PAIRS}, "female": {m: f for m, f in _PAIRS}}
FACE_GENDER = {"male": ("a man's face, male, masculine features",
                        "woman, female, feminine face, makeup, lipstick, long eyelashes"),
               "female": ("a woman's face, female, feminine features",
                          "man, male, masculine face, beard, stubble, moustache")}


def for_gender(prompt: str, gender: str | None) -> tuple:
    """The prompt for repainting one face, and extra negatives: each person keeps their own gender, even when the
    picture's prompt describes several people ("a man and a woman")."""
    if gender not in FACE_GENDER:
        return prompt, ""
    swap = _SWAP[gender]
    # keep only this person's side of the description
    p = re.sub(r"\b[A-Za-z]+\b", lambda m: _case(swap.get(m.group(0).lower()), m.group(0)), prompt or "")
    p = re.sub(r"\b(\w+) and (?:an? )?\1\b", r"\1", p)  # "a man and a man" -> "a man"
    pos, neg = FACE_GENDER[gender]
    return ", ".join(x for x in (pos, p) if x), neg


def _case(new, old):
    if not new:
        return old
    return new.capitalize() if old[:1].isupper() else new


def fix_faces(image, prompt: str = "", negative: str = "", settings: dict | None = None, progress=None,
              strength: float | None = None, max_faces: int = 6) -> dict:
    """Repaint each face up close. Returns {path, faces}. The original file is left untouched."""
    from . import imagemodels
    Image, ImageDraw, ImageFilter = _pil()
    image = Path(image)
    st = dict(settings or {})
    m = imagemodels.get(st.get("model_id"))
    work_size = 512 if m.get("arch") == "sd15" else 1024
    faces = find_faces(image, progress)[:max_faces]
    if not faces:
        return {"path": str(image), "faces": 0}
    pic = Image.open(image).convert("RGB")
    W, H = pic.size
    work = imagegen.images_dir() / "work"
    work.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(faces, 1):
        x0, y0, side = _box(f, W, H)
        if side < 16:
            continue
        crop = pic.crop((x0, y0, x0 + side, y0 + side))
        big = crop.resize((work_size, work_size), Image.LANCZOS)
        k = work_size / side
        mask = Image.new("L", (work_size, work_size), 0)
        fx, fy = (f["x"] - x0) * k, (f["y"] - y0) * k
        fw, fh = f["w"] * k, f["h"] * k
        g = 0.18
        ImageDraw.Draw(mask).ellipse((fx - fw * g, fy - fh * (g + 0.1), fx + fw * (1 + g), fy + fh * (1 + g)), fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(work_size / 64))
        stamp = time.time_ns()
        cp, mp = work / f"face-{stamp}.png", work / f"facemask-{stamp}.png"
        big.save(cp)
        mask.point(lambda v: 255 if v > 40 else 0).save(mp)
        cover = side / min(W, H)
        s = strength if strength is not None else (0.32 if cover > 0.7 else 0.42)

        def say(msg, i=i):
            setup._say(progress, f"fixing face {i} of {len(faces)}: {msg}" if len(faces) > 1 else f"fixing the face: {msg}")
        fp, fn = for_gender(prompt, f.get("gender"))
        p = ", ".join(x for x in (fp, FACE_PROMPT) if x)
        n = ", ".join(x for x in (negative, fn, FACE_NEGATIVE) if x)
        try:
            out = imagegen.generate(p, n, work_size, work_size, seed=st.get("seed"), progress=say, init_image=str(cp),
                                    strength=s, model_id=m["id"], steps=st.get("steps"), cfg=st.get("cfg"),
                                    sampler=st.get("sampler"), clip_skip=st.get("clip_skip"), loras=st.get("loras"),
                                    mask=str(mp))
            new = Image.open(out["path"]).convert("RGB").resize((side, side), Image.LANCZOS)
            Path(out["path"]).unlink(missing_ok=True)
        finally:
            cp.unlink(missing_ok=True)
            mp.unlink(missing_ok=True)
        blend = mask.resize((side, side), Image.LANCZOS)
        pic.paste(new, (x0, y0), blend)
    dest = image.with_name(image.stem.split("-faces")[0] + f"-faces{int(time.time()) % 100000}.png")
    pic.save(dest)
    return {"path": str(dest), "faces": len(faces)}


REPAIR_HARD = ("Redraw this person's face cleanly: fix the warped, smeared and mismatched features. Paint two "
               "well-formed matching eyes, a clean nose and a natural mouth, with crisp photographic detail. "
               "Same person, same expression and lighting.")
REPAIR = ("Repair this person's face so it looks like a real, undistorted photograph: correctly shaped and aligned "
          "eyes with matching pupils looking the same way, a natural nose, mouth and teeth, a symmetrical face with "
          "normal proportions and natural skin texture. Keep the same person, the same expression, head angle, "
          "hair, lighting and colours; change nothing outside the face.")


def repair_faces(image, progress=None, max_faces: int = 6, instruction: str = "") -> dict:
    """For edited photos: each face, cut out and enlarged, is repaired by the instruction editor (FLUX Kontext),
    which keeps the person and lighting, then blended back in. Returns {path, faces}."""
    from . import imageedit
    Image, ImageDraw, ImageFilter = _pil()
    image = Path(image)
    faces = find_faces(image, progress)[:max_faces]
    if not faces:
        return {"path": str(image), "faces": 0}
    pic = Image.open(image).convert("RGB")
    W, H = pic.size
    work = imagegen.images_dir() / "work"
    work.mkdir(parents=True, exist_ok=True)
    done = 0
    for i, f in enumerate(faces, 1):
        x0, y0, side = _box(f, W, H, pad=2.2)
        if side < 24:
            continue
        cp = work / f"repair-{time.time_ns()}.png"
        pic.crop((x0, y0, x0 + side, y0 + side)).resize((1024, 1024), Image.LANCZOS).save(cp)

        def say(msg, i=i):
            setup._say(progress, f"repairing face {i} of {len(faces)}: {msg}" if len(faces) > 1 else f"repairing the face: {msg}")
        lead = instruction.strip() + " " if instruction.strip() else ""
        try:
            out = imageedit.edit(cp, lead + REPAIR, progress=say, size=(1024, 1024), retry_instruction=lead + REPAIR_HARD)
            new = Image.open(out["path"]).convert("RGB").resize((side, side), Image.LANCZOS)
            diff = imageedit.changed(cp, Path(out["path"]))
            Path(out["path"]).unlink(missing_ok=True)
        finally:
            cp.unlink(missing_ok=True)
        if 0 <= diff < 2.0:  # the editor handed the face back untouched
            say("the editor left it as it was")
            continue
        k = side / 1024
        mask = Image.new("L", (side, side), 0)
        fx, fy, fw, fh = f["x"] - x0, f["y"] - y0, f["w"], f["h"]
        g = 0.28
        ImageDraw.Draw(mask).ellipse((fx - fw * g, fy - fh * (g + 0.15), fx + fw * (1 + g), fy + fh * (1 + g)), fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(max(2, side / 28)))
        pic.paste(new, (x0, y0), mask)
        done += 1
    if not done:  # the editor wouldn't touch any face: repaint them with the picture model instead, firmly
        setup._say(progress, "the editor wouldn't change the faces; repainting them directly")
        return fix_faces(image, "photo of a real person, natural face", "", {}, progress, strength=0.55, max_faces=max_faces)
    dest = image.with_name(image.stem.split("-faces")[0] + f"-faces{int(time.time()) % 100000}.png")
    pic.save(dest)
    return {"path": str(dest), "faces": done}


def torchvision_for(torch_version: str) -> tuple:
    """pip arguments that install the torchvision built for this exact PyTorch, keeping PyTorch as it is.
    '2.7.1+rocm6.4' -> (['torchvision', 'torch==2.7.1+rocm6.4'], 'https://download.pytorch.org/whl/rocm6.4')."""
    v = torch_version.strip()
    m = re.fullmatch(r"\d+\.\d+(?:\.\d+)?(?:\+([\w.]+))?", v)
    if not m:
        return None, None
    local = m.group(1)
    return ["torchvision", f"torch=={v}"], (f"https://download.pytorch.org/whl/{local}" if local else None)


def match_torchvision(py: Path, progress=None):
    """spandrel needs torchvision, and torchvision must be the build made for the installed PyTorch
    (a mismatched one fails with "operator torchvision::nms does not exist")."""
    from . import songgen
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    try:
        ver = subprocess.run([str(py), "-c", "import torch;print(torch.__version__)"], capture_output=True, text=True,
                             timeout=300, **kw).stdout.strip().splitlines()[-1]
    except Exception:
        return
    pkgs, index = torchvision_for(ver)
    if not pkgs:
        return
    # (re)install torchvision with PyTorch pinned: pip picks the torchvision made for it
    subprocess.run([str(py), "-m", "pip", "uninstall", "-y", "torchvision"], capture_output=True, timeout=300, **kw)
    label = "matching the image library to PyTorch (one time)"
    try:
        songgen._pip(py, pkgs + (["--index-url", index, "--extra-index-url", "https://pypi.org/simple"] if index else []),
                     progress, label)
    except Exception:  # that build isn't on PyTorch's index: the same version from the regular index
        songgen._pip(py, ["torchvision", "torch==" + ver.split("+")[0]], progress, label)


def _ensure_upscaler(progress) -> tuple:
    from . import imageedit, songgen
    py = imageedit.ensure_segmenter(progress)  # PyTorch in the private environment
    stamp = songgen.env_dir() / "upscale2.json"
    if not stamp.exists():
        songgen._pip(py, ["spandrel>=0.3", "numpy"], progress, "installing the upscaler (one time)")
        match_torchvision(py, progress)
        stamp.write_text(json.dumps({"when": time.time()}))
    model = _assets() / "RealESRGAN_x4plus.pth"
    if not model.exists():
        from . import storage
        storage.need_space(model.parent, 70 * 2**20, "the upscaler")
        imagegen.download(ESRGAN_URL, model, progress, "downloading the upscaler (64 MB, one time)")
    return py, model


def upscale(image, scale: int = 2, progress=None) -> dict:
    """Enlarge 2× or 4× with Real-ESRGAN. Returns {path, width, height}."""
    scale = 4 if int(scale or 2) >= 4 else 2
    image = Path(image)
    _, model = _ensure_upscaler(progress)
    imagegen.free_gpu_memory()
    Image, _, _ = _pil()
    w, h = Image.open(image).size
    if w * h * scale * scale > 64_000_000:
        raise ImageError(f"that would be {w * scale}×{h * scale}, too big to make; try 2×")
    dest = image.with_name(f"{image.stem}-x{scale}.png")
    g = imagegen.gpu()
    tile = 512 if (g.get("vram_mb") or 8000) >= 10000 else 384
    job = {"image": str(image), "model": str(model), "scale": scale, "tile": tile, "out": str(dest)}
    from . import devices
    if devices.cpu("upscale"):
        g = {"vendor": None}
        job["tile"] = 256
    try:
        _run_worker(UPSCALE_WORKER, "upscale", job, progress, "upscaling",
                    devices.env("upscale") or (amd_env() if g.get("vendor") == "amd" else {}))
    except ImageError:
        if g.get("vendor") is None:
            raise
        # the graphics card crashed the upscaler (common with AMD cards ROCm doesn't support): use the processor
        setup._say(progress, "upscaling: the graphics card couldn't run it, trying the processor (slower)")
        _run_worker(UPSCALE_WORKER, "upscale", dict(job, tile=256), progress, "upscaling",
                    {"ORACLE_DEVICE": "cpu", "HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""})
    if not dest.exists():
        raise ImageError("upscaling didn't produce a picture")
    return {"path": str(dest), "width": w * scale, "height": h * scale}
