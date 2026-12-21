"""Editing existing photos.

Two ways:
  describe  an instruction-following editor (FLUX.1 Kontext, quantized, in stable-diffusion.cpp):
            "change the background to a snowy forest", "put her in a red leather jacket".
            It keeps the face, pose and lighting and changes what was asked.
  mask      repaint only a marked area with any image model (inpainting). The area is painted
            by hand in the window, or selected automatically: the background, or anything you
            name ("the jacket", "hair") with a text-to-mask model (CLIPSeg).

Model addresses can be overridden in <data>/image/edit-model.json without a new release.
"""
from __future__ import annotations

import base64
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

from . import imagegen, setup
from .imagegen import ImageError

HF = "https://huggingface.co"
ENC = f"{HF}/comfyanonymous/flux_text_encoders/resolve/main"
KONTEXT = {
    "name": "FLUX.1 Kontext",
    "files": {  # role -> [file name, url, fallback urls...]
        "diffusion_small": ["flux1-kontext-dev-Q4_K_S.gguf",
                            f"{HF}/QuantStack/FLUX.1-Kontext-dev-GGUF/resolve/main/flux1-kontext-dev-Q4_K_S.gguf"],
        "diffusion_large": ["flux1-kontext-dev-Q8_0.gguf",
                            f"{HF}/QuantStack/FLUX.1-Kontext-dev-GGUF/resolve/main/flux1-kontext-dev-Q8_0.gguf"],
        "clip_l": ["clip_l.safetensors", f"{ENC}/clip_l.safetensors"],
        "t5xxl": ["t5xxl_fp8_e4m3fn.safetensors", f"{ENC}/t5xxl_fp8_e4m3fn.safetensors"],
        "vae": ["flux_ae.safetensors",
                f"{HF}/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors",
                f"{HF}/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors"],
    },
    "steps": 24, "guidance": 2.5, "sampler": "euler",
}
SEGMENTER = "CIDAS/clipseg-rd64-refined"
SUBJECT = ["a person", "the main subject"]


def kontext() -> dict:
    over = imagegen.root() / "edit-model.json"
    k = json.loads(json.dumps(KONTEXT))
    if over.exists():
        try:
            k.update(json.loads(over.read_text()))
        except Exception:
            pass
    return k


def large_card() -> bool:
    g = imagegen.gpu()
    return g.get("vendor") == "apple" or (g.get("vram_mb") or 0) >= 15000


def _download_any(name: str, urls: list, progress, label: str) -> Path:
    d = imagegen.root() / "models"
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    if p.exists():
        return p
    err = None
    for url in urls:
        try:
            imagegen.download(url, p, progress, label)
            return p
        except Exception as e:  # moved or gated: try the next address
            err = e
    raise ImageError(f"couldn't download {name}: {err}")


def ensure_kontext(progress=None, quality=None) -> dict:
    """quality: "large" (best, Q8), "small" (faster, Q4) or None to fit the graphics card."""
    k = kontext()
    want = {"large": "diffusion_large", "small": "diffusion_small"}.get(quality or "") or (
        "diffusion_large" if large_card() else "diffusion_small")
    if not quality and want == "diffusion_large" and not (imagegen.root() / "models" / k["files"]["diffusion_large"][0]).exists():
        from .storage import free_bytes
        if free_bytes(imagegen.root()) < 22 * 2**30:  # not room for the larger editor: the smaller one still works well
            want = "diffusion_small"
    paths = {}
    for role, entry in k["files"].items():
        if role.startswith("diffusion") and role != want:
            continue
        paths["diffusion" if role.startswith("diffusion") else role] = _download_any(
            entry[0], entry[1:], progress, f"downloading the photo editor ({k['name']}: {role.replace('_', ' ')})")
    return paths


def _upright_size(path: Path) -> tuple:
    """Width × height as the photo is meant to be seen (phone photos are often stored sideways + an EXIF turn)."""
    try:
        from .enhance import _pil
        Image = _pil()[0]
        from PIL import ImageOps
        with Image.open(path) as im:
            return ImageOps.exif_transpose(im).size
    except Exception:
        from .videogen import probe
        info = probe(path)
        return info.get("width") or 1024, info.get("height") or 1024


def upright_ref(src: Path, w: int, h: int, dest: Path, resize: bool = True) -> Path:
    """The photo turned the right way up (EXIF applied) and sized to exactly w×h as a PNG, so the engine
    neither rotates it nor has to rescale it."""
    try:
        from .enhance import _pil
        Image = _pil()[0]
        from PIL import ImageOps
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            (im.resize((w, h), Image.LANCZOS) if resize else im).save(dest)
        return dest
    except Exception:
        try:
            return fit(src, w, h, dest)
        except Exception:  # unreadable here: hand the engine the file as it is
            import shutil
            shutil.copy(src, dest)
            return dest


def changed(a: Path, b: Path) -> float:
    """How different two pictures look (mean difference 0-255 on small grayscale copies); -1 if unknown."""
    try:
        from .enhance import _pil
        Image = _pil()[0]
        from PIL import ImageChops, ImageStat
        x = Image.open(a).convert("L").resize((64, 64))
        y = Image.open(b).convert("L").resize((64, 64))
        return ImageStat.Stat(ImageChops.difference(x, y)).mean[0]
    except Exception:
        return -1.0


def _size_for(path: Path, megapixels: float) -> tuple:
    w, h = _upright_size(path)
    k = (megapixels * 1e6 / (w * h)) ** 0.5
    return (max(256, int(w * k) // 64 * 64), max(256, int(h * k) // 64 * 64))


def fit(src: Path, w: int, h: int, dest: Path, gray: bool = False) -> Path:
    """Resize (stretching to exactly w×h) with ffmpeg; masks become grayscale."""
    from .videogen import _run, ffmpeg
    vf = f"scale={w}:{h}:flags=lanczos" + (",format=gray" if gray else "")
    _run([ffmpeg(), "-y", "-loglevel", "error", "-i", str(src), "-vf", vf, "-frames:v", "1", str(dest)])
    return dest


def edit(image: Path, instruction: str, seed=None, steps=None, guidance=None, progress=None, size=None,
         retry_instruction: str | None = None, quality=None, retry: bool = True) -> dict:
    """Instruction edit with FLUX.1 Kontext. Returns {path, seed, seconds, settings}."""
    from . import adult
    adult.check(instruction)
    binary = imagegen.ensure_runtime(progress)
    helptext = imagegen._supported(binary)
    if not imagegen._flag(helptext, "--ref-image") and not imagegen._flag(helptext, "-r"):
        raise ImageError("this build of the image engine can't edit photos by instruction yet")
    files = ensure_kontext(progress, quality)
    imagegen.free_gpu_memory()
    k = kontext()
    seed = random.randint(1, 2**31 - 1) if seed in (None, "", -1) else int(seed)
    steps = max(4, min(int(steps or k["steps"]), 60))
    guidance = float(guidance if guidance not in (None, "") else k["guidance"])
    w, h = size or _size_for(image, 1.0 if large_card() else 0.75)
    work = imagegen.images_dir() / "work"
    work.mkdir(parents=True, exist_ok=True)
    image = upright_ref(image, w, h, work / f"ref-{time.time_ns()}.png", resize=size is None)
    try:
        res = _kontext_run(binary, helptext, files, k, image, instruction, seed, steps, guidance, w, h, progress)
        diff = changed(image, Path(res["path"]))
        if retry and 0 <= diff < 3.0:  # came back (almost) unchanged: try again, pushed harder and with a plain instruction
            if progress:
                progress("the edit didn't take; trying again more strongly")
            seed2 = random.randint(1, 2**31 - 1)
            retry = retry_instruction or instruction
            res2 = _kontext_run(binary, helptext, files, k, image, retry, seed2, max(steps, 28),
                                min(guidance + 1.5, 5.0), w, h, progress)
            if changed(image, Path(res2["path"])) > diff:
                Path(res["path"]).unlink(missing_ok=True)
                res2["seconds"] = round(res["seconds"] + res2["seconds"], 1)
                res2["retried"] = True
                res = res2
            else:
                Path(res2["path"]).unlink(missing_ok=True)
        return res
    finally:
        image.unlink(missing_ok=True)


def _kontext_run(binary, helptext, files, k, image, instruction, seed, steps, guidance, w, h, progress) -> dict:
    out = imagegen.images_dir() / f"oracle-edit-{time.strftime('%Y%m%d-%H%M%S')}-{seed}.png"
    ref = "--ref-image" if imagegen._flag(helptext, "--ref-image") else "-r"
    cmd = [str(binary), "--diffusion-model", str(files["diffusion"]), "--vae", str(files["vae"]),
           "--clip_l", str(files["clip_l"]), "--t5xxl", str(files["t5xxl"])]
    for im in (image if isinstance(image, (list, tuple)) else [image]):
        cmd += [ref, str(im)]
    cmd += ["-p", instruction, "-W", str(w), "-H", str(h), "--steps", str(steps), "--cfg-scale", "1.0",
           "-s", str(seed), "-o", str(out)]
    if imagegen._flag(helptext, "--guidance"):
        cmd += ["--guidance", f"{guidance:g}"]
    if imagegen._flag(helptext, "--sampling-method"):
        cmd += ["--sampling-method", k["sampler"]]
    for flag in ("--diffusion-fa", "--vae-tiling") + (() if large_card() else ("--offload-to-cpu", "--clip-on-cpu")):
        if imagegen._flag(helptext, flag):
            cmd.append(flag)
    t0 = time.time()
    imagegen.run_engine(cmd, out, progress, cwd=binary.parent, verb="editing", timeout=1800)
    return {"path": str(out), "seed": seed, "seconds": round(time.time() - t0, 1),
            "settings": {"mode": "describe", "instruction": instruction, "steps": steps, "guidance": guidance,
                         "width": w, "height": h, "seed": seed, "model": k["name"]}}


def stitch(images: list, dest: Path, megapixels: float = 1.6) -> tuple:
    """Put the photos side by side at the same height (left to right in the order given), the way FLUX Kontext
    reads several references best. Returns (path, [(x, width) per photo])."""
    from .enhance import _pil
    Image, _, _ = _pil()
    pics = [Image.open(p).convert("RGB") for p in images]
    h = 1024
    scaled = [im.resize((max(64, int(im.width * h / im.height)), h), Image.LANCZOS) for im in pics]
    W = sum(im.width for im in scaled)
    k = min(1.0, (megapixels * 1e6 / (W * h)) ** 0.5)
    if k < 1:
        scaled = [im.resize((max(64, int(im.width * k)), max(64, int(h * k))), Image.LANCZOS) for im in scaled]
    H = max(im.height for im in scaled)
    W = sum(im.width for im in scaled)
    W64, H64 = max(256, W // 64 * 64), max(256, H // 64 * 64)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    x, spans = 0, []
    for im in scaled:
        canvas.paste(im, (x, 0))
        spans.append((x, im.width))
        x += im.width
    canvas.resize((W64, H64), Image.LANCZOS).save(dest)
    return dest, spans


def multi_ref(images: list, instruction: str, width: int = 832, height: int = 1024, seed=None, steps=None,
              guidance=None, progress=None) -> dict:
    """FLUX Kontext with each photo as its own reference (no stitching, aspect kept), painting a NEW picture of
    width x height. Used by Likeness boost: draft + real face in, a fresh portrait out."""
    from . import adult
    from .qwenedit import _shrink
    adult.check(instruction)
    binary = imagegen.ensure_runtime(progress)
    helptext = imagegen._supported(binary)
    if not imagegen._flag(helptext, "--ref-image") and not imagegen._flag(helptext, "-r"):
        raise ImageError("this build of the image engine can't paint from reference photos yet")
    files = ensure_kontext(progress)
    imagegen.free_gpu_memory()
    k = kontext()
    seed = random.randint(1, 2**31 - 1) if seed in (None, "", -1) else int(seed)
    steps = max(20, min(int(steps or max(k["steps"], 28)), 60))
    guidance = float(guidance if guidance not in (None, "") else k["guidance"])
    work = imagegen.images_dir() / "work"
    work.mkdir(parents=True, exist_ok=True)
    refs = [_shrink(Path(p), work / f"mref-{time.time_ns()}-{i}.png", 768) for i, p in enumerate(images)]
    try:
        return _kontext_run(binary, helptext, files, k, refs, instruction, seed, steps, guidance, width, height,
                            progress)
    finally:
        for r in refs:
            r.unlink(missing_ok=True)


def compose(images: list, instruction: str, aspect: str = "landscape", seed=None, steps=None, guidance=None,
            progress=None) -> dict:
    """Combine several photos into one new picture with FLUX Kontext, following `instruction`
    (which refers to the photos as the first/left, second, … image)."""
    from . import adult
    adult.check(instruction)
    work = imagegen.images_dir() / "work"
    work.mkdir(parents=True, exist_ok=True)
    ref, _ = stitch([Path(p) for p in images], work / f"combine-{time.time_ns()}.png")
    mp = 1.0 if large_card() else 0.75
    ratio = {"landscape": 1.5, "wide": 16 / 9, "portrait": 2 / 3, "square": 1.0}.get(aspect, 1.5)
    w = int((mp * 1e6 * ratio) ** 0.5) // 64 * 64
    h = int(w / ratio) // 64 * 64
    try:
        return edit(ref, instruction, seed=seed, steps=steps, guidance=guidance, progress=progress, size=(w, h))
    finally:
        ref.unlink(missing_ok=True)


def collage(images: list, dest: Path, title: str = "", style: str = "light", aspect: str = "landscape") -> Path:
    """A clean, professional collage: justified rows with even gutters and a soft border (no repainting)."""
    from .enhance import _pil
    Image, ImageDraw, ImageFilter = _pil()
    pics = [Image.open(p).convert("RGB") for p in images]
    W = 2400 if aspect != "portrait" else 1800
    gutter, margin = 24, 64
    bg = (246, 244, 240) if style == "light" else (18, 18, 22)
    inner = W - 2 * margin
    n = len(pics)
    per_row = 1 if n == 1 else 2 if n in (2, 4) and aspect == "portrait" else 2 if n == 2 else 3 if n in (3, 5, 6, 9) else 4
    if n == 3 and aspect == "portrait":
        per_row = 1
    rows = [pics[i:i + per_row] for i in range(0, n, per_row)]
    placed, y = [], margin
    title_h = 0
    if title:
        title_h = 140
        y += title_h
    for row in rows:
        ratios = [im.width / im.height for im in row]
        rh = int((inner - gutter * (len(row) - 1)) / sum(ratios))
        x = margin
        for im, r in zip(row, ratios):
            w = int(rh * r)
            placed.append((im.resize((w, rh), Image.LANCZOS), x, y))
            x += w + gutter
        y += rh + gutter
    H = y - gutter + margin
    canvas = Image.new("RGB", (W, H), bg)
    shadow = Image.new("L", (W, H), 0)
    sd = ImageDraw.Draw(shadow)
    for im, x, y0 in placed:
        sd.rectangle((x + 6, y0 + 10, x + im.width + 6, y0 + im.height + 10), fill=90)
    shadow = shadow.filter(ImageFilter.GaussianBlur(14))
    canvas.paste((0, 0, 0) if style == "light" else (0, 0, 0), (0, 0), shadow)
    for im, x, y0 in placed:
        canvas.paste(im, (x, y0))
    if title:
        from PIL import ImageFont
        from .graphics import font_path
        try:
            font = ImageFont.truetype(font_path("abril"), 76)
        except Exception:
            font = ImageFont.load_default()
        d = ImageDraw.Draw(canvas)
        tw = d.textlength(title, font=font)
        d.text(((W - tw) / 2, margin + 20), title, font=font, fill=(30, 30, 34) if style == "light" else (235, 235, 240))
    canvas.save(dest)
    return dest


def inpaint(image: Path, mask: Path, prompt: str, negative: str = "", model_id=None, strength: float = 0.9,
            seed=None, steps=None, cfg=None, sampler=None, clip_skip=None, loras=None, progress=None) -> dict:
    """Repaint the white part of the mask with an image model; the rest stays."""
    from . import imagemodels
    m = imagemodels.get(model_id)
    preset = imagemodels.PRESETS[m["preset"]]
    base = preset.get("base", 1024)
    if preset.get("prefix") and not prompt.lower().startswith(preset["prefix"].split(",")[0].strip().lower()):
        prompt = preset["prefix"] + prompt
    negative = ", ".join(x for x in (negative, preset.get("negative", "")) if x)
    w, h = _size_for(image, (base / 1024) ** 2 * 1.05)
    work = imagegen.images_dir() / "work"
    work.mkdir(exist_ok=True)
    stamp = f"{time.time_ns()}"
    src = fit(image, w, h, work / f"src-{stamp}.png")
    msk = fit(mask, w, h, work / f"mask-{stamp}.png", gray=True)
    try:
        out = imagegen.generate(prompt, negative or imagegen.DEFAULT_NEGATIVE, w, h, seed=seed, progress=progress,
                                init_image=str(src), strength=strength, model_id=model_id, steps=steps, cfg=cfg,
                                sampler=sampler, clip_skip=clip_skip, loras=loras, mask=str(msk))
    finally:
        src.unlink(missing_ok=True); msk.unlink(missing_ok=True)
    out["settings"].update(mode="mask", strength=strength)
    return out


# ---------------------------------------------------------------- masks

def save_mask(data_url: str) -> Path:
    """A mask painted in the window (PNG data URL; white = change)."""
    m = re.match(r"data:image/png;base64,([A-Za-z0-9+/=\s]+)$", data_url or "")
    if not m:
        raise ImageError("the mask wasn't a PNG")
    raw = base64.b64decode(m.group(1))
    if len(raw) > 40 * 2**20 or not raw.startswith(b"\x89PNG"):
        raise ImageError("the mask wasn't a PNG")
    p = imagegen.images_dir() / f"mask-{time.strftime('%Y%m%d-%H%M%S')}-{random.randint(1000, 9999)}.png"
    p.write_bytes(raw)
    return p


SEG_WORKER = r'''
"""ORACLE's text-to-mask worker (CLIPSeg): runs inside the private Python environment."""
import json, sys
job = json.load(open(sys.argv[1], encoding="utf-8"))
def say(msg): print("ORACLE " + msg, flush=True)
say("loading the selection model")
import torch
from PIL import Image, ImageFilter
from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
proc = CLIPSegProcessor.from_pretrained(job["model"])
model = CLIPSegForImageSegmentation.from_pretrained(job["model"]).eval()
img = Image.open(job["image"]).convert("RGB")
texts = job["texts"]
say("finding " + ", ".join(texts))
inputs = proc(text=texts, images=[img] * len(texts), padding=True, return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits
prob = torch.sigmoid(logits).reshape(len(texts), *logits.shape[-2:]).max(0).values
lo, hi = float(prob.min()), float(prob.max())
prob = (prob - lo) / max(hi - lo, 1e-6)  # CLIPSeg is shy: stretch before thresholding
sel = (prob > job["threshold"]).float()
if job["invert"]:
    sel = 1 - sel
m = Image.fromarray((sel.numpy() * 255).astype("uint8")).resize(img.size, Image.BILINEAR)
grow = int(job["grow"]) | 1
if grow > 1:
    m = m.filter(ImageFilter.MaxFilter(grow))
m = m.filter(ImageFilter.GaussianBlur(3)).point(lambda v: 255 if v > 100 else 0)
m.save(job["out"])
say("done")
'''


def ensure_segmenter(progress=None) -> Path:
    """The private Python (shared with the song engine) plus PyTorch and transformers."""
    from . import songgen
    py = songgen.ensure_python(progress)
    stamp = songgen.env_dir() / "segment.json"
    if stamp.exists():
        return py
    g = imagegen.gpu()
    e = songgen.engine()
    torch_args = ["torch"]
    if g["vendor"] == "nvidia" and sys.platform != "darwin":
        torch_args += ["--index-url", e["torch_index_nvidia"]]
    elif g["vendor"] == "amd" and sys.platform.startswith("linux"):
        torch_args += ["--index-url", e["torch_index_amd"]]
    try:
        songgen._pip(py, torch_args, progress, "installing PyTorch for automatic selection (one time, about 3 GB)")
    except Exception:
        if len(torch_args) == 1:
            raise
        # no GPU build of PyTorch for this setup: the processor build still works (slower)
        songgen._pip(py, ["torch", "--index-url", "https://download.pytorch.org/whl/cpu"], progress,
                     "installing PyTorch (processor version, one time)")
    songgen._pip(py, ["transformers>=4.40", "pillow"], progress, "installing the selection model's library")
    stamp.write_text(json.dumps({"when": time.time()}))
    return py


def select(image: Path, target: str, progress=None) -> Path:
    """Mask of `target` in the photo ('background', 'the jacket', 'her hair'). White = selected."""
    target = re.sub(r"\s+", " ", str(target or "")).strip()[:120]
    if not target:
        raise ImageError("say what to select (for example: background, jacket, hair)")
    background = bool(re.fullmatch(r"(the )?(background|backdrop|scenery|sky and background|setting)", target, re.I))
    job_texts = SUBJECT if background else [target]
    py = ensure_segmenter(progress)
    from . import songgen, jobs
    work = imagegen.images_dir() / "work"
    work.mkdir(exist_ok=True)
    out = imagegen.images_dir() / f"mask-{time.strftime('%Y%m%d-%H%M%S')}-{random.randint(1000, 9999)}.png"
    job = work / f"seg-{time.time_ns()}.json"
    job.write_text(json.dumps({"model": SEGMENTER, "image": str(image), "texts": job_texts, "invert": background,
                               "threshold": 0.3 if background else 0.45, "grow": 5 if background else 21,
                               "out": str(out)}))
    script = songgen.env_dir() / "oracle_segment.py"
    script.write_text(SEG_WORKER, encoding="utf-8")
    env = dict(__import__("os").environ, HF_HOME=str(imagegen.root() / "hf"), PYTHONIOENCODING="utf-8")
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    p = jobs.track(subprocess.Popen([str(py), str(script), str(job)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1, env=env, start_new_session=sys.platform != "win32", **kw))
    tail = []
    for line in p.stdout:
        line = line.rstrip()
        if line.startswith("ORACLE "):
            setup._say(progress, "selecting: " + line[7:])
        elif line:
            tail = (tail + [line])[-6:]
    p.wait()
    job.unlink(missing_ok=True)
    jobs.check()
    if p.returncode != 0 or not out.exists():
        raise ImageError("automatic selection failed: " + " ".join(tail[-3:])[:500])
    return out
