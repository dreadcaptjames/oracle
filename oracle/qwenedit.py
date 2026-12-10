"""Qwen-Image-Edit: generative multi-photo remix (key-art thumbnails and posters).

Where the montage only cuts and layers the photos, this repaints them into one new cinematic picture:
the hero from one photo, the scenes from the others, effects, and the headline lettered in. Every photo
is handed to the model as a reference (-r), and a vision-written art direction says what goes where.
Runs in stable-diffusion.cpp; shares Qwen-Image's text encoder and decoder. ~13 GB the first time,
best on a 12 GB+ card.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

from . import imagegen, qwenimage
from .imagegen import ImageError

NAME = "Qwen-Image-Edit"
HF = qwenimage.HF
FILES = {
    "diffusion": (r"qwen[-_]?image[-_]?edit.*\.gguf$", [
        ["qwen-image-edit-2511-Q4_K_M.gguf",
         f"{HF}/unsloth/Qwen-Image-Edit-2511-GGUF/resolve/main/qwen-image-edit-2511-Q4_K_M.gguf",
         f"{HF}/QuantStack/Qwen-Image-Edit-2511-GGUF/resolve/main/Qwen-Image-Edit-2511-Q4_K_M.gguf",
         f"{HF}/QuantStack/Qwen-Image-Edit-2509-GGUF/resolve/main/Qwen-Image-Edit-2509-Q4_K_M.gguf"]]),
    "text": qwenimage.FILES["text"],
    "vae": qwenimage.FILES["vae"],
}
SIZE_GB = 13
SIZES = {"wide": (1344, 768), "poster": (832, 1216), "square": (1024, 1024)}

DIRECTOR = """You art-direct a blockbuster key-art image (movie poster / YouTube thumbnail) that an image model
will PAINT from the user's reference photos. You get descriptions of each photo. Write ONE vivid instruction
paragraph (no lists, under 170 words) for the model, referring to photos as "image 1", "image 2"...:
- the most striking person/character is the large central hero (keep their exact look, armour, colours), dramatic pose;
- the other photos' places, vehicles and action are repainted around and behind the hero (left/right/sky),
  merged into one continuous scene with smoke, sparks, light beams, rim light and a cinematic colour grade;
- logos or emblems that matter stay recognisable; screenshot UI text and menus are dropped;
- end with the headline to letter in, in quotes, bold and readable (big yellow/white block capitals unless the
  user asked otherwise). Make the headline specific to the photos and request, never generic.
Reply with the paragraph only."""


def find(role):
    return qwenimage.find(role, FILES)


def installed() -> bool:
    return all(find(r) for r in FILES)


def usable() -> bool:
    """Worth using: already installed, or a big enough card to fetch and run it."""
    from .imageedit import large_card
    try:
        return installed() or large_card()
    except Exception:
        return False


def direct(llm, question: str, seen: list, fmt: str = "youtube") -> str:
    listing = "\n".join(f"Image {i}: {json.dumps(s) if not isinstance(s, str) else s}" for i, s in enumerate(seen, 1))
    shape = "a 16:9 YouTube thumbnail" if fmt != "poster" else "a tall movie poster"
    text = ""
    if llm is not None:
        try:
            text = (llm.generate(f"Make {shape}. User's request: {question}\n\nThe photos:\n{listing}",
                                 system=DIRECTOR, temperature=0.5) or "").strip()
        except Exception as e:
            if e.__class__.__name__ == "Cancelled":
                raise
    from .solvers import refused
    if len(text) < 40 or refused(text):
        n = len(seen)
        text = (f"Epic cinematic key art for {shape}: the main character from image 1 as a huge central hero, "
                + ", ".join(f"the scene from image {i} repainted around them" for i in range(2, n + 1))
                + ", smoke, sparks, light beams, dramatic rim lighting, rich colour grade. " + question)
    return text


def command(binary, helptext, images, prompt, width, height, seed, out, steps=30) -> list:
    from .imageedit import large_card
    files = qwenimage.ensure(None, FILES, NAME, SIZE_GB)
    text_flag = "--llm" if imagegen._flag(helptext, "--llm") else "--qwen2vl" if imagegen._flag(helptext, "--qwen2vl") else None
    ref = "--ref-image" if imagegen._flag(helptext, "--ref-image") else "-r" if imagegen._flag(helptext, "-r") else None
    if not text_flag or not ref:
        raise ImageError("this build of the image engine can't run Qwen-Image-Edit yet; update it (Settings → Updates)")
    cmd = [str(binary), "--diffusion-model", str(files["diffusion"]), "--vae", str(files["vae"]),
           text_flag, str(files["text"])]
    for p in images:
        cmd += [ref, str(p)]
    cmd += ["-p", prompt, "-W", str(width), "-H", str(height), "--steps", str(steps), "--cfg-scale", "2.5",
            "-s", str(seed), "-o", str(out)]
    if "2511" in Path(files["diffusion"]).name and imagegen._flag(helptext, "--model-args"):
        cmd += ["--model-args", "qwen_image_zero_cond_t=true"]
    if imagegen._flag(helptext, "--sampling-method"):
        cmd += ["--sampling-method", "euler"]
    if imagegen._flag(helptext, "--flow-shift"):
        cmd += ["--flow-shift", "3"]
    for flag in ("--diffusion-fa", "--vae-tiling") + (() if large_card() else ("--offload-to-cpu",)):
        if imagegen._flag(helptext, flag):
            cmd.append(flag)
    return cmd


def _shrink(src: Path, dest: Path, side: int = 1024) -> Path:
    """A PNG copy no larger than side×side, aspect kept (the engine wants PNG)."""
    from .enhance import _pil
    Image = _pil()[0]
    im = Image.open(src).convert("RGB")
    im.thumbnail((side, side))
    im.save(dest)
    return dest


def remix(images: list, prompt: str, fmt: str = "youtube", seed=None, progress=None) -> dict:
    binary = imagegen.ensure_runtime(progress)
    helptext = imagegen._supported(binary)
    imagegen.free_gpu_memory()
    work = imagegen.images_dir() / "work"
    work.mkdir(parents=True, exist_ok=True)
    refs = [_shrink(Path(p), work / f"remix-{time.time_ns()}-{i}.png") for i, p in enumerate(images)]
    w, h = SIZES["poster" if fmt == "poster" else "square" if fmt == "square" else "wide"]
    seed = random.randint(1, 2**31 - 1) if seed in (None, "", -1) else int(seed)
    kind = "poster" if fmt == "poster" else "thumb"
    out = imagegen.images_dir() / f"oracle-{kind}-{time.strftime('%Y%m%d-%H%M%S')}-{seed}.png"
    t0 = time.time()
    try:
        imagegen.run_engine(command(binary, helptext, refs, prompt, w, h, seed, out), out, progress,
                            cwd=binary.parent, verb="painting", timeout=3600)
    finally:
        for r in refs:
            Path(r).unlink(missing_ok=True)
    return {"path": str(out), "seed": seed, "seconds": round(time.time() - t0, 1),
            "settings": {"mode": "remix", "prompt": prompt, "width": w, "height": h, "seed": seed, "model": NAME}}
