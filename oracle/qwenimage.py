"""Qwen-Image: an optional picture model (Settings → Image models → Qwen-Image).

Alibaba's 20-billion-parameter image model (Apache 2.0). Compared with the built-in SDXL-Lightning it
follows long, detailed requests much more closely and writes text in pictures (signs, posters, labels)
accurately. It's big and slower: about 17 GB to download (the 4-bit model, its Qwen2.5-VL text encoder and
its decoder), and a picture takes a minute or more. A 12 GB+ graphics card is recommended; on smaller cards
parts of it run from system memory, which is slower still.

It runs in stable-diffusion.cpp like the other models. Files can also be placed by hand in ORACLE's image
models folder: any file whose name matches the patterns below is used.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import imagegen
from .imagegen import ImageError

ID = "qwen-image"
NAME = "Qwen-Image"
HF = "https://huggingface.co"
FILES = {  # role -> (patterns for files already in the models folder, [file name, urls...] in order of preference)
    "diffusion": (r"qwen[-_]?image.*\.gguf$", [
        ["qwen-image-Q4_K_S.gguf",
         f"{HF}/city96/Qwen-Image-gguf/resolve/main/qwen-image-Q4_K_S.gguf",
         f"{HF}/QuantStack/Qwen-Image-GGUF/resolve/main/Qwen_Image-Q4_K_S.gguf",
         f"{HF}/QuantStack/Qwen-Image-GGUF/resolve/main/Qwen_Image-Q4_K_M.gguf"]]),
    "text": (r"qwen2\.?5[-_]?vl[-_]?7b.*\.gguf$", [
        ["Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
         f"{HF}/unsloth/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
         f"{HF}/mradermacher/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf",
         f"{HF}/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"]]),
    "vae": (r"qwen[-_]?image.*vae.*\.safetensors$", [
        ["qwen_image_vae.safetensors",
         f"{HF}/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors"]]),
}
SIZE_GB = 17
PRESET = {"label": "Qwen-Image", "steps": 25, "cfg": 2.5, "sampler": "euler", "clip_skip": 0, "style": "prose",
          "prefix": "", "negative": "blurry, low quality, distorted, deformed, watermark", "base": 1024}


def _dir() -> Path:
    from .imagemodels import models_dir
    return models_dir()


def find(role: str, files: dict | None = None) -> Path | None:
    pattern, choices = (files or FILES)[role]
    d = _dir()
    for name, *_ in choices:
        if (d / name).is_file():
            return d / name
    for f in sorted(d.iterdir()) if d.is_dir() else []:
        if f.is_file() and re.search(pattern, f.name, re.I) and not f.name.endswith(".part") and \
                not (role == "diffusion" and "vae" in f.name.lower()):
            return f
    return None


def installed() -> bool:
    return all(find(r) for r in FILES)


def ensure(progress=None, files: dict | None = None, label: str = NAME, size_gb: float = SIZE_GB) -> dict:
    """The model's files, downloading what's missing (resumable; several addresses per file)."""
    from . import storage
    files = files or FILES
    missing = [r for r in files if not find(r, files)]
    if missing and "diffusion" in missing:
        storage.need_space(_dir(), int(size_gb * 2**30), label)
    out = {}
    for role in files:
        p = find(role, files)
        if not p:
            name, *urls = files[role][1][0]
            dest, err = _dir() / name, None
            for url in urls:
                try:
                    imagegen.download(url, dest, progress, f"downloading {label} ({role}, one time)")
                    p = dest
                    break
                except Exception as e:  # moved or renamed: try the next address
                    err = e
            if not p:
                raise ImageError(f"couldn't download {label}'s {role} file ({err}). You can download a "
                                 f"{name} yourself and put it in {_dir()}, then try again")
        out[role] = p
    return out


def command(binary: Path, helptext: str, prompt: str, negative: str, width: int, height: int, steps: int, cfg: float,
            seed: int, out: Path, sampler: str = "euler") -> list:
    """The stable-diffusion.cpp command for one Qwen-Image picture."""
    from .imageedit import large_card
    files = ensure()
    if imagegen._flag(helptext, "--qwen2vl"):
        text_flag = "--qwen2vl"
    elif imagegen._flag(helptext, "--llm"):
        text_flag = "--llm"
    else:
        raise ImageError("this build of the image engine can't run Qwen-Image yet; update it (Settings → Updates)")
    cmd = [str(binary), "--diffusion-model", str(files["diffusion"]), "--vae", str(files["vae"]),
           text_flag, str(files["text"]), "-p", prompt, "-W", str(width), "-H", str(height),
           "--steps", str(steps), "--cfg-scale", f"{cfg:g}", "-s", str(seed), "-o", str(out)]
    if negative:
        cmd += ["-n", negative]
    if imagegen._flag(helptext, "--sampling-method"):
        cmd += ["--sampling-method", sampler]
    if imagegen._flag(helptext, "--flow-shift"):
        cmd += ["--flow-shift", "3"]
    for flag in ("--diffusion-fa", "--vae-tiling") + (() if large_card() else ("--offload-to-cpu",)):
        if imagegen._flag(helptext, flag):
            cmd.append(flag)
    return cmd


def entry() -> dict:
    return {"id": ID, "name": NAME, "arch": "qwen", "preset": "qwen", "builtin": True, "optional": True,
            "installed": installed(), "size_gb": SIZE_GB,
            "note": f"follows detailed prompts and writes text in pictures · {SIZE_GB} GB download · 12 GB+ card"}
