"""Z-Image Turbo: an optional picture model (Settings → Image models → Z-Image Turbo).

Alibaba Tongyi's 6-billion-parameter distilled image model (Apache 2.0). It paints in 8 steps, is strongly
photo-real, follows long prompts and writes text in pictures (English and Chinese). About 9 GB to download
on 12 GB+ cards (the 8-bit model and its Qwen3-4B text encoder), 6.5 GB on smaller cards (the 4-bit model);
the decoder is the FLUX one that FLUX and the photo editor already use. It runs on 6-8 GB cards.

It runs in stable-diffusion.cpp like the other models (docs/models/z_image.md there). Files can also be
placed by hand in ORACLE's image models folder: any file whose name matches the patterns below is used.
"""
from __future__ import annotations

from pathlib import Path

from . import imagegen, qwenimage
from .imageedit import KONTEXT
from .imagegen import ImageError

ID = "z-image-turbo"
NAME = "Z-Image Turbo"
HF = "https://huggingface.co"
_Q = f"{HF}/leejet/Z-Image-Turbo-GGUF/resolve/main"
DIFFUSION = r"z[-_]?image[-_]?turbo.*\.(gguf|safetensors)$"
LARGE = ["z_image_turbo-Q8_0.gguf", f"{_Q}/z_image_turbo-Q8_0.gguf"]
SMALL = ["z_image_turbo-Q4_K.gguf", f"{_Q}/z_image_turbo-Q4_K.gguf", f"{_Q}/z_image_turbo-Q4_0.gguf"]
TEXT = (r"qwen[-_]?3[-_]?4b.*\.(gguf|safetensors)$", [
    ["Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
     f"{HF}/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
     f"{HF}/Comfy-Org/z_image_turbo/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors"]])
VAE = (r"^(flux_)?ae\.safetensors$", [KONTEXT["files"]["vae"]])  # shared with FLUX and the photo editor
PRESET = {"label": "Z-Image Turbo", "steps": 8, "cfg": 1.0, "sampler": "euler", "clip_skip": 0, "style": "prose",
          "prefix": "", "negative": "", "base": 1024}
MIN_VRAM_FOR_8BIT = 12000


def files(vram_mb: int | None = None) -> dict:
    """role -> (pattern for files already there, [file name, urls...]); the 8-bit model where it fits."""
    if vram_mb is None:
        vram_mb = imagegen.gpu().get("vram_mb") or 0
    return {"diffusion": (DIFFUSION, [LARGE if vram_mb >= MIN_VRAM_FOR_8BIT else SMALL]), "text": TEXT, "vae": VAE}


def size_gb(vram_mb: int | None = None) -> float:
    f = files(vram_mb)
    return 6.5 if f["diffusion"][1][0] is SMALL else 9


def installed() -> bool:
    try:
        f = files()
    except Exception:
        f = files(0)
    return all(qwenimage.find(r, f) for r in f)


def ensure(progress=None) -> dict:
    return qwenimage.ensure(progress, files(), NAME, size_gb())


def command(binary: Path, helptext: str, prompt: str, negative: str, width: int, height: int, steps: int, cfg: float,
            seed: int, out: Path, sampler: str = "euler") -> list:
    """The stable-diffusion.cpp command for one Z-Image picture (the engine's documented Turbo settings)."""
    from .imageedit import large_card
    if not imagegen._flag(helptext, "--llm"):
        raise ImageError("this build of the image engine can't run Z-Image yet; update it (Settings → Updates)")
    f = ensure()
    cmd = [str(binary), "--diffusion-model", str(f["diffusion"]), "--vae", str(f["vae"]), "--llm", str(f["text"]),
           "-p", prompt, "-W", str(width), "-H", str(height), "--steps", str(steps), "--cfg-scale", f"{cfg:g}",
           "-s", str(seed), "-o", str(out)]
    if negative and cfg > 1:  # at CFG 1 (Turbo) the negative prompt has no effect
        cmd += ["-n", negative]
    if imagegen._flag(helptext, "--sampling-method"):
        cmd += ["--sampling-method", sampler]
    for flag in ("--diffusion-fa", "--vae-tiling") + (() if large_card() else ("--offload-to-cpu",)):
        if imagegen._flag(helptext, flag):
            cmd.append(flag)
    return cmd


def entry() -> dict:
    gb = size_gb()
    return {"id": ID, "name": NAME, "arch": "zimage", "preset": "zimage", "builtin": True, "optional": True,
            "installed": installed(), "size_gb": gb,
            "note": f"fast (8 steps), photo-real, writes text in pictures · Apache 2.0 · {gb:g} GB download · 8 GB+ card"}
