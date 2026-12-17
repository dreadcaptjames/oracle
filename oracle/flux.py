"""FLUX.1: optional picture models (Settings → Image models).

  FLUX.1 schnell  fast (4 steps), excellent photo-realism and prompt following; Apache 2.0 licence
  FLUX.1 dev      the best quality of the two (about 20 steps); its licence allows non-commercial use only

Both are 12-billion-parameter models, used here in 4-bit form (~7 GB each). They share their text encoders
(CLIP-L and T5-XXL) and decoder with ORACLE's photo editor (FLUX.1 Kontext), so if photo edits were used
before, only the main model is downloaded. A 10 GB+ graphics card is recommended; on smaller cards the text
encoders run from system memory. Files can also be placed by hand in the image models folder.
"""
from __future__ import annotations

from pathlib import Path

from . import imagegen, qwenimage
from .imageedit import KONTEXT
from .imagegen import ImageError

HF = "https://huggingface.co"
_K = KONTEXT["files"]
SHARED = {  # the photo editor's files (same names, so they're downloaded once)
    "clip_l": (r"^clip_l.*\.safetensors$", [_K["clip_l"]]),
    "t5xxl": (r"^t5xxl.*\.(safetensors|gguf)$", [_K["t5xxl"]]),
    "vae": (r"^(flux_)?ae\.safetensors$", [_K["vae"]]),
}
VARIANTS = {
    "flux-schnell": {
        "name": "FLUX.1 schnell", "size_gb": 7,
        "note": "fast (4 steps), photo-real, follows prompts well · Apache 2.0 · 10 GB+ card",
        "diffusion": (r"flux1?[-_.]?schnell.*\.gguf$", [
            ["flux1-schnell-Q4_K_S.gguf",
             f"{HF}/city96/FLUX.1-schnell-gguf/resolve/main/flux1-schnell-Q4_K_S.gguf",
             f"{HF}/leejet/FLUX.1-schnell-gguf/resolve/main/flux1-schnell-q4_k.gguf",
             f"{HF}/leejet/FLUX.1-schnell-gguf/resolve/main/flux1-schnell-q4_0.gguf"]]),
        "preset": {"label": "FLUX.1 schnell", "steps": 4, "cfg": 1.0, "sampler": "euler", "clip_skip": 0,
                   "style": "prose", "prefix": "", "negative": "", "base": 1024, "guidance": 0.0},
    },
    "flux-dev": {
        "name": "FLUX.1 dev", "size_gb": 7,
        "note": "best FLUX quality (about 20 steps) · non-commercial licence · 10 GB+ card",
        "diffusion": (r"flux1?[-_.]?dev.*\.gguf$", [
            ["flux1-dev-Q4_K_S.gguf",
             f"{HF}/city96/FLUX.1-dev-gguf/resolve/main/flux1-dev-Q4_K_S.gguf",
             f"{HF}/leejet/FLUX.1-dev-gguf/resolve/main/flux1-dev-q4_k.gguf",
             f"{HF}/leejet/FLUX.1-dev-gguf/resolve/main/flux1-dev-q4_0.gguf"]]),
        "preset": {"label": "FLUX.1 dev", "steps": 20, "cfg": 1.0, "sampler": "euler", "clip_skip": 0,
                   "style": "prose", "prefix": "", "negative": "", "base": 1024, "guidance": 3.5},
    },
}
PRESETS = {k: v["preset"] for k, v in VARIANTS.items()}


def files(variant: str) -> dict:
    v = VARIANTS[variant]
    f = dict(SHARED)
    f["diffusion"] = v["diffusion"]
    if "dev" in variant:  # don't mistake the photo editor (flux1-kontext-dev) for FLUX.1 dev
        f["diffusion"] = (r"flux1?[-_.]?dev(?!.*kontext).*\.gguf$", v["diffusion"][1])
    return f


def _diffusion(variant: str) -> Path | None:
    p = qwenimage.find("diffusion", files(variant))
    return None if p and "kontext" in p.name.lower() else p


def installed(variant: str) -> bool:
    f = files(variant)
    return bool(_diffusion(variant)) and all(qwenimage.find(r, f) for r in SHARED)


def entry(variant: str) -> dict:
    v = VARIANTS[variant]
    return {"id": variant, "name": v["name"], "arch": "flux", "preset": variant, "builtin": True, "optional": True,
            "installed": installed(variant), "size_gb": v["size_gb"], "note": v["note"]}


def ensure(variant: str, progress=None, diffusion: Path | None = None) -> dict:
    if diffusion is not None:  # a FLUX checkpoint added from Civitai or the folder: fetch only the shared encoders
        out = qwenimage.ensure(progress, dict(SHARED), "FLUX text encoders", 6)
        out["diffusion"] = diffusion
        return out
    return qwenimage.ensure(progress, files(variant), VARIANTS[variant]["name"], VARIANTS[variant]["size_gb"])


def command(variant: str, binary: Path, helptext: str, prompt: str, width: int, height: int, steps: int, cfg: float,
            seed: int, out: Path, sampler: str = "euler", diffusion: Path | None = None,
            guidance: float | None = None) -> list:
    from .imageedit import large_card
    if not imagegen._flag(helptext, "--diffusion-model") or not imagegen._flag(helptext, "--t5xxl"):
        raise ImageError("this build of the image engine can't run FLUX yet; update it (Settings → Updates)")
    f = ensure(variant, diffusion=diffusion)
    cmd = [str(binary), "--diffusion-model", str(f["diffusion"]), "--vae", str(f["vae"]), "--clip_l", str(f["clip_l"]),
           "--t5xxl", str(f["t5xxl"]), "-p", prompt, "-W", str(width), "-H", str(height), "--steps", str(steps),
           "--cfg-scale", f"{cfg:g}", "-s", str(seed), "-o", str(out)]
    g = guidance if guidance is not None else VARIANTS[variant]["preset"]["guidance"]
    if g and imagegen._flag(helptext, "--guidance"):
        cmd += ["--guidance", f"{g:g}"]
    if imagegen._flag(helptext, "--sampling-method"):
        cmd += ["--sampling-method", sampler]
    for flag in ("--diffusion-fa", "--vae-tiling") + (() if large_card() else ("--clip-on-cpu", "--offload-to-cpu")):
        if imagegen._flag(helptext, flag):
            cmd.append(flag)
    return cmd
