"""ComfyUI as ORACLE's picture engine.

The same set-up as the Easy AI Images app: a private Python with PyTorch and ComfyUI built in
ORACLE's data folder (nothing else on the computer is touched), started once and kept running
so the model stays loaded between pictures. If Easy AI Images is already installed, its engine is
used as it is and its helper files (text encoders, decoders) are shared, so nothing is downloaded twice.

ORACLE keeps doing everything around the engine: writing the prompt, Collections, the gallery,
the Adult switch and its checks. Only the painting itself happens here. Each kind of model has a
recipe (steps, guidance, sampler, which helper files it needs) and a small graph is built for it,
sent to ComfyUI over its local web API, and followed over its WebSocket for progress and previews.

Models ComfyUI can't read (GGUF files used by stable-diffusion.cpp) still go to stable-diffusion.cpp.
"""
from __future__ import annotations

import atexit
import base64
import json
import os
import random
import re
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from . import setup

COMFY_VERSION = "0.50.0"  # the version Easy AI Images uses, so its engine can be shared
PYTHON_VERSION = "3.13"
PYTORCH = "https://download.pytorch.org/whl"
COMFY_ZIP = f"https://github.com/Comfy-Org/ComfyUI/archive/refs/tags/v{COMFY_VERSION}.zip"
UV_URL = "https://github.com/astral-sh/uv/releases/latest/download/"
HF = "https://huggingface.co/{repo}/resolve/main/{file}"


class ComfyError(Exception):
    pass


OUT_OF_MEMORY = ("The graphics card (or the computer) ran out of memory. Try a smaller size, fewer pictures at once, "
                 "or a smaller model, and close other heavy apps.")

# ---------------------------------------------------------------- recipes

# Helper files: the parts a bare diffusion model needs to read the prompt and decode the picture.
HELPERS = {
    "clip-l": ("text_encoders", "comfyanonymous/flux_text_encoders", "clip_l.safetensors"),
    "clip-g": ("text_encoders", "Comfy-Org/stable-diffusion-3.5-fp8", "text_encoders/clip_g.safetensors"),
    "t5": ("text_encoders", "comfyanonymous/flux_text_encoders", "t5xxl_fp8_e4m3fn_scaled.safetensors"),
    "qwen3-4b": ("text_encoders", "Comfy-Org/z_image_turbo", "split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors"),
    "qwen3-8b": ("text_encoders", "Comfy-Org/vae-text-encorder-for-flux-klein-9b",
                 "split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors"),
    "qwen3vl-4b": ("text_encoders", "Comfy-Org/Krea-2", "text_encoders/qwen3vl_4b_fp8_scaled.safetensors"),
    "qwen25vl-7b": ("text_encoders", "Comfy-Org/Qwen-Image_ComfyUI",
                    "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"),
    "mistral3": ("text_encoders", "Comfy-Org/flux2-dev", "split_files/text_encoders/mistral_3_small_flux2_fp8.safetensors"),
    "vae-flux": ("vae", "Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors"),
    "vae-flux2": ("vae", "Comfy-Org/vae-text-encorder-for-flux-klein-4b", "split_files/vae/flux2-vae.safetensors"),
    "vae-qwen": ("vae", "Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors"),
    "vae-sd": ("vae", "stabilityai/sd-vae-ft-mse-original", "vae-ft-mse-840000-ema-pruned.safetensors"),
    "vae-sdxl": ("vae", "stabilityai/sdxl-vae", "sdxl_vae.safetensors"),
}

# Per kind of model: native picture area, steps, guidance, sampler, scheduler, size multiple,
# text encoders, decoder, whether a negative prompt does anything, and the step-count for fast ("distilled") files.
FAMILIES = {
    "sd15": dict(name="SD 1.5", area=512 * 512, steps=25, cfg=7.0, sampler="dpmpp_2m", scheduler="karras",
                 text=["clip-l"], vae="vae-sd", negative=True, fast=(8, 1.5, "euler", "sgm_uniform")),
    "sd2": dict(name="SD 2", area=768 * 768, steps=25, cfg=7.0, sampler="dpmpp_2m", scheduler="karras",
                text=[], vae=None, negative=True, fast=(8, 1.5, "euler", "sgm_uniform")),
    "sdxl": dict(name="SDXL", area=1024 * 1024, steps=28, cfg=6.0, sampler="dpmpp_2m", scheduler="karras",
                 text=["clip-l", "clip-g"], vae="vae-sdxl", negative=True, fast=(8, 1.5, "euler", "sgm_uniform")),
    "sd3": dict(name="SD 3", area=1024 * 1024, steps=24, cfg=4.0, sampler="euler", scheduler="sgm_uniform",
                text=["clip-l", "clip-g", "t5"], vae=None, negative=True, fast=(4, 1.0, "euler", "sgm_uniform")),
    "flux1": dict(name="FLUX.1", area=1024 * 1024, steps=20, cfg=3.5, sampler="euler", scheduler="simple",
                  text=["clip-l", "t5"], vae="vae-flux", negative=False, fast=(8, 3.5, "euler", "simple")),
    "flux2": dict(name="FLUX.2", area=1024 * 1024, steps=20, cfg=5.0, sampler="euler", scheduler="simple",
                  text=["qwen3-4b"], vae="vae-flux2", negative=True, fast=(4, 1.0, "euler", "simple")),
    "chroma": dict(name="Chroma", area=1024 * 1024, steps=26, cfg=3.5, sampler="euler", scheduler="beta",
                   text=["t5"], vae="vae-flux", negative=True, fast=(8, 1.0, "euler", "beta")),
    "zimage": dict(name="Z-Image", area=1024 * 1024, steps=25, cfg=4.0, sampler="res_multistep", scheduler="simple",
                   text=["qwen3-4b"], vae="vae-flux", negative=True, fast=(8, 1.0, "res_multistep", "simple")),
    "krea2": dict(name="Krea 2", area=1024 * 1024, steps=28, cfg=4.0, sampler="euler", scheduler="simple",
                  text=["qwen3vl-4b"], vae="vae-qwen", negative=True, fast=(8, 1.0, "euler", "simple")),
    "qwen": dict(name="Qwen-Image", area=1328 * 1328, steps=30, cfg=4.0, sampler="euler", scheduler="simple",
                 text=["qwen25vl-7b"], vae="vae-qwen", negative=True, fast=(8, 1.0, "euler", "simple")),
}
# The text loader each family needs, and the shift some flow models are trained with.
CLIP_TYPE = {"sd15": "stable_diffusion", "sd2": "stable_diffusion", "flux2": "flux2", "chroma": "chroma",
             "zimage": "lumina2", "krea2": "krea2", "qwen": "qwen_image"}
SHIFT = {"zimage": 3.0, "qwen": 3.1, "chroma": 1.0}
FAST = re.compile(r"turbo|lightning|hyper|lcm|dmd|distill|schnell|(^|[^a-z0-9])\d{1,2}[-_ ]?steps?([^a-z]|$)", re.I)

# ORACLE's sampler names (from stable-diffusion.cpp) in ComfyUI's spelling.
SAMPLER_NAMES = {"euler": "euler", "euler_a": "euler_ancestral", "heun": "heun", "dpm2": "dpm_2",
                 "dpm++2s_a": "dpmpp_2s_ancestral", "dpm++2m": "dpmpp_2m", "dpm++2mv2": "dpmpp_2m", "ipndm": "ipndm",
                 "ipndm_v": "ipndm_v", "lcm": "lcm", "ddim_trailing": "ddim", "tcd": "lcm"}


def read_shapes(path: Path, limit: int = 64 * 2**20) -> dict:
    """Tensor name -> shape, from a .safetensors header (a few KB; the weights aren't read)."""
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8:
            raise ComfyError(f"{Path(path).name} isn't a .safetensors file")
        n = struct.unpack("<Q", head)[0]
        if not 2 <= n <= limit:
            raise ComfyError(f"{Path(path).name} isn't a .safetensors file")
        header = json.loads(f.read(n))
    return {k: v.get("shape") for k, v in header.items() if k != "__metadata__" and isinstance(v, dict)}


def identify(shapes: dict, filename: str = "") -> dict:
    """What a model file is, from its tensor names and shapes (the same tell-tales as ComfyUI's own detection).
    {'kind': 'checkpoint'|'diffusion_model'|'lora'|..., 'family', 'variant', 'distilled', 'text', 'vae'}"""
    keys = list(shapes)
    has = lambda pat: any(re.search(pat, k) for k in keys)  # noqa: E731
    if has(r"lora_(up|down|A|B)\b|\.lora\.(up|down)|hada_w1|lokr_w|\.dora_scale"):
        return {"kind": "lora", "family": _lora_family(shapes, keys, has)}
    main = _diffusion(shapes, filename)
    if main:
        text = has(r"^(cond_stage_model|conditioner\.embedders|text_encoders)\.")
        vae = has(r"^(first_stage_model|vae)\.")
        return {"kind": "checkpoint" if text or vae else "diffusion_model", **main, "text": text, "vae": vae}
    return {"kind": "unknown"}


def _diffusion(shapes: dict, filename: str) -> dict | None:
    keys = list(shapes)
    prefix = next((p for p in ("model.diffusion_model.", "diffusion_model.") if any(k.startswith(p) for k in keys)), "")
    shape = lambda k: shapes.get(prefix + k)  # noqa: E731
    have = lambda k: (prefix + k) in shapes  # noqa: E731
    starts = lambda s: any(k.startswith(prefix + s) for k in keys)  # noqa: E731
    distilled = bool(FAST.search(filename))
    if have("input_blocks.0.0.weight"):
        ctx = next((v[1] for k, v in shapes.items() if k.startswith(prefix) and k.endswith("attn2.to_k.weight")), None)
        variant = None if shape("input_blocks.0.0.weight")[1] == 4 else "special"
        fam = {768: "sd15", 1024: "sd2", 2048: "sdxl"}.get(ctx)
        if fam == "sdxl" and not variant and re.search(r"sd_?xl_?turbo", filename, re.I):
            variant = "turbo-512"
        return {"family": fam, "variant": variant if fam else "special", "distilled": distilled}
    if starts("joint_blocks.0.context_block."):
        return {"family": "sd3", "variant": None, "distilled": distilled}
    if have("txtfusion.projector.weight"):
        return {"family": "krea2", "variant": None, "distilled": distilled}
    if starts("double_blocks.0.img_attn.norm.key_norm."):
        if starts("double_stream_modulation_img.lin."):
            t = (shape("txt_in.weight") or [0, 0])[1]
            variant = {7680: "4b", 12288: "9b", 15360: "dev"}.get(t, "special")
            return {"family": "flux2", "variant": variant,
                    "distilled": distilled if variant == "dev" else not re.search("base", filename, re.I)}
        if starts("distilled_guidance_layer."):
            return {"family": "chroma", "variant": None if have("img_in.weight") else "special", "distilled": distilled}
        if shape("img_in.weight") and shape("img_in.weight")[1] != 64:
            return {"family": "flux1", "variant": "special", "distilled": distilled}
        if not have("img_in.weight") or starts("txt_in.individual_token_refiner"):
            return {"family": None, "variant": "special", "distilled": distilled}
        if starts("guidance_in."):
            return {"family": "flux1", "variant": "dev", "distilled": distilled}
        return {"family": "flux1", "variant": "schnell", "distilled": True}
    if have("cap_embedder.1.bias") and starts("noise_refiner.0.attention.k_norm."):
        ok = shape("cap_embedder.1.bias")[0] == 3840 and have("cap_pad_token") and have("x_embedder.weight")
        return {"family": "zimage" if ok else None, "variant": None if ok else "special", "distilled": distilled}
    if have("txt_norm.weight") and starts("transformer_blocks.0.attn.add_k_proj"):
        plain = (shape("txt_norm.weight")[0] == 3584 and not have("time_text_embed.addition_t_embedding.weight")
                 and not re.search("edit|layered", filename, re.I))
        return {"family": "qwen", "variant": None if plain else "special", "distilled": distilled}
    if have("head.modulation") and have("patch_embedding.weight"):
        return {"family": None, "variant": "video", "distilled": distilled}  # Wan video models: not for pictures
    if prefix or starts("transformer_blocks.0.") or starts("double_blocks.0.") or starts("joint_transformer_blocks.0."):
        return {"family": None, "variant": "special", "distilled": distilled}
    return None


def _lora_family(shapes: dict, keys: list, has) -> str | None:
    def width(pat):
        k = next((k for k in keys if re.search(pat, k) and re.search(r"lora_(down|A)|\.lora\.down", k)), None)
        return shapes[k][1] if k and len(shapes[k]) > 1 else None
    if has(r"text_?fusion|txtfusion"):
        return "krea2"
    if has(r"context_refiner|noise_refiner"):
        return "zimage"
    if has(r"joint_blocks"):
        return "sd3"
    if has(r"double_blocks|single_blocks|single_transformer_blocks|double_stream"):
        return "flux2" if has(r"double_stream_modulation|to_qkv_mlp_proj") else "flux1"
    if has(r"transformer_blocks[._]\d+[._](attn[._]add_[kq]_proj|img_mlp|txt_mlp)"):
        return "qwen"
    if has(r"layers[._]\d+[._](attention|feed_forward)[._]"):
        return "zimage"
    ctx = width(r"attn2[._](processor[._])?to_[kv]")
    if ctx == 2048 or has(r"lora_te2_|text_encoder_2"):
        return "sdxl"
    return {1024: "sd2", 768: "sd15"}.get(ctx) or ("sdxl" if has(r"transformer_blocks[._]9|input_blocks_[78]_1_transformer") else None)


def unsupported(info: dict) -> str | None:
    """Why a model can't be painted with through ComfyUI here, or None."""
    if info.get("kind") not in ("checkpoint", "diffusion_model"):
        return "it isn't a picture model"
    fam = info.get("family")
    if not fam or info.get("variant") in ("special", "video"):
        return "it's a special kind of model (an edit, video or add-on model) with no simple recipe yet"
    if fam == "sd3" and not info.get("vae"):
        return "SD 3 files without their own decoder aren't supported"
    if fam == "sd2" and not (info.get("text") and info.get("vae")):
        return "SD 2 files need to be full checkpoints"
    return None


def helpers_for(info: dict) -> list:
    """The helper files a model needs, leaving out what the file already has built in."""
    fam = FAMILIES[info["family"]]
    text = list(fam["text"])
    if info["family"] == "flux2":
        text = ["qwen3-8b"] if info.get("variant") == "9b" else ["mistral3"] if info.get("variant") == "dev" else text
    need = [] if info.get("text") else text
    if not info.get("vae") and fam["vae"]:
        need.append(fam["vae"])
    return need


def settings_for(info: dict, width: int | None = None, height: int | None = None) -> dict:
    """The recipe's steps, guidance, sampler and scheduler for this file."""
    fam = FAMILIES[info["family"]]
    steps, cfg, sampler, scheduler = fam["steps"], fam["cfg"], fam["sampler"], fam["scheduler"]
    if info.get("variant") == "turbo-512":
        steps, cfg, sampler, scheduler = 4, 1.0, "euler_ancestral", "normal"
    elif info["family"] == "flux1" and info.get("variant") == "schnell":
        steps, cfg = 4, 1.0
    elif info["family"] == "flux2" and info.get("variant") == "dev":
        steps, cfg = (4, 1.0) if info.get("distilled") else (20, 4.0)
    elif info.get("distilled"):
        steps, cfg, sampler, scheduler = fam["fast"]
    return {"steps": steps, "cfg": cfg, "sampler": sampler, "scheduler": scheduler, "area": fam["area"]}


# ---------------------------------------------------------------- graphs

class _Graph:
    def __init__(self):
        self.nodes = {}

    def add(self, cls: str, **inputs) -> str:
        nid = str(len(self.nodes) + 1)
        self.nodes[nid] = {"class_type": cls, "inputs": inputs}
        return nid


def build_graph(info: dict, model: str, *, prompt: str, negative: str = "", width: int = 1024, height: int = 1024,
                steps: int = 20, cfg: float = 5.0, sampler: str = "euler", scheduler: str = "simple", seed: int = 1,
                count: int = 1, clip_skip: int = 0, loras: list | None = None, helpers: dict | None = None,
                init_image: str | None = None, strength: float = 0.6, mask: str | None = None,
                prefix: str = "oracle") -> dict:
    """A ComfyUI API graph for one picture (or a batch). helpers: helper id -> file name in its folder.
    loras: [(file, weight)]. init_image / mask: file names in the engine's input folder."""
    fam_id = info["family"]
    fam = FAMILIES[fam_id]
    helpers = helpers or {}
    g = _Graph()
    if info.get("kind") == "checkpoint":
        ck = g.add("CheckpointLoaderSimple", ckpt_name=model)
        unet, clip, vae = [ck, 0], [ck, 1], [ck, 2]
    else:
        unet, clip, vae = [g.add("UNETLoader", unet_name=model, weight_dtype="default"), 0], None, None
    if not info.get("text"):
        names = [helpers[h] for h in helpers_for(info) if HELPERS[h][0] == "text_encoders"]
        if fam_id == "sdxl":
            clip = [g.add("DualCLIPLoader", clip_name1=names[0], clip_name2=names[1], type="sdxl", device="default"), 0]
        elif fam_id == "flux1":
            clip = [g.add("DualCLIPLoader", clip_name1=names[0], clip_name2=names[1], type="flux", device="default"), 0]
        elif fam_id == "sd3":
            clip = [g.add("TripleCLIPLoader", clip_name1=names[0], clip_name2=names[1], clip_name3=names[2]), 0]
        else:
            clip = [g.add("CLIPLoader", clip_name=names[0], type=CLIP_TYPE[fam_id], device="default"), 0]
            if fam_id == "chroma":
                clip = [g.add("T5TokenizerOptions", clip=clip, min_padding=0, min_length=0), 0]
    if not info.get("vae") and fam["vae"]:
        vae = [g.add("VAELoader", vae_name=helpers[fam["vae"]]), 0]
    for file, weight in loras or []:
        lo = g.add("LoraLoader", model=unet, clip=clip, lora_name=file, strength_model=weight, strength_clip=weight)
        unet, clip = [lo, 0], [lo, 1]
    if clip_skip and clip_skip > 1 and fam_id in ("sd15", "sd2", "sdxl"):
        clip = [g.add("CLIPSetLastLayer", clip=clip, stop_at_clip_layer=-int(clip_skip)), 0]
    if fam_id in SHIFT:
        unet = [g.add("ModelSamplingAuraFlow", model=unet, shift=SHIFT[fam_id]), 0]

    guidance = fam_id == "flux1" and info.get("variant") != "schnell" or (fam_id == "flux2" and info.get("variant") == "dev")
    positive = [g.add("CLIPTextEncode", clip=clip, text=prompt), 0]
    if guidance:
        positive = [g.add("FluxGuidance", conditioning=positive, guidance=cfg), 0]
        cfg = 1.0
    if fam["negative"] and cfg > 1 and negative.strip():
        neg = [g.add("CLIPTextEncode", clip=clip, text=negative), 0]
    else:
        neg = [g.add("ConditioningZeroOut", conditioning=positive), 0]

    denoise = 1.0
    if init_image:
        img = [g.add("LoadImage", image=init_image), 0]
        img = [g.add("ImageScale", image=img, upscale_method="lanczos", width=width, height=height, crop="center"), 0]
        latent = [g.add("VAEEncode", pixels=img, vae=vae), 0]
        denoise = max(0.05, min(float(strength), 1.0))
        if mask:
            m = [g.add("LoadImageMask", image=mask, channel="red"), 0]
            latent = [g.add("SetLatentNoiseMask", samples=latent, mask=m), 0]
        if count > 1:
            latent = [g.add("RepeatLatentBatch", samples=latent, amount=count), 0]
    else:
        empty = ("EmptyFlux2LatentImage" if fam_id == "flux2" else
                 "EmptyLatentImage" if fam_id in ("sd15", "sd2", "sdxl") else "EmptySD3LatentImage")
        latent = [g.add(empty, width=width, height=height, batch_size=count), 0]

    if fam_id == "flux2":
        sigmas = [g.add("Flux2Scheduler", steps=steps, width=width, height=height), 0]
        if denoise < 1:
            sigmas = [g.add("SplitSigmasDenoise", sigmas=sigmas, denoise=denoise), 1]
        guider = [g.add("CFGGuider", model=unet, positive=positive, negative=neg, cfg=cfg), 0]
        out = [g.add("SamplerCustomAdvanced", noise=[g.add("RandomNoise", noise_seed=seed), 0], guider=guider,
                     sampler=[g.add("KSamplerSelect", sampler_name=sampler), 0], sigmas=sigmas, latent_image=latent), 0]
    else:
        out = [g.add("KSampler", model=unet, seed=seed, steps=steps, cfg=cfg, sampler_name=sampler, scheduler=scheduler,
                     positive=positive, negative=neg, latent_image=latent, denoise=denoise), 0]
    pixels = [g.add("VAEDecode", samples=out, vae=vae), 0]
    g.add("SaveImage", images=pixels, filename_prefix=prefix)
    return g.nodes


# ---------------------------------------------------------------- where things live

def _image_root() -> Path:
    from .imagegen import root
    return root()


def own_root() -> Path:
    return _image_root() / "comfy"


def _python_in(root: Path) -> Path:
    return root / "venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def _installed(root: Path) -> bool:
    try:
        ok = json.loads((root / "installed.json").read_text()).get("comfy") == COMFY_VERSION
    except Exception:
        return False
    return ok and (root / f"ComfyUI-{COMFY_VERSION}" / "main.py").exists() and _python_in(root).exists()


def easyai_dirs() -> list:
    """Easy AI Images' data folders: the one its settings name, and the default ~/EasyAI."""
    found = []
    home = Path.home()
    if sys.platform == "win32":
        conf = Path(os.environ.get("APPDATA", home / "AppData/Roaming"))
    elif sys.platform == "darwin":
        conf = home / "Library/Application Support"
    else:
        conf = Path(os.environ.get("XDG_CONFIG_HOME", home / ".config"))
    for name in ("Easy AI Images", "easy-ai-images"):
        try:
            d = json.loads((conf / name / "settings.json").read_text()).get("dataDir")
            if d:
                found.append(Path(d))
        except Exception:
            pass
    found.append(home / "EasyAI")
    out = []
    for d in found:
        if d not in out:
            out.append(d)
    return out


def engine() -> dict | None:
    """The engine to use: ORACLE's own if it's set up, else Easy AI Images' (shared, used as it is)."""
    if os.environ.get("ORACLE_COMFY_ROOT"):
        r = Path(os.environ["ORACLE_COMFY_ROOT"])
        return {"root": r, "python": _python_in(r), "comfy": r / f"ComfyUI-{COMFY_VERSION}", "shared": False} if _installed(r) else None
    r = own_root()
    if _installed(r):
        return {"root": r, "python": _python_in(r), "comfy": r / f"ComfyUI-{COMFY_VERSION}", "shared": False}
    for d in easyai_dirs():
        e = d / "engine"
        if _installed(e):
            return {"root": e, "python": _python_in(e), "comfy": e / f"ComfyUI-{COMFY_VERSION}", "shared": True,
                    "models": d / "models"}
    return None


def models_dir() -> Path:
    """Where ORACLE keeps ComfyUI's helper files (text encoders, decoders)."""
    d = own_root() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _data_dir(name: str) -> Path:
    d = own_root() / "data" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _search_dirs(kind: str) -> list:
    """Every folder ComfyUI looks in for one kind of file (ORACLE's own, then Easy AI Images')."""
    from . import imagemodels
    dirs = [models_dir() / kind]
    if kind in ("checkpoints", "diffusion_models", "vae"):
        dirs.append(imagemodels.models_dir())
    if kind == "loras":
        dirs.append(imagemodels.loras_dir())
    for d in easyai_dirs():
        if (d / "models").is_dir():
            dirs.append(d / "models" / kind)
    return dirs


KINDS = ("checkpoints", "diffusion_models", "loras", "vae", "text_encoders", "clip_vision", "embeddings",
         "upscale_models")


def _extra_paths_file() -> Path:
    conf = {}
    for i, kind in enumerate(KINDS):
        for j, d in enumerate(_search_dirs(kind)):
            conf.setdefault(f"oracle{j}", {})[kind] = str(d)
    f = own_root() / "extra-models.yaml"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(conf, indent=1))  # JSON is valid YAML
    return f


def find_helper(hid: str) -> Path | None:
    kind, _repo, file = HELPERS[hid]
    name = Path(file).name
    for d in _search_dirs(kind):
        if (d / name).exists():
            return d / name
    return None


def ensure_helpers(info: dict, progress=None) -> dict:
    """Download the helper files a model needs (once). Returns helper id -> file name."""
    from .imagegen import download
    out = {}
    for hid in helpers_for(info):
        have = find_helper(hid)
        if not have:
            kind, repo, file = HELPERS[hid]
            have = models_dir() / kind / Path(file).name
            have.parent.mkdir(parents=True, exist_ok=True)
            download(HF.format(repo=repo, file=file), have, progress, f"downloading a helper file ({have.name})")
        out[hid] = have.name
    return out


# ---------------------------------------------------------------- settings

def _settings_path() -> Path:
    return _image_root() / "engine.json"


def _settings() -> dict:
    try:
        return json.loads(_settings_path().read_text())
    except Exception:
        return {}


def set_enabled(on: bool):
    s = _settings()
    s["comfy"] = bool(on)
    _settings_path().write_text(json.dumps(s))
    if not on:
        stop()


def enabled() -> bool:
    """ComfyUI paints when it's set up (here or by Easy AI Images), unless switched off in Settings."""
    if os.environ.get("ORACLE_COMFY") == "0":
        return False
    return _settings().get("comfy", True) and engine() is not None


def status() -> dict:
    e = engine()
    p = plan()
    note = _installed_info(e["root"]).get("why", "") if e else ""
    return {"installed": bool(e), "shared": bool(e and e["shared"]), "enabled": enabled(),
            "running": _proc is not None and _proc.poll() is None and bool(_url), "device": _device,
            "version": COMFY_VERSION, "setup_gb": p["gb"], "vendor": p["vendor"], "card": p["card"],
            "gpu": p["gpu"], "possible": p["ok"], "why": p["why"], "note": note,
            "root": str(e["root"]) if e else str(own_root())}


def _installed_info(root: Path) -> dict:
    try:
        return json.loads((Path(root) / "installed.json").read_text())
    except Exception:
        return {}


# ---------------------------------------------------------------- installing

# Graphics cards, oldest first, and what current PyTorch can still do with them.
KEPLER = re.compile(r"\bgtx?\s*(6\d\d|7[0-46-9]\d|74[0-4])\b|\bgt\s*7[1-4]0\b|quadro k(?!620|1200|2200)\d|tesla k\d|\bnvs\b|titan (black|z)\b"
                    r"|^(nvidia )?(geforce )?gtx titan$", re.I)
# Maxwell, Pascal and Volta: the CUDA 12.6 build is the last that has them.
LEGACY = re.compile(r"\b(gtx|gt)\s*(745|750|9\d\d|10\d\d)\b|\bmx\s*\d{3}\b|titan (x|v|xp)\b|quadro [pm]\d|"
                    r"quadro gv|tesla [pmv]\d|\bp\d{3,4}\b", re.I)
AMD_WINDOWS = re.compile(r"\brx\s*(5[3-7]\d{2}|6\d{3}|7\d{3}|9\d{3})|radeon (pro )?w(5|6|7|9)\d{3}|"
                         r"radeon\s*(8060s|8050s|890m|880m|8\d0m|7\d0m|6\d0m)|"
                         r"radeon ai pro", re.I)
NO_INTEL_MAC = ("PyTorch, which ComfyUI runs on, no longer makes a version for Intel Macs, so ComfyUI can't run here. "
                "The built-in engine keeps making your pictures.")
_HW = None


def _machine() -> str:
    import platform
    return platform.machine().lower()


def hardware(refresh: bool = False) -> dict:
    """The graphics card ComfyUI could use: {'vendor', 'name', 'vram_gb', 'driver', 'gfx'} (vendor None: none)."""
    global _HW
    if _HW is not None and not refresh:
        return _HW
    from . import imagegen
    hw = {"vendor": None, "name": "", "vram_gb": 0, "driver": "", "gfx": ""}
    smi = shutil.which("nvidia-smi") or (r"C:\Windows\System32\nvidia-smi.exe" if sys.platform == "win32" else None)
    if smi and Path(smi).exists():
        try:
            kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
            out = subprocess.run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=15, **kw).stdout
            cards = []
            for line in out.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 3:
                    try:
                        cards.append({"vendor": "nvidia", "name": ",".join(parts[:-2]), "vram_gb": round(float(parts[-2]) / 1024),
                                      "driver": parts[-1], "gfx": ""})
                    except ValueError:
                        pass
            if cards:
                _HW = max(cards, key=lambda c: c["vram_gb"])
                return _HW
        except Exception:
            pass
    if sys.platform == "darwin":
        hw.update(vendor="apple", name="Apple Silicon") if _machine() in ("arm64", "aarch64") else hw.update(name="Intel Mac")
    elif sys.platform == "win32":
        cards = []
        for c in imagegen.windows_gpus():
            n, gb = c["name"], round(c["vram_mb"] / 1024)
            if re.search(r"nvidia|geforce|quadro|tesla|rtx", n, re.I):
                cards.append(dict(hw, vendor="nvidia", name=n, vram_gb=gb))  # its driver isn't answering
            elif re.search(r"\b(amd|radeon)\b", n, re.I) and c["vram_mb"] >= 3500:
                cards.append(dict(hw, vendor="amd", name=n, vram_gb=gb))
            elif re.search(r"intel.*\barc\b", n, re.I):
                cards.append(dict(hw, vendor="intel", name=n, vram_gb=gb))
        if cards:
            hw = max(cards, key=lambda c: c["vram_gb"])
    elif sys.platform.startswith("linux"):
        amd = imagegen.amd_gpu()
        if amd:
            hw.update(vendor="amd", name=amd["name"], vram_gb=round(amd["vram_mb"] / 1024), gfx=_rocm_target())
        else:
            for dev in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
                try:
                    ven, cls = (dev / "vendor").read_text().strip().lower(), (dev / "class").read_text().strip().lower()
                except OSError:
                    continue
                if ven == "0x10de":
                    hw.update(vendor="nvidia", name="NVIDIA graphics card")  # but no working driver
                    break
                if ven == "0x8086" and cls.startswith("0x0380"):  # a separate Intel Arc card, not built-in graphics
                    hw.update(vendor="intel", name="Intel Arc")
    _HW = hw
    return hw


def _rocm_target(root: str = "/sys/class/kfd/kfd/topology/nodes") -> str:
    """Linux AMD: the chip family as ROCm names it, e.g. gfx1031 (from the kernel driver's own list)."""
    best = ""
    for props in Path(root).glob("*/properties"):
        try:
            m = re.search(r"^gfx_target_version\s+(\d+)", props.read_text(), re.M)
        except OSError:
            continue
        if m and int(m.group(1)):
            v = int(m.group(1))
            name = f"gfx{v // 10000}{(v // 100) % 100:x}{v % 100:x}"
            best = best or name
    return best


def plan(hw: dict | None = None, platform: str | None = None, machine: str | None = None) -> dict:
    """What setting up ComfyUI would do on this computer: which PyTorch, whether the graphics card is used, or why not.
    ok False means ComfyUI can't help here and the built-in engine stays in charge."""
    hw = hw or hardware()
    platform = platform or sys.platform
    arm = (machine or _machine()) in ("arm64", "aarch64")
    name = hw.get("name") or ""

    def result(kind, gpu=True, ok=True, why="", env=None):
        return {"vendor": kind, "gpu": gpu, "ok": ok, "why": why, "env": env or {}, "card": name or "no graphics card",
                "gb": 6 if kind == "cpu" else 16}

    def no(why):
        return result("cpu", False, False, why)
    v = hw.get("vendor")
    if platform == "darwin":
        return result("apple") if arm else no(NO_INTEL_MAC)
    if v == "nvidia":
        if KEPLER.search(name):
            return no(f"The {name} is too old for current PyTorch, which ComfyUI runs on. "
                      "The built-in engine keeps making your pictures.")
        try:
            drv = float(".".join(hw.get("driver", "").split(".")[:2]))
        except ValueError:
            drv = 0
        if not drv:
            return no("ORACLE can't reach the NVIDIA driver (nvidia-smi doesn't answer). Install or update the driver "
                      "from nvidia.com/drivers, restart the computer, then set up ComfyUI.")
        if drv < 525:
            return no(f"The NVIDIA driver (version {hw['driver']}) is too old for ComfyUI. Update it from "
                      "nvidia.com/drivers (free), then set up ComfyUI.")
        if LEGACY.search(name):
            return result("nvidia-legacy")
        if drv >= 580:
            return result("nvidia")
        if drv >= 570:
            return result("nvidia-cu128")
        if re.search(r"rtx\s*50\d\d|rtx pro \d+ blackwell|\bb\d{3}\b", name, re.I):
            return no(f"The {name} needs NVIDIA driver 570 or newer (this one is {hw['driver']}). Update it from "
                      "nvidia.com/drivers, then set up ComfyUI.")
        return result("nvidia-legacy")  # the CUDA 12.6 build works with every driver from 525 on
    if v == "amd":
        if arm:
            return no("There is no PyTorch for AMD graphics on ARM computers. The built-in engine keeps making your pictures.")
        if platform == "win32":
            if AMD_WINDOWS.search(name):
                return result("amd")
            return no(f"AMD's PyTorch for Windows covers Radeon RX 5000, 6000, 7000 and 9000 cards; the {name} isn't one of them. "
                      "The built-in engine uses it directly and keeps making your pictures.")
        gfx = hw.get("gfx") or ""
        env = {}
        if re.match(r"gfx(8|90[0-9c]$|101)", gfx):
            return no(f"The {name} ({gfx}) is too old for ROCm, AMD's PyTorch for Linux. "
                      "The built-in engine uses it directly through Vulkan.")
        if gfx.startswith("gfx103") and gfx != "gfx1030":
            env["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"  # RX 6600/6700 etc. run ROCm's RX 6800 kernels
        elif gfx.startswith("gfx11") and gfx not in ("gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1152"):
            env["HSA_OVERRIDE_GFX_VERSION"] = "11.0.0"
        return result("amd", env=env)
    if v == "intel":
        if arm:
            return no("There is no PyTorch for Intel graphics on ARM computers.")
        return result("intel")
    return result("cpu", False)


def vendor() -> str:
    return plan()["vendor"]


def torch_args(vend: str, platform: str = sys.platform) -> list:
    """How to get PyTorch for each kind of graphics card (from ComfyUI's installation notes)."""
    base = ["torch", "torchvision", "torchaudio"]
    idx = {"nvidia": "cu130", "nvidia-cu128": "cu128", "nvidia-legacy": "cu126", "intel": "xpu", "cpu": "cpu",
           "amd": "rocm7.2"}.get(vend)
    if vend == "apple":
        return base
    if vend == "amd" and platform == "win32":
        return ["torch[device-all]==2.13.0+rocm10.0.0", "torchvision[device-all]==0.28.0+rocm10.0.0",
                "torchaudio==2.11.0.2+rocm10.0.0", "--index-url", "https://stable.repo.amd.com/rocm/whl-next/"]
    return base + ["--index-url", f"{PYTORCH}/{idx or 'cpu'}"]


def _uv_asset() -> str:
    import platform
    arm = platform.machine().lower() in ("arm64", "aarch64")
    if sys.platform == "win32":
        return "uv-aarch64-pc-windows-msvc.zip" if arm else "uv-x86_64-pc-windows-msvc.zip"
    if sys.platform == "darwin":
        return "uv-aarch64-apple-darwin.tar.gz" if arm else "uv-x86_64-apple-darwin.tar.gz"
    return "uv-aarch64-unknown-linux-gnu.tar.gz" if arm else "uv-x86_64-unknown-linux-gnu.tar.gz"


def _uv(progress=None) -> Path:
    """uv (a fast Python installer), fetched once into the engine folder."""
    exe = "uv.exe" if sys.platform == "win32" else "uv"
    d = own_root() / "uv"
    if (d / exe).exists():
        return d / exe
    if shutil.which("uv") and os.environ.get("ORACLE_COMFY_SYSTEM_UV"):
        return Path(shutil.which("uv"))
    from .imagegen import download
    d.mkdir(parents=True, exist_ok=True)
    asset = _uv_asset()
    arc = d / asset
    download(UV_URL + asset, arc, progress, "getting the Python installer")
    if asset.endswith(".zip"):
        with zipfile.ZipFile(arc) as z:
            for n in z.namelist():
                if Path(n).name in ("uv.exe", "uv"):
                    (d / exe).write_bytes(z.read(n))
    else:
        with tarfile.open(arc) as t:
            for mem in t.getmembers():
                if Path(mem.name).name == "uv" and mem.isfile():
                    (d / exe).write_bytes(t.extractfile(mem).read())
    arc.unlink(missing_ok=True)
    (d / exe).chmod(0o755)
    return d / exe


def clean_env() -> dict:
    """The user's own Python settings must not leak into the engine."""
    env = {k: v for k, v in os.environ.items()
           if not re.match(r"^(PYTHON(PATH|HOME|STARTUP)|VIRTUAL_ENV|CONDA_.*|PIP_.*|UV_(?!NATIVE).*)$", k, re.I)}
    env.update(PYTHONUTF8="1", PYTHONNOUSERSITE="1")
    return env


def _run(cmd: list, env: dict, cwd: Path, progress, label: str):
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    from . import jobs
    p = jobs.track(subprocess.Popen([str(c) for c in cmd], cwd=str(cwd), env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1, **kw))
    tail = []
    for line in p.stdout:
        line = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
        if line:
            tail = (tail + [line])[-12:]
            setup._say(progress, f"{label}: {line[:120]}")
    p.wait()
    jobs.check()
    if p.returncode:
        text = "\n".join(tail)
        if re.search(r"no space left|os error 112|not enough space", text, re.I):
            raise ComfyError("the disk filled up during setup. Free some space and try again.")
        if re.search(r"dns error|failed to fetch|error sending request|connection (refused|reset)|timed out", text, re.I):
            raise ComfyError("setup lost its internet connection. Try again; it continues where it stopped.\n" + text[-400:])
        raise ComfyError(f"a setup step failed ({label}):\n" + "\n".join(tail[-6:]))


def install(progress=None, vend: str | None = None) -> dict:
    """Build a private Python + PyTorch + ComfyUI in ORACLE's data folder. Running it again picks up where it stopped."""
    p = plan()
    if vend is None and not p["ok"]:
        raise ComfyError(p["why"])
    vend = vend or p["vendor"]
    root = own_root()
    root.mkdir(parents=True, exist_ok=True)
    (root / "installed.json").unlink(missing_ok=True)
    need = 6 if vend == "cpu" else 16
    free = shutil.disk_usage(root).free / 1e9
    if free < need:
        raise ComfyError(f"setting up ComfyUI needs about {need} GB of free disk space and there is {free:.0f} GB. "
                         "Settings -> Storage can move ORACLE's big files to another drive.")
    env = dict(clean_env(), UV_CACHE_DIR=str(root / "cache"), UV_PYTHON_INSTALL_DIR=str(root / "python"),
               UV_PYTHON_PREFERENCE="only-managed", UV_NO_CONFIG="1", UV_HTTP_TIMEOUT="300", UV_LINK_MODE="hardlink",
               UV_SYSTEM_CERTS="true", VIRTUAL_ENV=str(root / "venv"))
    steps = 5
    setup._say(progress, f"setting up ComfyUI (1 of {steps}): getting Python")
    uv = _uv(progress)
    _run([uv, "python", "install", PYTHON_VERSION, "--no-bin"], env, root, progress, f"1 of {steps}: Python")
    _run([uv, "venv", "--python", PYTHON_VERSION, "--allow-existing", "venv"], env, root, progress, f"1 of {steps}: Python")
    python = _python_in(root)
    comfy = root / f"ComfyUI-{COMFY_VERSION}"
    if not (comfy / "main.py").exists():
        from .imagegen import download
        arc = root / "comfyui.zip"
        download(COMFY_ZIP, arc, progress, f"setting up ComfyUI (2 of {steps}): getting the image engine")
        tmp = root / "unpacking"
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(arc) as z:
            z.extractall(tmp)
        (tmp / f"ComfyUI-{COMFY_VERSION}").rename(comfy)
        shutil.rmtree(tmp, ignore_errors=True)
        arc.unlink(missing_ok=True)
    targs = os.environ.get("ORACLE_COMFY_TORCH")
    _run([uv, "pip", "install", "--python", python] + (targs.split() if targs else torch_args(vend)), env, root,
         progress, f"3 of {steps}: graphics card software (the big one)")
    _run([uv, "pip", "install", "--python", python, "-r", comfy / "requirements.txt"], env, root, progress,
         f"4 of {steps}: the remaining parts")
    _run([python, "-c", "import torch, torchvision, safetensors, aiohttp, av; print('PyTorch', torch.__version__)"],
         env, root, progress, f"5 of {steps}: checking it all works")
    setup._say(progress, f"5 of {steps}: checking the graphics card")
    found = _device_check(python, dict(env, **p["env"]), root) if vend != "cpu" else {"device": "cpu"}
    info = {"comfy": COMFY_VERSION, "vendor": vend, "device": found.get("device", "cpu"), "card": found.get("name", "")}
    if vend != "cpu" and info["device"] == "cpu":
        info["why"] = ("ComfyUI couldn't use the graphics card" + (f" ({found['error'][:200]})" if found.get("error") else "")
                       + ", so it would run on the processor; the built-in engine stays in charge. "
                       "Updating the graphics driver and setting up again may fix it.")
    (root / "installed.json").write_text(json.dumps(info))
    shutil.rmtree(root / "cache", ignore_errors=True)  # several GB, of no further use
    for old in root.glob("ComfyUI-*"):
        if old != comfy:
            shutil.rmtree(old, ignore_errors=True)
    s = _settings()
    s["comfy"] = "why" not in info  # on the processor alone, the built-in engine is usually as quick
    _settings_path().write_text(json.dumps(s))
    return status()


DEVICE_CHECK = """import json, torch
r = {"device": "cpu"}
try:
    if torch.cuda.is_available():
        r = {"device": "cuda", "name": torch.cuda.get_device_name(0)}
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        r = {"device": "xpu", "name": torch.xpu.get_device_name(0)}
    elif torch.backends.mps.is_available():
        r = {"device": "mps", "name": "Apple GPU"}
    if r["device"] != "cpu":
        x = torch.ones(256, 256, device=r["device"])
        float((x @ x).sum().item())
except Exception as e:
    r = {"device": "cpu", "error": str(e).splitlines()[0] if str(e) else type(e).__name__}
print("ORACLE-DEVICE " + json.dumps(r))
"""


def _device_check(python: Path, env: dict, cwd: Path) -> dict:
    """Does PyTorch really reach the graphics card (driver, chip family)? A small sum on it shows."""
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    try:
        out = subprocess.run([str(python), "-c", DEVICE_CHECK], cwd=str(cwd), env=env, capture_output=True, text=True,
                             errors="replace", timeout=600, **kw)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"device": "cpu", "error": str(e)}
    for line in (out.stdout or "").splitlines():
        if line.startswith("ORACLE-DEVICE "):
            return json.loads(line[len("ORACLE-DEVICE "):])
    tail = [x for x in (out.stderr or "").strip().splitlines() if x.strip()]
    return {"device": "cpu", "error": tail[-1] if tail else f"exit code {out.returncode}"}


# ---------------------------------------------------------------- running the engine

LAUNCHER = '''import os, runpy, sys, threading
parent = int(sys.argv.pop(1))
def watch():
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32")
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x00100000, False, parent)
        if not handle:
            return
        kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0xFFFFFFFF)
    else:
        while sys.stdin.buffer.read(1):
            pass
    os._exit(0)
threading.Thread(target=watch, daemon=True).start()
main = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path[0] = os.path.dirname(main)
runpy.run_path(main, run_name="__main__")
'''

_proc = None
_url = ""
_device = ""
_log: list = []
_lock = threading.RLock()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _remember(stream):
    for line in stream:
        line = line.rstrip()
        if line:
            _log.append(line)
            del _log[:-200]


def _explain_crash(text: str) -> str | None:
    if re.search(r"Torch not compiled with CUDA|no kernel image is available|Found no NVIDIA driver|"
                 r"NVIDIA driver on your system is too old", text, re.I):
        return "the graphics card driver is missing or too old. Update your graphics driver, then try again."
    if re.search(r"DefaultCPUAllocator|MemoryError|paging file is too small", text[-4000:]):
        return OUT_OF_MEMORY
    return None


def start(progress=None) -> str:
    """Start ComfyUI (once) and wait until it answers. Returns its address."""
    global _proc, _url, _device
    with _lock:
        if _proc is not None and _proc.poll() is None and _url:
            return _url
        e = engine()
        if not e:
            raise ComfyError("ComfyUI isn't set up yet: Settings -> Picture engine -> Set up")
        setup._say(progress, "starting the picture engine (ComfyUI; the first start takes a minute)")
        launcher = own_root() / "launch.py"
        launcher.parent.mkdir(parents=True, exist_ok=True)
        launcher.write_text(LAUNCHER)
        port = _free_port()
        args = [str(e["python"]), str(launcher), str(os.getpid()), str(e["comfy"] / "main.py"),
                "--listen", "127.0.0.1", "--disable-auto-launch", "--disable-partner-nodes", "--preview-method", "auto",
                "--base-directory", str(own_root() / "data"), "--models-directory", str(models_dir()),
                "--output-directory", str(_data_dir("output")), "--input-directory", str(_data_dir("input")),
                "--extra-model-paths-config", str(_extra_paths_file()), "--disable-metadata"]
        done = _installed_info(e["root"])
        if done.get("device", "cpu" if done.get("vendor") == "cpu" else "") == "cpu":
            args.append("--cpu")
        args += os.environ.get("ORACLE_COMFY_ARGS", "").split() + ["--port", str(port)]
        kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
        _log.clear()
        _proc = subprocess.Popen(args, cwd=str(e["comfy"]), env=dict(clean_env(), PYTHONUNBUFFERED="1", **plan()["env"]),
                                 stdin=subprocess.DEVNULL if sys.platform == "win32" else subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", **kw)
        threading.Thread(target=_remember, args=(_proc.stdout,), daemon=True).start()
        url = f"http://127.0.0.1:{port}"
        deadline = time.time() + 300
        while time.time() < deadline:
            if _proc.poll() is not None:
                text = "\n".join(_log)
                _proc = None
                raise ComfyError(_explain_crash(text) or "the picture engine stopped while starting:\n" + "\n".join(_log[-8:]))
            try:
                stats = json.loads(urllib.request.urlopen(url + "/api/system_stats", timeout=2).read())
                name = ((stats.get("devices") or [{}])[0].get("name") or "unknown")
                _device = re.sub(r" : (native|cudaMallocAsync)$", "", re.sub(r"^cuda:\d+ ", "", name))
                _url = url
                return url
            except Exception:
                time.sleep(0.4)
            setup._say(progress, "starting the picture engine")
        stop()
        raise ComfyError("the picture engine took too long to start")


def stop():
    global _proc, _url
    with _lock:
        p, _proc, _url = _proc, None, ""
        if p is None or p.poll() is not None:
            return
        try:
            if p.stdin:
                p.stdin.close()
            p.wait(timeout=5)
        except Exception:
            p.kill()


atexit.register(stop)


def free():
    """Let go of the models in graphics memory (so a language model fits), keeping the engine running."""
    if _url:
        try:
            _post("/api/free", {"unload_models": True, "free_memory": True}, timeout=10)
        except Exception:
            pass


def _post(path: str, body: dict, timeout: int = 30) -> dict:
    req = urllib.request.Request(_url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        raw = urllib.request.urlopen(req, timeout=timeout).read()
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            err = json.loads(raw)
        except Exception:
            raise ComfyError(f"the picture engine refused the job (HTTP {e.code})")
        raise ComfyError(_explain_refusal(err))
    return json.loads(raw) if raw.strip() else {}


def _explain_refusal(err: dict) -> str:
    """ComfyUI checks a graph before running it; say what it didn't like in a line."""
    bits = []
    for node in (err.get("node_errors") or {}).values():
        for e in node.get("errors", []):
            bits.append(f"{node.get('class_type')}: {e.get('message')} {e.get('details', '')}".strip())
    msg = (err.get("error") or {}).get("message", "") if isinstance(err.get("error"), dict) else str(err.get("error", ""))
    return "the picture engine refused the job: " + "; ".join([msg] + bits)[:600]


def _explain_error(kind: str, message: str) -> str:
    text = f"{kind} {message}"
    if re.search(r"OutOfMemory|out of memory|not enough memory|can't allocate", text, re.I):
        return OUT_OF_MEMORY
    if re.search(r"size mismatch|shapes cannot be multiplied|Error\(s\) in loading", message, re.I):
        return "these files don't fit together (a LoRA or helper may be made for a different kind of model)"
    if re.search(r"invalid load key|HeaderTooLarge|InvalidHeader|incomplete metadata|unexpected EOF", message, re.I):
        return "the model file seems damaged. Delete it and download it again."
    return f"the picture engine failed: {kind}: {message[:400]}"


class _WebSocket:
    """Just enough of a WebSocket client for ComfyUI's progress messages (standard library only)."""

    def __init__(self, url: str, timeout: float = 5):
        host, port = url.split("//", 1)[1].split("/", 1)[0].split(":")
        path = "/" + url.split("//", 1)[1].split("/", 1)[1]
        self.sock = socket.create_connection((host, int(port)), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                           f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ComfyError("the picture engine closed its progress channel")
            head += chunk
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise ComfyError("the picture engine refused its progress channel")
        self.buf = head.split(b"\r\n\r\n", 1)[1]

    def _read(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def recv(self):
        """(opcode, payload) of the next whole message; raises socket.timeout when nothing arrives."""
        data, op = b"", None
        while True:
            b1, b2 = self._read(2)
            n = b2 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            mask = self._read(4) if b2 & 0x80 else None
            payload = self._read(n)
            if mask:
                payload = bytes(c ^ mask[i % 4] for i, c in enumerate(payload))
            code = b1 & 0x0F
            if code == 9:  # ping
                self._send(10, payload)
                continue
            if code == 8:
                raise ConnectionError("closed")
            if code in (1, 2):
                op = code
            data += payload
            if b1 & 0x80:
                return op, data

    def _send(self, op: int, payload: bytes):
        mask = os.urandom(4)
        n = len(payload)
        head = bytes([0x80 | op]) + (bytes([0x80 | n]) if n < 126 else bytes([0xFE]) + struct.pack(">H", n))
        self.sock.sendall(head + mask + bytes(c ^ mask[i % 4] for i, c in enumerate(payload)))

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def run(graph: dict, progress=None, preview: Path | None = None, verb: str = "painting", timeout: int = 2700) -> list:
    """Queue a graph, report its steps (with half-painted previews), and return the saved files."""
    from . import jobs
    from .imagegen import PREVIEW_MARK
    client = f"oracle-{random.randint(1, 1 << 30)}"
    ws = _WebSocket(f"{_url.replace('http', 'ws', 1)}/ws?clientId={client}")
    ws.sock.settimeout(1.0)
    files, pid, done, last_preview = [], None, False, 0.0
    try:
        pid = _post("/api/prompt", {"prompt": graph, "client_id": client}).get("prompt_id")
        if not pid:
            raise ComfyError("the picture engine didn't accept the job")
        setup._say(progress, f"{verb}: loading the model")
        deadline = time.time() + timeout
        while not done:
            if time.time() > deadline:
                raise ComfyError(f"the picture engine took longer than {timeout // 60} minutes")
            if _proc is None or _proc.poll() is not None:
                raise ComfyError(_explain_crash("\n".join(_log)) or "the picture engine stopped:\n" + "\n".join(_log[-6:]))
            try:
                jobs.check()
            except jobs.Cancelled:
                _cancel(pid)
                raise
            try:
                op, data = ws.recv()
            except (socket.timeout, TimeoutError):
                continue
            if op == 2:  # a preview picture: 4 bytes kind, 4 bytes format, then the image
                kind = struct.unpack(">I", data[:4])[0]
                start_at = 8 if kind == 1 else (8 + struct.unpack(">I", data[4:8])[0]) if kind == 4 else None
                if preview and start_at is not None and time.time() - last_preview > 0.8:
                    try:
                        preview.write_bytes(data[start_at:])
                        last_preview = time.time()
                    except OSError:
                        pass
                continue
            msg = json.loads(data)
            t, d = msg.get("type"), msg.get("data") or {}
            if d.get("prompt_id") not in (None, pid):
                continue
            if t == "progress":
                a, b = int(d.get("value", 0)), int(d.get("max", 0) or 1)
                mark = f" {PREVIEW_MARK.format(preview.name)}" if preview and last_preview else ""
                setup._say(progress, f"{verb}: step {a} of {b} ({a * 100 // b}%){mark}")
            elif t == "executing" and d.get("node") is None and d.get("prompt_id") == pid:
                done = _finished(pid, files)
            elif t == "executing":
                cls = (graph.get(str(d["node"])) or {}).get("class_type", "")
                if cls == "VAEDecode":
                    setup._say(progress, f"{verb}: decoding the " + ("frames" if verb == "filming" else "image"))
            elif t == "executed":
                for img in (d.get("output") or {}).get("images", []):
                    if img.get("type") == "output":
                        files.append(_data_dir("output") / img.get("subfolder", "") / img["filename"])
            elif t == "execution_success":
                done = True
            elif t == "execution_interrupted":
                raise ComfyError("the picture was stopped")
            elif t == "execution_error":
                raise ComfyError(_explain_error(str(d.get("exception_type")), str(d.get("exception_message"))))
            elif t == "status" and pid and not (d.get("status") or {}).get("exec_info", {}).get("queue_remaining"):
                done = _finished(pid, files)  # in case a success message was missed
    finally:
        ws.close()
    return files


def _finished(pid: str, files: list) -> bool:
    try:
        hist = json.loads(urllib.request.urlopen(f"{_url}/api/history/{pid}", timeout=5).read()).get(pid)
    except Exception:
        return False
    if not hist:
        return False
    st = hist.get("status") or {}
    if st.get("status_str") == "error":
        for name, d in st.get("messages", []):
            if name == "execution_error":
                raise ComfyError(_explain_error(str(d.get("exception_type")), str(d.get("exception_message"))))
        raise ComfyError("the picture engine failed")
    if not st.get("completed"):
        return False
    if not files:
        for out in (hist.get("outputs") or {}).values():
            for img in out.get("images", []):
                if img.get("type") == "output":
                    files.append(_data_dir("output") / img.get("subfolder", "") / img["filename"])
    return True


def _cancel(pid: str):
    for path, body in (("/api/queue", {"delete": [pid]}), ("/api/interrupt", {})):
        try:
            _post(path, body, timeout=5)
        except Exception:
            pass


# ---------------------------------------------------------------- painting

def model_file(m: dict) -> Path:
    from . import imagemodels
    return imagemodels.models_dir() / m["file"]


_info_cache: dict = {}


def model_info(m: dict) -> dict | None:
    """What ComfyUI makes of an ORACLE model entry (None: not a .safetensors file ComfyUI can read)."""
    if not str(m.get("file") or "").endswith(".safetensors"):
        return None
    f = model_file(m)
    if not f.exists():
        return None
    key = (str(f), f.stat().st_size)
    if key not in _info_cache:
        try:
            _info_cache[key] = identify(read_shapes(f), f.name)
        except Exception:
            _info_cache[key] = {"kind": "unknown"}
    return _info_cache[key]


def can_paint(m: dict) -> bool:
    """True when ComfyUI is on and has a recipe for this model."""
    if not enabled():
        return False
    info = model_info(m)
    return bool(info) and unsupported(info) is None


def _stage_input(path: str, name: str) -> str:
    """Copy a picture into the engine's input folder (that's where ComfyUI's LoadImage reads from)."""
    dest = _data_dir("input") / f"{name}-{int(time.time() * 1000)}{Path(path).suffix or '.png'}"
    shutil.copyfile(path, dest)
    return dest.name


def paint(m: dict, *, prompt: str, negative: str, width: int, height: int, seed: int, steps: int | None,
          cfg: float | None, sampler: str | None, clip_skip: int, loras: list, out: Path, progress=None,
          init_image: str | None = None, strength: float = 0.6, mask: str | None = None, count: int = 1) -> dict:
    """Paint with ComfyUI. loras: [(file, weight)]. Returns the settings actually used. Raises ComfyError."""
    info = model_info(m)
    why = unsupported(info) if info else "it isn't a .safetensors file"
    if why:
        raise ComfyError(f"ComfyUI can't paint with {m.get('name')}: {why}")
    rec = settings_for(info)
    helpers = ensure_helpers(info, progress)
    start(progress)
    steps = int(steps or rec["steps"])
    cfg = float(rec["cfg"] if cfg in (None, "") or float(cfg) <= 0 else cfg)
    guided = (info["family"] == "flux1" and info.get("variant") != "schnell") or \
        (info["family"] == "flux2" and info.get("variant") == "dev")
    if guided and cfg <= 1:  # FLUX guidance, not CFG: ORACLE's FLUX presets keep CFG at 1
        cfg = float(rec["cfg"] if rec["cfg"] > 1 else 3.5)
    comfy_sampler = SAMPLER_NAMES.get(sampler or "", "") or rec["sampler"]
    scheduler = rec["scheduler"]
    if m.get("preset") == "lightning" or (sampler in (None, "", "euler") and info.get("distilled")):
        scheduler = "sgm_uniform"
    if comfy_sampler in ("euler_ancestral", "dpmpp_2s_ancestral") and scheduler == "karras" and info["family"] != "sd15":
        scheduler = "normal"
    mult = 64 if info["family"] in ("sd15", "sd2", "sdxl") else 16
    width, height = (max(256, min(int(v) // mult * mult, 2048)) for v in (width, height))
    staged = []
    try:
        if init_image:
            staged.append(_stage_input(init_image, "start"))
        if mask:
            staged.append(_stage_input(mask, "mask"))
        graph = build_graph(info, m["file"], prompt=prompt, negative=negative, width=width, height=height, steps=steps,
                            cfg=cfg, sampler=comfy_sampler, scheduler=scheduler, seed=seed, count=count,
                            clip_skip=clip_skip, loras=loras, helpers=helpers,
                            init_image=staged[0] if init_image else None,
                            strength=max(0.15, min(float(strength), 1.0 if mask else 0.95)),
                            mask=staged[-1] if mask else None, prefix=f"oracle-{seed}")
        preview = Path(out).with_name(Path(out).stem + ".preview.png")
        try:
            files = run(graph, progress, preview=preview)
        finally:
            preview.unlink(missing_ok=True)
    finally:
        for name in staged:
            (_data_dir("input") / name).unlink(missing_ok=True)
    files = [f for f in files if f.exists()]
    if not files:
        raise ComfyError("the picture engine finished without saving a picture")
    shutil.move(str(files[0]), str(out))
    extra = []
    for i, f in enumerate(files[1:], 2):
        dest = Path(out).with_name(f"{Path(out).stem}-{i}.png")
        shutil.move(str(f), str(dest))
        extra.append(str(dest))
    return {"engine": "comfyui", "family": info["family"], "steps": steps, "cfg": cfg, "sampler": comfy_sampler,
            "scheduler": scheduler, "width": width, "height": height, "device": _device, "extra": extra}


# ---------------------------------------------------------------- video (Wan, filmed the way Easy AI Images does)

W21 = "Comfy-Org/Wan_2.1_ComfyUI_repackaged"
W22 = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
HELPERS.update({
    "umt5": ("text_encoders", W22, "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
    "vae-wan21": ("vae", W21, "split_files/vae/wan_2.1_vae.safetensors"),
    "vae-wan22": ("vae", W22, "split_files/vae/wan2.2_vae.safetensors"),
    "wan21-1.3b": ("diffusion_models", W21, "split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors"),
    "wan22-5b": ("diffusion_models", W22, "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors"),
    "wan22-t2v-high": ("diffusion_models", W22, "split_files/diffusion_models/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors"),
    "wan22-t2v-low": ("diffusion_models", W22, "split_files/diffusion_models/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors"),
    "wan22-i2v-high": ("diffusion_models", W22, "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"),
    "wan22-i2v-low": ("diffusion_models", W22, "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"),
})

# ORACLE's video model id -> how ComfyUI films it (Easy AI Images' settings; sizes are multiples of `mult`).
# GB: what the first clip downloads, before any file already on the computer is counted.
FILMS = {
    "wan21-1.3b": dict(kind="wan21", model="wan21-1.3b", vae="vae-wan21", steps=25, cfg=6.0, sampler="uni_pc",
                       shift=8.0, mult=16, gb=9.8),
    "wan22-5b": dict(kind="wan22-5b", model="wan22-5b", vae="vae-wan22", steps=20, cfg=5.0, sampler="uni_pc",
                     shift=8.0, mult=32, gb=18.1),
    "wan22-14b": dict(kind="wan22-14b", model="wan22-t2v-high", partner="wan22-t2v-low",
                      image_model="wan22-i2v-high", image_partner="wan22-i2v-low", vae="vae-wan21", steps=20,
                      cfg=3.5, sampler="euler", shift=5.0, mult=16, gb=35.6),
}


def can_film(model_id: str) -> bool:
    """True when ComfyUI is on and has a recipe for this video model."""
    return enabled() and model_id in FILMS


def film_files(model_id: str, image: bool = False) -> list:
    """Helper ids one clip needs (the diffusion model first)."""
    r = FILMS[model_id]
    pick = (lambda k: r.get("image_" + k) or r.get(k)) if image else r.get
    return [h for h in (pick("model"), pick("partner"), "umt5", r["vae"]) if h]


def build_video_graph(model_id: str, files: dict, *, prompt: str, negative: str, width: int, height: int,
                      frames: int, fps: int, seed: int, steps: int, cfg: float, shift: float,
                      start_image: str | None = None, prefix: str = "oracle-video") -> dict:
    """A ComfyUI API graph for one Wan clip. files: helper id -> file name; start_image: in the input folder."""
    r = FILMS[model_id]
    image = bool(start_image)
    names = film_files(model_id, image)
    g = _Graph()

    def unet(hid):
        u = [g.add("UNETLoader", unet_name=files[hid], weight_dtype="default"), 0]
        return [g.add("ModelSamplingSD3", model=u, shift=shift), 0]

    model = unet(names[0])
    partner = unet(names[1]) if r.get("partner") else None
    clip = [g.add("CLIPLoader", clip_name=files["umt5"], type="wan", device="default"), 0]
    vae = [g.add("VAELoader", vae_name=files[r["vae"]]), 0]
    positive = [g.add("CLIPTextEncode", clip=clip, text=prompt), 0]
    if cfg > 1:
        negative_c = [g.add("CLIPTextEncode", clip=clip, text=negative), 0]
    else:  # at CFG 1 the negative side is never read
        negative_c = [g.add("ConditioningZeroOut", conditioning=positive), 0]
    picture = None
    if image:
        picture = [g.add("LoadImage", image=start_image), 0]
        picture = [g.add("ImageScale", image=picture, upscale_method="lanczos", width=width, height=height,
                         crop="center"), 0]
    size = dict(width=width, height=height, length=frames, batch_size=1)
    if r["kind"] == "wan22-5b":
        latent = [g.add("Wan22ImageToVideoLatent", vae=vae, **size, **({"start_image": picture} if picture else {})), 0]
    elif picture:
        node = g.add("WanImageToVideo", positive=positive, negative=negative_c, vae=vae, start_image=picture, **size)
        positive, negative_c, latent = [node, 0], [node, 1], [node, 2]
    else:
        latent = [g.add("EmptyHunyuanLatentVideo", **size), 0]
    common = dict(steps=steps, cfg=cfg, sampler_name=r["sampler"], scheduler="simple", positive=positive,
                  negative=negative_c)
    if partner:  # Wan 2.2 14B: the high-noise expert shapes the motion, the low-noise one finishes it
        half = max(1, steps // 2)
        begun = [g.add("KSamplerAdvanced", model=model, add_noise="enable", noise_seed=seed, latent_image=latent,
                       start_at_step=0, end_at_step=half, return_with_leftover_noise="enable", **common), 0]
        done = [g.add("KSamplerAdvanced", model=partner, add_noise="disable", noise_seed=0, latent_image=begun,
                      start_at_step=half, end_at_step=10000, return_with_leftover_noise="disable", **common), 0]
    else:
        done = [g.add("KSampler", model=model, seed=seed, latent_image=latent, denoise=1.0, **common), 0]
    pixels = [g.add("VAEDecode", samples=done, vae=vae), 0]
    clip_out = [g.add("CreateVideo", images=pixels, fps=float(fps)), 0]
    g.add("SaveVideo", video=clip_out, filename_prefix=prefix, format="mp4", **{"format.codec": "h264"})
    return g.nodes


def ensure_film_files(model_id: str, image: bool = False, progress=None) -> dict:
    """Download what a clip needs (once), reusing any copy already on the computer. Returns id -> file name."""
    from .imagegen import download
    out = {}
    for hid in film_files(model_id, image):
        have = find_helper(hid)
        if not have:
            kind, repo, file = HELPERS[hid]
            have = models_dir() / kind / Path(file).name
            have.parent.mkdir(parents=True, exist_ok=True)
            what = "the video model" if kind == "diffusion_models" else "a video helper file"
            download(HF.format(repo=repo, file=file), have, progress, f"downloading {what} ({have.name})")
        out[hid] = have.name
    return out


def film(model_id: str, *, prompt: str, negative: str, width: int, height: int, frames: int, fps: int, seed: int,
         steps: int | None = None, cfg: float | None = None, shift: float | None = None,
         init_image: str | None = None, progress=None) -> dict:
    """Film one clip with ComfyUI. Returns {path (an MP4 in the engine's output folder), settings used}."""
    if model_id not in FILMS:
        raise ComfyError(f"ComfyUI has no recipe for the video model {model_id!r}")
    r = FILMS[model_id]
    files = ensure_film_files(model_id, bool(init_image), progress)
    start(progress)
    steps = max(1, min(int(steps or r["steps"]), 80))
    cfg = float(r["cfg"] if cfg in (None, "") else cfg)
    shift = float(r["shift"] if shift in (None, "") else shift)
    mult = r["mult"]
    width, height = (max(256, min(int(v) // mult * mult, 1280)) for v in (width, height))
    frames = max(5, (int(frames) - 1) // 4 * 4 + 1)
    staged = _stage_input(init_image, "start") if init_image else None
    try:
        graph = build_video_graph(model_id, files, prompt=prompt, negative=negative, width=width, height=height,
                                  frames=frames, fps=fps, seed=seed, steps=steps, cfg=cfg, shift=shift,
                                  start_image=staged, prefix=f"oracle-video-{seed}")
        out = [f for f in run(graph, progress, verb="filming", timeout=3 * 3600) if f.exists()]
    finally:
        if staged:
            (_data_dir("input") / staged).unlink(missing_ok=True)
    if not out:
        raise ComfyError("the video engine finished without saving a clip")
    return {"path": out[0], "width": width, "height": height, "frames": frames, "steps": steps, "cfg": cfg,
            "shift": shift, "sampler": r["sampler"], "device": _device}
