"""Image models and LoRAs: the built-in SDXL-Lightning plus anything the user adds.

Models can be added from a Civitai link, a Hugging Face link, a local .safetensors file,
or by copying files into the models folder. Each file's tensor names reveal its family
(SDXL, SD 1.5, FLUX, LoRA); Civitai's "base model" field and the file name refine that
(Illustrious, NoobAI, Pony), which picks sensible default settings (a preset).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import setup

BUILTIN = "sdxl-lightning"

PRESETS = {
    # steps, cfg, sampler, clip skip, prompt style, quality prefix/negative, native size
    "lightning": {"label": "SDXL-Lightning", "steps": 4, "cfg": 1.0, "sampler": "euler", "clip_skip": 0,
                  "style": "prose", "prefix": "", "negative": "blurry, low quality, jpeg artifacts, deformed, "
                  "extra fingers, watermark, text, signature", "base": 1024},
    "sdxl": {"label": "SDXL", "steps": 28, "cfg": 6.0, "sampler": "euler_a", "clip_skip": 0, "style": "prose",
             "prefix": "", "negative": "blurry, low quality, jpeg artifacts, deformed, bad anatomy, extra fingers, "
             "watermark, text, signature", "base": 1024},
    "illustrious": {"label": "Illustrious", "steps": 28, "cfg": 6.0, "sampler": "euler_a", "clip_skip": 2,
                    "style": "tags", "prefix": "masterpiece, best quality, amazing quality, very aesthetic, absurdres, ",
                    "negative": "worst quality, low quality, normal quality, lowres, bad anatomy, bad hands, extra "
                    "digits, fewer digits, missing fingers, blurry, jpeg artifacts, signature, watermark, username, "
                    "text, error", "base": 1024},
    "pony": {"label": "Pony", "steps": 25, "cfg": 6.0, "sampler": "euler_a", "clip_skip": 2, "style": "tags",
             "prefix": "score_9, score_8_up, score_7_up, ", "negative": "score_6, score_5, score_4, worst quality, "
             "low quality, bad anatomy, bad hands, blurry, watermark, text", "base": 1024},
    "sd15": {"label": "SD 1.5", "steps": 25, "cfg": 7.0, "sampler": "euler_a", "clip_skip": 0, "style": "prose",
             "prefix": "", "negative": "blurry, low quality, deformed, bad anatomy, extra fingers, watermark, text",
             "base": 512},
}
from .qwenimage import PRESET as _QWEN_PRESET, ID as QWEN  # noqa: E402

PRESETS["qwen"] = _QWEN_PRESET
from .zimage import PRESET as _Z_PRESET, ID as ZIMAGE  # noqa: E402

PRESETS["zimage"] = _Z_PRESET
from .flux import PRESETS as _FLUX_PRESETS  # noqa: E402

PRESETS.update(_FLUX_PRESETS)
# Models only ComfyUI reads: its recipe for the kind of model picks steps, guidance and sampler.
PRESETS["comfy"] = {"label": "ComfyUI recipe", "steps": 0, "cfg": 0, "sampler": "", "clip_skip": 0, "style": "prose",
                    "prefix": "", "negative": "blurry, low quality, deformed, bad anatomy, watermark, text",
                    "base": 1024, "recipe": True}
OPTIONAL = ("qwen-image", "z-image-turbo", "flux-schnell", "flux-dev")
SAMPLERS = ["euler", "euler_a", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "dpm++2mv2", "ipndm", "ipndm_v", "lcm", "ddim_trailing", "tcd"]


class ModelError(Exception):
    pass


def models_dir() -> Path:
    from .imagegen import root
    d = root() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def loras_dir() -> Path:
    from .imagegen import root
    d = root() / "loras"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _registry_path() -> Path:
    from .imagegen import root
    return root() / "models.json"


def _load() -> dict:
    try:
        return json.loads(_registry_path().read_text())
    except Exception:
        return {"models": {}, "loras": {}, "default": BUILTIN}


def _save(reg: dict):
    p = _registry_path()
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, indent=1))
    tmp.replace(p)


# ---------------------------------------------------------------- what is this file?

def safetensors_keys(path: Path, limit: int = 64 * 2**20) -> tuple:
    """(tensor names, metadata) from a .safetensors header, without loading the weights."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if not 0 < n <= limit:
            raise ModelError(f"{path.name} isn't a valid .safetensors file")
        header = json.loads(f.read(n))
    meta = header.pop("__metadata__", {}) or {}
    return list(header), meta


def classify(path: Path, hint: str = "") -> dict:
    """{'kind': 'model'|'lora', 'arch': 'sdxl'|'sd15'|'flux'|..., 'preset': ...}"""
    keys, meta = safetensors_keys(path)
    joined = "\n".join(keys[:4000])
    text = f"{path.name} {hint} {json.dumps(meta)[:4000]}".lower()
    if re.search(r"lora_unet_|lora_te|\.lora_down\.|\.lora_up\.|\.lora_a\.|\.lora_b\.|lora\.down|hada_", joined, re.I):
        kind = "lora"
    else:
        kind = "model"
    if "double_blocks" in joined or "single_blocks" in joined:
        arch = "flux"
    elif "joint_blocks" in joined:
        arch = "sd3"
    elif ("conditioner.embedders.1" in joined or "label_emb" in joined or "text_encoder_2" in joined
          or "lora_te2_" in joined or "add_embedding" in joined or "ss_base_model_version\": \"sdxl" in text):
        arch = "sdxl"
    elif ("cond_stage_model" in joined or "lora_te_text_model" in joined or "model.diffusion_model.input_blocks" in joined
          or "ss_base_model_version\": \"sd_v1" in text):
        arch = "sd15"
    else:
        arch = "sdxl" if "xl" in text else "unknown"
    if arch == "sdxl":
        preset = ("illustrious" if re.search(r"illustrious|noobai|noob[-_ ]?ai|\bwai\b|wai[-_]", text) else
                  "pony" if "pony" in text else "lightning" if "lightning" in text else "sdxl")
    elif arch == "sd15":
        preset = "sd15"
    elif arch == "flux":
        preset = "flux-schnell" if "schnell" in text else "flux-dev"
    else:
        preset = "sdxl"
    return {"kind": kind, "arch": arch, "preset": preset}


def _unique_id(name: str, taken) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "model"
    i, mid = 1, base
    while mid in taken or mid == BUILTIN or mid in OPTIONAL:
        i += 1; mid = f"{base}-{i}"
    return mid


def register(path: Path, name: str = "", hint: str = "", source: str = "", preset: str = "") -> dict:
    info = classify(path, hint)
    family = None
    if info["arch"] in ("sd3", "unknown", "flux"):
        # Kinds stable-diffusion.cpp can't take from a .safetensors file (Z-Image, Qwen-Image, FLUX.2, Chroma,
        # SD 3, bare FLUX.1 diffusion models...) can still be painted with through ComfyUI.
        from . import comfy
        try:
            ci = comfy.identify(comfy.read_shapes(path), path.name)
        except Exception:
            ci = {"kind": "unknown"}
        if ci.get("kind") in ("checkpoint", "diffusion_model") and not comfy.unsupported(ci):
            if info["arch"] != "flux" or ci["kind"] == "diffusion_model" or ci["family"] != "flux1":
                info = {"kind": "model", "arch": "comfy", "preset": "comfy"}
                family = ci["family"]
    if info["kind"] == "model" and info["arch"] == "sd3":
        raise ModelError(f"{path.name} is an SD3 model, which ORACLE can't run yet; SDXL (incl. Illustrious, NoobAI, "
                         "Pony), SD 1.5 and FLUX.1 work.")
    if info["kind"] == "lora" and info["arch"] == "flux":
        raise ModelError(f"{path.name} is a FLUX LoRA; ORACLE can only use SDXL and SD 1.5 LoRAs so far")
    if info["kind"] == "model" and info["arch"] == "unknown":
        raise ModelError(f"couldn't recognise {path.name} as an SDXL or SD 1.5 model")
    reg = _load()
    group = "loras" if info["kind"] == "lora" else "models"
    for k, v in reg[group].items():  # re-adding the same file updates it
        if v["file"] == path.name:
            mid = k
            break
    else:
        mid = _unique_id(name or path.stem, reg[group])
    entry = {"id": mid, "name": name or path.stem, "file": path.name, "arch": info["arch"],
             "preset": preset if preset in PRESETS else info["preset"], "source": source,
             "size": path.stat().st_size, "added": time.time()}
    if family:
        entry["family"] = family
        entry["preset"] = "comfy"
    reg[group][mid] = entry
    _save(reg)
    return dict(entry, kind=info["kind"])


def rescan() -> list:
    """Register any .safetensors files copied into the models / loras folders by hand."""
    from .imagegen import MODEL
    known = {v["file"] for g in ("models", "loras") for v in _load()[g].values()}
    skip = {MODEL["file"], MODEL["vae_file"]} | {f for f in known}
    added = []
    for folder in (models_dir(), loras_dir()):
        for f in sorted(folder.glob("*.safetensors")):
            if f.name in skip or f.name.endswith((".part", ".vae.safetensors")) or "vae" in f.name.lower():
                continue
            try:
                added.append(register(f, source="folder"))
            except Exception:
                continue
    return added


def listing() -> dict:
    reg = _load()
    from .imagegen import MODEL
    builtin = {"id": BUILTIN, "name": MODEL["name"], "arch": "sdxl", "preset": "lightning", "builtin": True,
               "installed": (models_dir() / MODEL["file"]).exists()}
    from . import qwenimage
    from . import flux, zimage
    models = [builtin, zimage.entry(), qwenimage.entry()] + [flux.entry(v) for v in flux.VARIANTS] + [dict(v, installed=(models_dir() / v["file"]).exists()) for v in reg["models"].values()]
    loras = [dict(v, installed=(loras_dir() / v["file"]).exists()) for v in reg["loras"].values()]
    default = reg.get("default", BUILTIN)
    if default not in (BUILTIN,) + OPTIONAL and default not in reg["models"]:
        default = BUILTIN
    return {"models": models, "loras": loras, "default": default, "presets": PRESETS, "samplers": SAMPLERS,
            "civitai_key": bool(civitai_token())}


def get(model_id: str | None) -> dict:
    model_id = model_id or _load().get("default", BUILTIN)
    if model_id == QWEN:
        from . import qwenimage
        return qwenimage.entry()
    if model_id == ZIMAGE:
        from . import zimage
        return zimage.entry()
    if model_id in ("flux-schnell", "flux-dev"):
        from . import flux
        return flux.entry(model_id)
    if model_id == BUILTIN:
        from .imagegen import MODEL
        return {"id": BUILTIN, "name": MODEL["name"], "arch": "sdxl", "preset": "lightning", "file": MODEL["file"],
                "builtin": True}
    m = _load()["models"].get(model_id)
    if not m:
        raise ModelError(f"no image model called {model_id!r}")
    if not (models_dir() / m["file"]).exists():
        raise ModelError(f"the file for {m['name']} is missing from {models_dir()}")
    return m


def set_default(model_id: str):
    reg = _load()
    if model_id not in (BUILTIN,) + OPTIONAL and model_id not in reg["models"]:
        raise ModelError("no such model")
    reg["default"] = model_id
    _save(reg)


def set_preset(model_id: str, preset: str):
    reg = _load()
    if model_id in reg["models"] and preset in PRESETS:
        reg["models"][model_id]["preset"] = preset
        _save(reg)


def remove(item_id: str, kind: str = "model"):
    reg = _load()
    group = "loras" if kind == "lora" else "models"
    m = reg[group].pop(item_id, None)
    if not m:
        raise ModelError("no such item")
    f = (loras_dir() if kind == "lora" else models_dir()) / m["file"]
    f.unlink(missing_ok=True)
    if reg.get("default") == item_id:
        reg["default"] = BUILTIN
    _save(reg)


# ---------------------------------------------------------------- downloads

def _secrets_path() -> Path:
    return setup.data_dir() / "secrets.json"


def civitai_token() -> str:
    env = os.environ.get("CIVITAI_API_KEY") or os.environ.get("CIVITAI_TOKEN")
    if env:
        return env
    try:
        return json.loads(_secrets_path().read_text()).get("civitai", "")
    except Exception:
        return ""


def set_civitai_token(token: str):
    p = _secrets_path()
    try:
        data = json.loads(p.read_text())
    except Exception:
        data = {}
    data["civitai"] = token.strip()
    p.write_text(json.dumps(data))
    try:
        p.chmod(0o600)  # only this user can read it
    except OSError:
        pass


CIVITAI_API = os.environ.get("ORACLE_CIVITAI_API", "https://civitai.com/api/v1")


def _api(url: str, token: str = "") -> dict:
    headers = {"User-Agent": "oracle-engine", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30).read())


def _civitai_target(url: str) -> dict:
    """Civitai page/API/download link -> {file url, name, base model, kind, file name}."""
    u = urllib.parse.urlparse(url)
    qs = urllib.parse.parse_qs(u.query)
    token = civitai_token()
    m_dl = re.search(r"/api/download/models/(\d+)", u.path)
    m_model = re.search(r"/models/(\d+)", u.path)
    vid = (qs.get("modelVersionId") or [None])[0] or (m_dl.group(1) if m_dl else None)
    if vid:
        ver = _api(f"{CIVITAI_API}/model-versions/{vid}", token)
        name = f"{(ver.get('model') or {}).get('name', '')} {ver.get('name', '')}".strip()
        mtype = (ver.get("model") or {}).get("type", "")
    elif m_model:
        mod = _api(f"{CIVITAI_API}/models/{m_model.group(1)}", token)
        ver = (mod.get("modelVersions") or [None])[0]
        if not ver:
            raise ModelError("that Civitai model has no downloadable versions")
        name, mtype = f"{mod.get('name', '')} {ver.get('name', '')}".strip(), mod.get("type", "")
    else:
        raise ModelError("that doesn't look like a Civitai model link")
    files = [f for f in ver.get("files", []) if str(f.get("name", "")).endswith(".safetensors")]
    if not files:
        raise ModelError("that Civitai version has no .safetensors file (only SafeTensors downloads are supported)")
    f = next((x for x in files if x.get("primary")), files[0])
    base = str(ver.get("baseModel", ""))
    preset = ("illustrious" if re.search(r"illustrious|noob", base, re.I) else "pony" if "pony" in base.lower() else
              "sd15" if re.search(r"sd ?1\.5", base, re.I) else "sdxl" if "xl" in base.lower() else "")
    return {"url": f.get("downloadUrl") or f"https://civitai.com/api/download/models/{ver.get('id')}",
            "file": f["name"], "name": name or f["name"], "hint": base, "preset": preset,
            "lora": mtype.lower() in ("lora", "locon", "lycoris", "dora"), "token": token, "size": f.get("sizeKB")}


def _hf_target(url: str) -> dict:
    u = urllib.parse.urlparse(url)
    parts = [p for p in u.path.split("/") if p]
    if "blob" in parts:
        i = parts.index("blob"); parts[i] = "resolve"
    if "resolve" in parts:
        file_url = f"https://huggingface.co/{'/'.join(parts)}"
        return {"url": file_url, "file": parts[-1], "name": Path(parts[-1]).stem, "hint": "/".join(parts[:2]),
                "preset": "", "lora": "lora" in url.lower(), "token": ""}
    if len(parts) >= 2:  # a repository page: take its largest top-level .safetensors
        repo = "/".join(parts[:2])
        info = _api(f"https://huggingface.co/api/models/{repo}?blobs=true")
        files = [s for s in info.get("siblings", []) if s["rfilename"].endswith(".safetensors") and "/" not in s["rfilename"]]
        if not files:
            raise ModelError("no .safetensors file at the top of that Hugging Face repository; link the file itself")
        best = max(files, key=lambda s: s.get("size") or 0)
        return {"url": f"https://huggingface.co/{repo}/resolve/main/{best['rfilename']}", "file": best["rfilename"],
                "name": repo.split("/")[-1], "hint": repo, "preset": "", "lora": "lora" in repo.lower(), "token": ""}
    raise ModelError("that doesn't look like a Hugging Face model link")


def add_from_url(url: str, progress=None) -> dict:
    url = url.strip()
    host = urllib.parse.urlparse(url).netloc.lower()
    if "civitai" in host or os.environ.get("ORACLE_CIVITAI_API", "").split("/api")[0].endswith(host):
        t = _civitai_target(url)
    elif "huggingface.co" in host or "hf.co" in host:
        t = _hf_target(url)
    elif url.lower().split("?")[0].endswith(".safetensors"):
        name = Path(urllib.parse.urlparse(url).path).name
        t = {"url": url, "file": name, "name": Path(name).stem, "hint": "", "preset": "", "lora": "lora" in url.lower(), "token": ""}
    else:
        raise ModelError("paste a Civitai or Hugging Face model link, or a direct .safetensors link")
    safe = re.sub(r"[^\w.\-]+", "_", t["file"])
    folder = loras_dir() if t["lora"] else models_dir()
    dest = folder / safe
    from .imagegen import download
    url_dl = t["url"]
    if t.get("token") and "civitai" in url_dl:
        url_dl += ("&" if "?" in url_dl else "?") + "token=" + urllib.parse.quote(t["token"])
    try:
        download(url_dl, dest, progress, f"downloading {t['name']}")
    except urllib.error.HTTPError as e:
        if e.code in (401, 403) and "civitai" in url_dl:
            raise ModelError("Civitai needs you to be signed in for this model: add your Civitai API key "
                             "(civitai.com → Account settings → API keys) in ORACLE's Models settings")
        raise
    try:
        return register(dest, t["name"], t["hint"], source=url, preset=t["preset"])
    except ModelError:
        dest.unlink(missing_ok=True)
        raise


def add_file(src: Path, name: str = "", move: bool = False) -> dict:
    """Adopt a .safetensors file: copied (or moved, for uploads) into ORACLE's models or LoRA folder."""
    if src.suffix.lower() != ".safetensors":
        raise ModelError("only .safetensors files are supported")
    info = classify(src)
    folder = loras_dir() if info["kind"] == "lora" else models_dir()
    dest = folder / re.sub(r"[^\w.\-]+", "_", src.name)
    if src.resolve() != dest.resolve():
        (shutil.move if move else shutil.copy2)(str(src), dest)
    try:
        return register(dest, name or dest.stem)
    except ModelError:
        dest.unlink(missing_ok=True)
        raise
