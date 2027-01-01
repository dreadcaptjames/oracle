"""Image generation: a local diffusion model, fetched and run automatically.

Runtime: stable-diffusion.cpp (a single native program; CUDA build for NVIDIA GPUs,
CPU/Metal builds elsewhere), downloaded into ORACLE's data folder from its latest
GitHub release. Model: SDXL-Lightning 4-step (1024x1024 in 4 steps) plus the
fp16-safe SDXL VAE, downloaded once from Hugging Face with resumable downloads.

Before painting, any language models loaded in Ollama are unloaded so the image
model has the GPU's memory to itself (an 8 GB card cannot hold both).
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from . import setup

SD_RELEASES = os.environ.get("ORACLE_SD_RELEASES",
                             "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest")
MODEL = {
    "name": "SDXL-Lightning (4-step)",
    "file": "sdxl_lightning_4step.safetensors",
    "url": os.environ.get("ORACLE_IMAGE_MODEL_URL",
                          "https://huggingface.co/ByteDance/SDXL-Lightning/resolve/main/sdxl_lightning_4step.safetensors"),
    "vae_file": "sdxl_vae_fp16_fix.safetensors",
    "vae_url": os.environ.get("ORACLE_IMAGE_VAE_URL",
                              "https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/resolve/main/sdxl_vae.safetensors"),
    "steps": 4, "cfg": 1.0, "sampler": "euler",
}
DEFAULT_NEGATIVE = "blurry, low quality, jpeg artifacts, deformed, extra fingers, watermark, text, signature"


class ImageError(Exception):
    pass


def root() -> Path:
    from .storage import big_dir
    d = big_dir() / "image"  # Settings -> Storage can move the big files to another drive
    d.mkdir(parents=True, exist_ok=True)
    return d


def images_dir() -> Path:
    d = root() / "out"
    d.mkdir(parents=True, exist_ok=True)
    return d


def gpu() -> dict:
    """{'vendor': 'nvidia', 'name': ..., 'vram_mb': ...} or {'vendor': 'apple'} or {'vendor': None}."""
    smi = shutil.which("nvidia-smi") or (r"C:\Windows\System32\nvidia-smi.exe" if sys.platform == "win32" else None)
    if smi and Path(smi).exists():
        try:
            kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
            out = subprocess.run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10, **kw).stdout.strip().splitlines()
            if out:
                name, mem = [x.strip() for x in out[0].rsplit(",", 1)]
                return {"vendor": "nvidia", "name": name, "vram_mb": int(float(mem))}
        except Exception:
            pass
    if sys.platform == "darwin" and setup._arch() == "arm64":
        return {"vendor": "apple", "name": "Apple Silicon"}
    amd = amd_gpu()
    if amd:
        return amd
    return {"vendor": None, "name": "CPU only"}


_WIN_GPUS = None
WIN_GPU_SCRIPT = ("Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\"
                  "{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' -ErrorAction SilentlyContinue | ForEach-Object "
                  "{ \"$($_.DriverDesc)|$($_.'HardwareInformation.qwMemorySize')|$($_.'HardwareInformation.MemorySize')\" }")


def windows_gpus() -> list:
    """Windows: every graphics adapter the drivers list, [{'name', 'vram_mb'}]. The registry holds the real memory
    size (the usual WMI number stops at 4 GB)."""
    global _WIN_GPUS
    if _WIN_GPUS is not None:
        return _WIN_GPUS
    _WIN_GPUS = []
    if sys.platform != "win32":
        return _WIN_GPUS
    try:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", WIN_GPU_SCRIPT],
                             capture_output=True, text=True, timeout=20, creationflags=0x08000000).stdout
    except Exception:
        return _WIN_GPUS
    _WIN_GPUS = parse_windows_gpus(out)
    return _WIN_GPUS


def parse_windows_gpus(out: str) -> list:
    cards = []
    for line in out.splitlines():
        name, *sizes = (line.split("|") + ["", ""])[:3]
        size = next((int(x) for x in (s.strip() for s in sizes) if x.isdigit() and int(x)), 0)
        if name.strip() and "microsoft basic" not in name.lower():
            cards.append({"name": name.strip(), "vram_mb": size // 2**20})
    return cards


def vulkan_card() -> dict | None:
    """Windows: an AMD or Intel Arc card that the Vulkan build of the image engine can use (built-in graphics with
    little memory of its own don't count)."""
    best = None
    for c in windows_gpus():
        n = c["name"]
        if re.search(r"\b(amd|radeon)\b", n, re.I) and c["vram_mb"] >= 3500:
            v = "amd"
        elif re.search(r"intel.*\barc\b", n, re.I):
            v = "intel"
        else:
            continue
        if not best or c["vram_mb"] > best["vram_mb"]:
            best = {"vendor": v, "name": n, "vram_mb": c["vram_mb"]}
    return best


def amd_gpu(root: str = "/sys/class/drm") -> dict | None:
    """Linux: the AMD card with the most video memory (ignores integrated graphics)."""
    if not sys.platform.startswith("linux"):
        return None
    best = None
    for dev in Path(root).glob("card[0-9]*/device"):
        try:
            if (dev / "vendor").read_text().strip().lower() != "0x1002":
                continue
            vram = int((dev / "mem_info_vram_total").read_text()) // 2**20
        except (OSError, ValueError):
            continue
        name = ""
        for f in ("product_name",):
            try:
                name = (dev / f).read_text().strip()
            except OSError:
                pass
        if not best or vram > best["vram_mb"]:
            best = {"vendor": "amd", "name": name or f"AMD Radeon ({vram // 1024} GB)", "vram_mb": vram,
                    "gfx": (dev / "device").read_text().strip() if (dev / "device").exists() else ""}
    return best if best and best["vram_mb"] >= 2048 else None  # integrated graphics don't count


# ---------------------------------------------------------------- runtime

def _pick_asset(assets: list, g: dict) -> list:
    """Release assets to download for this machine (the program, plus CUDA runtime on Windows+NVIDIA)."""
    names = {a["name"]: a for a in assets}

    def find(*must, avoid=()):
        for n in names:
            low = n.lower()
            if low.endswith(".zip") and all(m in low for m in must) and not any(x in low for x in avoid):
                return names[n]
    if sys.platform == "win32":
        if g["vendor"] == "nvidia":
            main = find("bin", "win", "cuda12", "x64") or find("bin", "win", "cuda", "x64")
            cudart = find("cudart", "win", "x64")
            if main:
                return [main] + ([cudart] if cudart and "cudart" not in main["name"].lower() else [])
        if g["vendor"] in ("amd", "intel"):  # Vulkan runs on any recent AMD or Intel card
            main = find("bin", "win", "vulkan", "x64")
            if main:
                return [main]
        main = find("bin", "win", "avx2", "x64") or find("bin", "win", "x64", avoid=("cuda", "rocm", "vulkan", "cudart"))
        return [main] if main else []
    if sys.platform == "darwin":
        main = find("bin", "darwin", "arm64") or find("bin", "macos", "arm64")
        return [main] if main else []
    if setup._arch() != "amd64":
        main = find("bin", "linux", "arm64")
        return [main] if main else []
    if g.get("vendor") == "amd":  # Vulkan runs on every AMD card through Mesa's RADV; ROCm as a fallback
        main = find("bin", "linux", "x86_64", "vulkan") or find("bin", "linux", "vulkan") or \
            find("bin", "linux", "x86_64", "rocm") or find("bin", "linux", "rocm")
        if main:
            return [main]
    if g.get("vendor") == "nvidia":
        main = find("bin", "linux", "x86_64", "cuda") or find("bin", "linux", "cuda")
        if main:
            return [main]
    main = find("bin", "linux", "x86_64", avoid=("rocm", "vulkan", "cuda"))
    return [main] if main else []


def runtime_dir(cpu: bool | None = None) -> Path:
    """The graphics-card build lives in runtime/, the processor build (Settings → Processing) in runtime-cpu/."""
    if cpu is None:
        from . import devices
        cpu = devices.cpu("image")
    return root() / ("runtime-cpu" if cpu else "runtime")


def find_binary(base: Path | None = None) -> Path | None:
    base = base or runtime_dir()
    if not base.exists():
        return None
    for name in ("sd-cli.exe", "sd.exe", "sd-cli", "sd"):
        for p in sorted(base.rglob(name)):
            if p.is_file():
                return p
    return None


_VULKAN_CHECKED = False


def ensure_runtime(progress=None, need_video=False, need=()) -> Path:
    """need: option names (e.g. "--audio-vae") a newer model requires; an older engine is replaced."""
    base = runtime_dir()
    b = find_binary(base)
    if b and ((need_video and "vid_gen" not in _supported(b)) or any(f not in _supported(b) for f in need)):
        setup._say(progress, "updating the image engine to a version that can make video")
        shutil.rmtree(base, ignore_errors=True)
        _HELP_CACHE.pop(str(b), None)
        b = None
    global _VULKAN_CHECKED
    if b and not _VULKAN_CHECKED and base.name == "runtime" and sys.platform == "win32" \
            and _runtime_gpu().get("vendor") in ("amd", "intel") \
            and not any("vulkan" in a.lower() for a in _runtime_assets(base)):
        _VULKAN_CHECKED = True  # once per run: an older ORACLE fetched the processor build for this card
        try:
            rel = latest_runtime_release()
            if any("vulkan" in a["name"].lower() for a in _pick_asset(rel.get("assets", []), _runtime_gpu())):
                setup._say(progress, "switching the image engine to the graphics-card version (Vulkan)")
                free_gpu_memory()
                return install_runtime(rel, base, progress)
        except Exception:
            return find_binary(base) or b
    if b:
        return b
    cpu = base.name == "runtime-cpu"
    setup._say(progress, "finding the image engine (stable-diffusion.cpp" + (", processor version)" if cpu else ")"))
    return install_runtime(latest_runtime_release(), base, progress, cpu=cpu)


def _runtime_gpu() -> dict:
    g = gpu()
    if sys.platform == "win32" and g.get("vendor") is None:
        return vulkan_card() or g
    return g


def _runtime_assets(base: Path) -> list:
    try:
        return json.loads((base / "oracle-version.json").read_text()).get("assets") or []
    except Exception:
        return []


def latest_runtime_release() -> dict:
    req = urllib.request.Request(SD_RELEASES, headers={"User-Agent": "oracle-engine", "Accept": "application/vnd.github+json"})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())


def runtime_tag(base: Path | None = None) -> str | None:
    try:
        return json.loads(((base or root() / "runtime") / "oracle-version.json").read_text())["tag"]
    except Exception:
        return None


def install_runtime(rel: dict, dest: Path, progress=None, cpu: bool = False) -> Path:
    """Unpack the build of `rel` for this computer into dest. Returns the sd program."""
    g = {"vendor": None} if cpu else _runtime_gpu()
    picks = _pick_asset(rel.get("assets", []), g)
    if not picks:
        raise ImageError("no stable-diffusion.cpp build for this computer in release "
                         f"{rel.get('tag_name')}: " + ", ".join(a["name"] for a in rel.get("assets", []))[:400])
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    for a in picks:
        z = root() / a["name"]
        download(a["browser_download_url"], z, progress, f"downloading the image engine ({a['name']})")
        with zipfile.ZipFile(z) as f:
            f.extractall(dest)
        z.unlink(missing_ok=True)
    b = find_binary(dest)
    if not b:
        raise ImageError("the image engine archive did not contain an sd program")
    (dest / "oracle-version.json").write_text(json.dumps({"tag": rel.get("tag_name"), "assets": [a["name"] for a in picks]}))
    if sys.platform != "win32":
        b.chmod(0o755)
    if sys.platform == "win32":  # CUDA runtime DLLs must sit next to the program
        for dll in dest.rglob("*.dll"):
            if dll.parent != b.parent and not (b.parent / dll.name).exists():
                shutil.copy2(dll, b.parent / dll.name)
    return b


def hf_token() -> str:
    """A Hugging Face access token (Settings -> Video models), for models whose makers ask you to accept a licence."""
    import os
    try:
        return (root() / "hf-token.txt").read_text().strip() or os.environ.get("HF_TOKEN", "")
    except Exception:
        return os.environ.get("HF_TOKEN", "")


def set_hf_token(tok: str):
    p = root() / "hf-token.txt"
    p.write_text(tok.strip())
    try:
        p.chmod(0o600)
    except Exception:
        pass


def download(url: str, dest: Path, progress=None, label="downloading"):
    """Resumable download (these files are several GB)."""
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "oracle-engine"}
    tok = hf_token()
    if tok and url.startswith("https://huggingface.co/"):
        headers["Authorization"] = f"Bearer {tok}"
    if have:
        headers["Range"] = f"bytes={have}-"
    from . import storage
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        if have and r.status != 206:  # server ignored the range: start over
            have = 0
        total = int(r.headers.get("Content-Length") or 0) + have
        try:
            storage.need_space(dest.parent, total - have, dest.name)  # say so now, not halfway through
        except storage.StorageError as e:
            raise ImageError(str(e))
        done, last = have, 0.0
        with open(part, "ab" if have else "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                try:
                    f.write(chunk)
                except OSError as e:
                    if e.errno == 28:  # the disk filled up meanwhile (something else wrote to it)
                        raise ImageError(f"the disk filled up while downloading {dest.name} "
                                         f"({storage.human(storage.free_bytes(dest.parent))} free now). Free up space "
                                         "or move ORACLE's big files in Settings → Storage; the download resumes "
                                         "where it stopped")
                    raise
                done += len(chunk)
                if time.time() - last > 0.5:
                    last = time.time()
                    pct = f" ({done * 100 // total}%)" if total else ""
                    setup._say(progress, f"{label}: {setup._human(done)}"
                                         f"{' of ' + setup._human(total) if total else ''}{pct}")
    if total and part.stat().st_size < total:
        raise ImageError(f"download of {dest.name} was cut short; it will resume next time")
    part.replace(dest)


def ensure_model(progress=None) -> tuple:
    d = root() / "models"
    d.mkdir(parents=True, exist_ok=True)
    model, vae = d / MODEL["file"], d / MODEL["vae_file"]
    if not model.exists():
        download(MODEL["url"], model, progress, f"downloading the image model ({MODEL['name']})")
    if not vae.exists():
        download(MODEL["vae_url"], vae, progress, "downloading the image decoder")
    return model, vae


def status() -> dict:
    d = root() / "models"
    return {"gpu": gpu(), "runtime": bool(find_binary()), "model": (d / MODEL["file"]).exists(),
            "model_name": MODEL["name"]}


# ---------------------------------------------------------------- painting

_HELP_CACHE: dict = {}


def _supported(binary: Path) -> str:
    if str(binary) not in _HELP_CACHE:
        try:
            kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
            r = subprocess.run([str(binary), "--help"], capture_output=True, text=True, timeout=30, **kw)
            _HELP_CACHE[str(binary)] = (r.stdout or "") + (r.stderr or "")
        except Exception:
            _HELP_CACHE[str(binary)] = ""
    return _HELP_CACHE[str(binary)]


def free_gpu_memory(keep_image_model: bool = False):
    """Unload language models from Ollama (and, unless keep_image_model, the kept-loaded image model) so the
    next job gets the whole GPU."""
    if not keep_image_model:
        from . import sdserver, comfy
        sdserver.stop()
        comfy.free()
    try:
        loaded = json.loads(urllib.request.urlopen(setup.host() + "/api/ps", timeout=5).read()).get("models", [])
        if loaded:
            from .solvers import llm as _llm
            _llm.forget_sizes()
        for m in loaded:
            body = json.dumps({"model": m["name"], "keep_alive": 0}).encode()
            urllib.request.urlopen(urllib.request.Request(setup.host() + "/api/generate", body,
                                                          {"Content-Type": "application/json"}), timeout=30).read()
    except Exception:
        pass


def ensure_vae(progress=None) -> Path:
    d = root() / "models"
    d.mkdir(parents=True, exist_ok=True)
    vae = d / MODEL["vae_file"]
    if not vae.exists():
        download(MODEL["vae_url"], vae, progress, "downloading the image decoder")
    return vae


CACHE_MIN_STEPS = 10  # distilled 3-8 step models have no near-duplicate steps to skip


def _speed_path() -> Path:
    return root() / "speed-settings.json"


def step_cache_settings() -> dict:
    """Step caching (reuse a step's result when the next would barely change it): on for video, off for pictures."""
    try:
        d = json.loads(_speed_path().read_text())
    except Exception:
        d = {}
    return {"video": d.get("video", True) is not False, "pictures": d.get("pictures", False) is True}


def set_step_cache(kind: str, on: bool) -> dict:
    if kind not in ("video", "pictures"):
        raise ImageError(f"no step-cache setting called {kind!r}")
    d = step_cache_settings()
    d[kind] = bool(on)
    _speed_path().write_text(json.dumps(d))
    return d


def cache_args(helptext: str, steps: int, kind: str, arch: str = "dit") -> list:
    """--cache-mode for this run, or [] (switched off, too few steps, or an engine without step caching).
    SDXL and SD 1.5 are UNET models (UCache); FLUX, Qwen and the video models are DiT (EasyCache)."""
    if int(steps or 0) < CACHE_MIN_STEPS or not step_cache_settings().get(kind) or not _flag(helptext, "--cache-mode"):
        return []
    return ["--cache-mode", "ucache" if arch in ("sdxl", "sd15", "sd1", "sd2") else "easycache"]


def _flag(helptext: str, flag: str) -> bool:
    return re.search(re.escape(flag) + r"[\s,=\[<{]", helptext) is not None


def samplers_supported(binary: Path | None = None) -> list:
    from .imagemodels import SAMPLERS
    binary = binary or find_binary()
    if not binary:
        return SAMPLERS
    m = re.search(r"--sampling-method[^{]*\{([^}]*)\}", _supported(binary))
    return [x.strip() for x in m.group(1).split(",") if x.strip()] if m else SAMPLERS


def generate(prompt: str, negative: str = DEFAULT_NEGATIVE, width: int = 1024, height: int = 1024,
             seed: int | None = None, progress=None, init_image: str | None = None, strength: float = 0.6,
             model_id: str | None = None, steps: int | None = None, cfg: float | None = None,
             sampler: str | None = None, clip_skip: int | None = None, loras: list | None = None,
             mask: str | None = None) -> dict:
    """Paint one image with the chosen model and settings (unset ones come from the model's preset).
    loras: [{"id": ..., "weight": 0.8}]. Returns {path, seed, seconds, settings}."""
    from . import imagemodels, adult
    adult.check(prompt)
    negative = adult.negative(negative)
    m = imagemodels.get(model_id)
    from . import peers  # another computer on this network may paint it (Settings → Other computers)
    sent = peers.maybe_send("image", dict(prompt=prompt, negative=negative, width=width, height=height, seed=seed,
                                          strength=strength, model_id=m["id"], steps=steps, cfg=cfg, sampler=sampler,
                                          clip_skip=clip_skip, loras=loras),
                            {"init_image": init_image, "mask": mask}, m, progress)
    if sent:
        return sent
    preset = imagemodels.PRESETS[m["preset"]]
    painted = _paint_with_comfy(m, preset, prompt, negative, width, height, seed, progress, init_image, strength,
                                steps, cfg, sampler, clip_skip, loras, mask)
    if painted:
        return painted
    binary = ensure_runtime(progress)
    if m["arch"] == "qwen":
        from . import qwenimage
        qwenimage.ensure(progress)
        model = vae = None
    elif m["arch"] == "zimage":
        from . import zimage
        zimage.ensure(progress)
        model = vae = None
    elif m["arch"] == "flux":
        from . import flux
        flux.ensure(m["id"], progress, diffusion=None if m.get("builtin") else imagemodels.models_dir() / m["file"])
        model = vae = None
    elif m.get("builtin"):
        model, vae = ensure_model(progress)
    else:
        model = imagemodels.models_dir() / m["file"]
        vae = ensure_vae(progress) if m["arch"] == "sdxl" else None  # fp16-safe SDXL decoder: no black images
    free_gpu_memory(keep_image_model=True)
    seed = random.randint(1, 2**31 - 1) if seed in (None, "", -1) else int(seed)
    steps = int(steps or preset["steps"])
    cfg = float(cfg if cfg not in (None, "") else preset["cfg"])
    sampler = sampler or preset["sampler"]
    clip_skip = int(clip_skip if clip_skip not in (None, "") else preset["clip_skip"])
    width, height = (max(256, min(int(v) // 64 * 64, 2048)) for v in (width, height))
    out = images_dir() / f"oracle-{time.strftime('%Y%m%d-%H%M%S')}-{seed}.png"
    helptext = _supported(binary)
    full_prompt = prompt
    lora_used = []
    for l in loras or []:
        lm = imagemodels._load()["loras"].get(str(l.get("id")))
        if lm and (imagemodels.loras_dir() / lm["file"]).exists():
            w = max(-2.0, min(float(l.get("weight", 0.8)), 2.0))
            full_prompt += f" <lora:{Path(lm['file']).stem}:{w:g}>"
            lora_used.append({"id": lm["id"], "name": lm["name"], "weight": w})
    if m["arch"] == "qwen":  # its own files and options; LoRAs and CLIP skip don't apply
        from . import qwenimage
        lora_used, clip_skip = [], 0
        cmd = qwenimage.command(binary, helptext, prompt, negative, width, height, steps, cfg, seed, out, sampler)
    elif m["arch"] == "zimage":  # Qwen3 reads the prompt; LoRAs and CLIP skip don't apply
        from . import zimage
        lora_used, clip_skip = [], 0
        cmd = zimage.command(binary, helptext, prompt, negative, width, height, steps, cfg, seed, out, sampler)
    elif m["arch"] == "flux":  # FLUX has no negative prompt; guidance replaces CFG
        from . import flux
        lora_used, clip_skip = [], 0
        custom = not m.get("builtin")
        cmd = flux.command(m["id"], binary, helptext, prompt, width, height, steps, cfg, seed, out, sampler,
                           diffusion=imagemodels.models_dir() / m["file"] if custom else None,
                           guidance=preset.get("guidance", 3.5) if custom else None)
    else:
        cmd = [str(binary), "-m", str(model), "-p", full_prompt, "-n", negative, "-W", str(width), "-H", str(height),
               "--steps", str(steps), "--cfg-scale", f"{cfg:g}", "-s", str(seed), "-o", str(out)]
    if vae and m["arch"] not in ("qwen", "flux", "zimage") and _flag(helptext, "--vae"):
        cmd += ["--vae", str(vae)]
    if m["arch"] not in ("qwen", "flux", "zimage"):
        if _flag(helptext, "--sampling-method"):
            cmd += ["--sampling-method", sampler]
        if clip_skip and _flag(helptext, "--clip-skip"):
            cmd += ["--clip-skip", str(clip_skip)]
        if lora_used and _flag(helptext, "--lora-model-dir"):
            cmd += ["--lora-model-dir", str(imagemodels.loras_dir())]
        if _flag(helptext, "--vae-tiling") and (gpu().get("vram_mb") or 0) < 12000:
            cmd += ["--vae-tiling"]  # keeps the final decode within 8 GB cards
        if _flag(helptext, "--diffusion-fa"):
            cmd += ["--diffusion-fa"]  # flash attention: faster and leaner on every card
    cmd += cache_args(helptext, steps, "pictures", m["arch"])
    if init_image:  # restyle an existing picture: strength 0 keeps it, 1 ignores it
        if not _flag(helptext, "--strength"):
            raise ImageError("this build of the image engine can't restyle pictures")
        top = 1.0 if mask else 0.95
        cmd += ["-i", str(init_image), "--strength", f"{max(0.15, min(float(strength), top)):.2f}"]
        if mask:  # repaint only the white part of the mask
            if not _flag(helptext, "--mask"):
                raise ImageError("this build of the image engine can't repaint part of a picture")
            cmd += ["--mask", str(mask)]
    settings = {"model_id": m["id"], "model": m["name"], "preset": m["preset"], "steps": steps, "cfg": cfg,
                "sampler": sampler, "clip_skip": clip_skip, "width": width, "height": height, "seed": seed,
                "loras": lora_used, "prompt": prompt, "negative": negative,
                "step_cache": "--cache-mode" in cmd}
    t0 = time.time()
    timeout = 2700 if m["arch"] in ("qwen", "flux", "zimage") else 900
    from . import sdserver
    if not init_image and not lora_used and sdserver.usable(binary, gpu().get("vram_mb") or 0):
        try:
            sdserver.paint(cmd, out, progress, cwd=binary.parent, timeout=timeout)
            settings["kept_loaded"] = True
        except sdserver.Unavailable as e:
            setup._say(progress, f"painting the usual way ({str(e)[:120]})")
            sdserver.stop()
    if not settings.get("kept_loaded"):
        sdserver.stop()
        preview = None
        if _flag(helptext, "--preview") and _flag(helptext, "--preview-path"):  # watch it take shape while it paints
            preview = Path(out).with_name(Path(out).stem + ".preview.png")
            cmd = cmd + ["--preview", "proj", "--preview-path", str(preview)]
            if _flag(helptext, "--preview-interval"):
                cmd += ["--preview-interval", "1"]
        try:
            run_engine(cmd, out, progress, cwd=binary.parent, timeout=timeout, preview=preview)
        finally:
            if preview:
                preview.unlink(missing_ok=True)
    from . import perf
    perf.add("painting", time.time() - t0, model=m["name"], steps=steps, kept_loaded=bool(settings.get("kept_loaded")))
    return {"path": str(out), "seed": seed, "seconds": round(time.time() - t0, 1), "settings": settings}


def _paint_with_comfy(m, preset, prompt, negative, width, height, seed, progress, init_image, strength,
                      steps, cfg, sampler, clip_skip, loras, mask) -> dict | None:
    """Paint through ComfyUI when it's set up and knows the model; None means use stable-diffusion.cpp."""
    from . import comfy, imagemodels, sdserver, perf
    if not comfy.enabled():
        if m["arch"] == "comfy":
            raise ImageError(f"{m['name']} needs the ComfyUI picture engine: Settings -> Picture engine -> Set up")
        return None
    if m.get("builtin") and m["arch"] == "sdxl":
        ensure_model(progress)
    if not comfy.can_paint(m):
        if m["arch"] == "comfy":
            info = comfy.model_info(m) or {}
            raise ImageError(f"ComfyUI can't paint with {m['name']}: {comfy.unsupported(info) or 'unknown file'}")
        return None
    seed = random.randint(1, 2**31 - 1) if seed in (None, "", -1) else int(seed)
    use_preset = m["preset"] != "comfy"
    steps = int(steps or (preset["steps"] if use_preset else 0)) or None
    cfg = float(cfg) if cfg not in (None, "") else (float(preset["cfg"]) if use_preset else None)
    sampler = sampler or (preset["sampler"] if use_preset else None)
    clip_skip = int(clip_skip if clip_skip not in (None, "") else preset.get("clip_skip", 0) or 0)
    lora_used, lora_files = [], []
    for item in loras or []:
        lm = imagemodels._load()["loras"].get(str(item.get("id")))
        if lm and (imagemodels.loras_dir() / lm["file"]).exists():
            w = max(-2.0, min(float(item.get("weight", 0.8)), 2.0))
            lora_files.append((lm["file"], w))
            lora_used.append({"id": lm["id"], "name": lm["name"], "weight": w})
    out = images_dir() / f"oracle-{time.strftime('%Y%m%d-%H%M%S')}-{seed}.png"
    sdserver.stop()  # two engines can't share an 8 GB card
    free_gpu_memory(keep_image_model=True)
    t0 = time.time()
    try:
        used = comfy.paint(m, prompt=prompt, negative=negative, width=width, height=height, seed=seed, steps=steps,
                           cfg=cfg, sampler=sampler, clip_skip=clip_skip, loras=lora_files, out=out, progress=progress,
                           init_image=init_image, strength=strength, mask=mask)
    except comfy.ComfyError as e:
        if m["arch"] in ("sdxl", "sd15"):  # the built-in engine can still paint this one
            setup._say(progress, f"ComfyUI couldn't paint this ({str(e)[:160]}); using the built-in engine")
            comfy.free()
            return None
        raise ImageError(str(e))
    settings = {"model_id": m["id"], "model": m["name"], "preset": m["preset"], "steps": used["steps"],
                "cfg": used["cfg"], "sampler": used["sampler"], "scheduler": used["scheduler"], "clip_skip": clip_skip,
                "width": used["width"], "height": used["height"], "seed": seed, "loras": lora_used, "prompt": prompt,
                "negative": negative, "engine": "comfyui", "kept_loaded": True}
    perf.add("painting", time.time() - t0, model=m["name"], steps=used["steps"], kept_loaded=True)
    return {"path": str(out), "seed": seed, "seconds": round(time.time() - t0, 1), "settings": settings}


PREVIEW_MARK = "\u27e6preview:{}\u27e7"  # appended to a step message; the web page shows the half-painted picture


def _with_preview(msg: str, preview: Path | None, seen: list) -> str:
    """Add the preview marker when sd.cpp has written a new preview picture since the last step."""
    try:
        t = preview.stat().st_mtime if preview else 0
    except OSError:
        return msg
    if t and t != seen[0]:
        seen[0] = t
        return f"{msg} {PREVIEW_MARK.format(preview.name)}"
    return msg


def run_engine(cmd: list, out: Path, progress=None, cwd=None, verb: str = "painting", timeout: int = 900,
               preview: Path | None = None):
    """Run stable-diffusion.cpp, report its steps, and raise ImageError with a useful hint on failure."""
    setup._say(progress, f"{verb}: loading the model")
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    from . import jobs
    p = jobs.track(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                    cwd=str(cwd or Path(cmd[0]).parent), start_new_session=sys.platform != "win32", **kw))
    tail, seen = [], [0.0]
    try:
        for line in p.stdout:
            line = line.rstrip()
            if line:
                tail = (tail + [line])[-12:]
            m = re.search(r"(\d+)\s*/\s*(\d+)", line)
            if m and ("|" in line or "step" in line.lower() or "it/s" in line or "s/it" in line):
                a, b = int(m.group(1)), int(m.group(2))
                if 0 < b <= 200:
                    setup._say(progress, _with_preview(f"{verb}: step {a} of {b} ({a * 100 // b}%)", preview, seen))
            elif "decod" in line.lower():
                setup._say(progress, f"{verb}: decoding the image")
        p.wait(timeout=timeout)
        jobs.check()
    except subprocess.TimeoutExpired:
        p.kill()
        raise ImageError(f"the image engine took longer than {timeout // 60} minutes")
    if p.returncode != 0 or not Path(out).exists():
        hint = " ".join(tail[-4:])
        if re.search(r"out of memory|cudaMalloc|CUDA error|ErrorOutOfDeviceMemory", hint, re.I):
            hint = "the GPU ran out of memory. Close other GPU-heavy apps (games, browsers with video) and retry. " + hint
        if re.search(r"out of memory|CUDA|ROCm|HIP|Vulkan|vk::|no (gpu|device)|driver|GGML_ASSERT", hint, re.I) and \
                "runtime-cpu" not in str(cmd[0]):
            hint += (" — if your graphics card is old or unsupported, set Settings → Processing → "
                     "Pictures to Processor")
        raise ImageError(f"the image engine failed (exit {p.returncode}): {hint[:600]}")
