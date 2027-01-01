"""Video generation.

Three modes:
  text   - text-to-video with a local video model (Wan 2.2 TI2V-5B) in stable-diffusion.cpp
  image  - animate a still image (same model, the image as the first frame)
  slides - paint several images (oracle.imagegen) and join them with slow pans,
           zooms and crossfades: seconds instead of minutes, but not real motion

Clips are converted to H.264 MP4 with ffmpeg (bundled via imageio-ffmpeg, or a
system ffmpeg) so the ORACLE window can play them.

The model files are listed in MODEL below. They can be overridden without a new
release by writing a JSON file to <data folder>/image/video-model.json with the
same keys (useful if a download address changes).
"""
from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import imagegen, setup
from .imagegen import ImageError

HF = "https://huggingface.co"
MODEL = {
    "name": "Wan 2.2 TI2V-5B",
    "files": {  # role -> [file name, url]
        "diffusion": ["Wan2.2-TI2V-5B-Q5_K_M.gguf", f"{HF}/QuantStack/Wan2.2-TI2V-5B-GGUF/resolve/main/Wan2.2-TI2V-5B-Q5_K_M.gguf"],
        "vae": ["wan2.2_vae.safetensors", f"{HF}/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors"],
        "text": ["umt5-xxl-encoder-Q8_0.gguf", f"{HF}/city96/umt5-xxl-encoder-gguf/resolve/main/umt5-xxl-encoder-Q8_0.gguf"],
    },
    "fps": 24, "steps": 30, "cfg": 5.0, "flow_shift": 5.0, "sampler": "euler",
}
C21 = f"{HF}/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files"
UMT5 = ["umt5-xxl-encoder-Q8_0.gguf", f"{HF}/city96/umt5-xxl-encoder-gguf/resolve/main/umt5-xxl-encoder-Q8_0.gguf"]
WAN21_VAE = ["wan_2.1_vae.safetensors", f"{C21}/vae/wan_2.1_vae.safetensors"]


def _a14b(kind):
    repo = f"{HF}/QuantStack/Wan2.2-{kind}-A14B-GGUF/resolve/main"
    return {"diffusion": [f"Wan2.2-{kind}-A14B-LowNoise-Q4_K_M.gguf", f"{repo}/LowNoise/Wan2.2-{kind}-A14B-LowNoise-Q4_K_M.gguf"],
            "high_noise": [f"Wan2.2-{kind}-A14B-HighNoise-Q4_K_M.gguf", f"{repo}/HighNoise/Wan2.2-{kind}-A14B-HighNoise-Q4_K_M.gguf"],
            "vae": WAN21_VAE, "text": UMT5}


LTX = f"{HF}/Lightricks/LTX-2.5/resolve/main"
LTX25_FILES = {
    "diffusion": ["ltx-2.5-22b-dev-transformer-Q8_0.gguf",
                  f"{HF}/vantagewithai/LTX-2.5-GGUF/resolve/main/ltx-2.5-22b-dev-transformer-Q8_0.gguf"],
    "vae": ["ltx-2.5-video-vae-conv-bf16.safetensors", f"{LTX}/vae/ltx-2.5-video-vae-conv-bf16.safetensors"],
    "audio_vae": ["ltx-2.5-audio-vae-bf16.safetensors", f"{LTX}/vae/ltx-2.5-audio-vae-bf16.safetensors"],
    "llm": ["gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", f"{LTX}/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"],
}
LTX_NEGATIVE = ("worst quality, low quality, blurry, distorted, artifacts, morphing, warping, flickering, "
                "jittery, deformed, watermark, text")

# Video models you can choose from (Settings -> Video models, or the video studio).
MODELS = {
    "wan21-1.3b": {"name": "Wan 2.1 1.3B (fast drafts)", "files": {
        "diffusion": ["wan2.1_t2v_1.3B_fp16.safetensors", f"{C21}/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors"],
        "vae": WAN21_VAE, "text": UMT5},
        "fps": 16, "steps": 20, "cfg": 6.0, "flow_shift": 3.0, "sampler": "euler", "image": False,
        "sizes": {"landscape": (832, 480), "portrait": (480, 832), "square": (624, 624)}, "vram": 6000,
        "note": "Quick, lower detail. Text only (can't start from a photo)."},
    "wan22-5b": dict(MODEL, note="Good all-rounder; text or a starting photo. Fits 8 GB cards.", image=True,
                     sizes={"landscape": (1280, 704), "portrait": (704, 1280), "square": (960, 960)}, vram=8000),  # its native 720p
    # FastVideo's 3-step distilled Wan 2.2 5B, with the sampling preset stable-diffusion.cpp documents for it
    # (docs/models/wan.md, "FastWan2.2 TI2V 5B three-step preset"): LCM, 3 steps, CFG 1, these sigmas.
    "wan22-5b-fast": {"name": "Wan 2.2 5B Fast (FastWan, 3 steps)", "files": {
        "diffusion": ["FastWan2.2-TI2V-5B-FullAttn.safetensors",
                      f"{HF}/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers/resolve/main/transformer/diffusion_pytorch_model.safetensors"],
        "vae": MODEL["files"]["vae"], "text": MODEL["files"]["text"]},
        "fps": 24, "steps": 3, "cfg": 1.0, "flow_shift": None, "sampler": "lcm", "sigmas": "1,0.757,0.522,0",
        "image": False, "sizes": {"landscape": (1280, 704), "portrait": (704, 1280), "square": (960, 960)}, "vram": 8000,
        "needs": ("--sigmas",),
        "note": "The all-rounder sped up: 3 steps instead of 30, usually several times faster, a little softer. "
                "Text only (a starting photo uses Wan 2.2 5B). About 10 GB to download."},
    "wan22-14b": {"name": "Wan 2.2 A14B (best quality)", "files": _a14b("T2V"), "image_files": _a14b("I2V"),
                  "fps": 16, "steps": 20, "high_noise_steps": 10, "cfg": 3.5, "flow_shift": 3.0, "sampler": "euler",
                  "image": True, "sizes": {"landscape": (832, 480), "portrait": (480, 832), "square": (640, 640)},
                  "vram": 16000, "note": "Much better motion and detail. Needs a 16 GB+ card; slow."},
    "ltx25": {"name": "LTX-2.5 22B (best, with sound)", "family": "ltx", "files": LTX25_FILES,
              "fps": 24, "steps": 30, "cfg": 3.0, "flow_shift": None, "sampler": "euler", "image": True,
              "sizes": {"landscape": (1280, 720), "portrait": (720, 1280), "square": (960, 960)},
              "vram": 20000, "negative": LTX_NEGATIVE,
              "note": "Newest and sharpest, steady subjects, makes matching audio. Text or a starting photo. "
                      "Needs a 20 GB+ card; about 50 GB to download."},
}
DEFAULT = "wan22-5b"
EXPORTS = {"h264": "MP4 · H.264 (plays everywhere)", "h265": "MP4 · H.265 (smaller)", "webm": "WebM · VP9",
           "gif": "GIF (short loops)", "frames": "PNG frames (zip)"}
SIZES = {"landscape": (832, 480), "portrait": (480, 832), "square": (640, 640)}
FRAMES = {"short": 49, "normal": 65, "long": 81}  # Wan needs 4k+1 frames
# Wan was trained with this Chinese negative prompt (from its official repo); it is the one that steadies it most.
WAN_NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
                "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")
NEGATIVE = (WAN_NEGATIVE + ", blurry, morphing, melting, warping, shapeshifting, subject changes, scene cut, flickering, "
            "jittery camera, distorted, deformed, watermark, text")


def _settings_path() -> Path:
    return imagegen.root() / "video-settings.json"


def default_id() -> str:
    try:
        d = json.loads(_settings_path().read_text()).get("default")
        if d in MODELS:
            return d
    except Exception:
        pass
    return auto_default()


def auto_default() -> str:
    """No model chosen yet: the best one this computer's graphics card can run."""
    try:
        vram = imagegen.gpu().get("vram_mb") or 0
        for mid in ("ltx25", "wan22-14b"):
            if vram >= MODELS[mid]["vram"]:
                return mid
        return DEFAULT
    except Exception:
        return DEFAULT


def set_default(model_id: str):
    if model_id not in MODELS:
        raise ImageError(f"no video model called {model_id!r}")
    try:  # keep the file's other settings (e.g. "keyframe")
        s = json.loads(_settings_path().read_text())
        s = s if isinstance(s, dict) else {}
    except Exception:
        s = {}
    s["default"] = model_id
    _settings_path().write_text(json.dumps(s))


def model(model_id: str | None = None) -> dict:
    """A video model's description. <data>/image/video-model.json (or video-model-<id>.json) can override
    its file addresses without a new release."""
    mid = model_id if model_id in MODELS else default_id()
    m = dict(MODELS[mid], id=mid)
    for name in ([f"video-model-{mid}.json"] + (["video-model.json"] if mid == DEFAULT else [])):
        over = imagegen.root() / name
        if over.exists():
            try:
                m.update(json.loads(over.read_text()))
            except Exception:
                pass
    return m


def missing_flags(m: dict, helptext: str | None = None) -> list:
    """Engine options this model needs that the installed image engine lacks ([] when unknown or all there)."""
    if not m.get("needs"):
        return []
    if helptext is None:
        b = imagegen.find_binary()
        if not b:
            return []
        helptext = imagegen._supported(b)
    return [f for f in m["needs"] if not imagegen._flag(helptext, f)] if helptext else []


def listing() -> dict:
    from . import comfy
    d = imagegen.root() / "models"
    out = []
    for mid in MODELS:
        m = model(mid)
        try:
            lacking = missing_flags(m)
        except Exception:
            lacking = []
        files = list(m["files"].values()) + list((m.get("image_files") or {}).values())
        note = m["note"] + (" Needs a newer image engine than the one installed (it updates with ORACLE's "
                            "patch updates)." if lacking else "")
        installed = all((d / f[0]).exists() for f in m["files"].values())
        engine = "built-in"
        if comfy.can_film(mid):  # ComfyUI films it, from its own (safetensors) copies of the files
            engine, lacking = "comfyui", []
            installed = all(comfy.find_helper(h) for h in comfy.film_files(mid))
            note = m["note"]
            if not installed:
                note += f" Films with ComfyUI; the first clip downloads up to {comfy.FILMS[mid]['gb']:g} GB."
        out.append({"id": mid, "name": m["name"], "note": note, "image": m["image"], "vram": m["vram"],
                    "ready": not lacking, "engine": engine,
                    "installed": installed,
                    "fps": m["fps"], "sizes": m["sizes"],
                    **({k: comfy.FILMS[mid][c] for k, c in (("steps", "steps"), ("cfg", "cfg"), ("flow_shift", "shift"))}
                       if engine == "comfyui" else {"steps": m["steps"], "cfg": m["cfg"], "flow_shift": m["flow_shift"]})})
    return {"models": out, "default": default_id(), "exports": EXPORTS, "gpu": imagegen.gpu(),
            "hf_token": bool(imagegen.hf_token()), "step_cache": imagegen.step_cache_settings()}


def frames_for(seconds: float, fps: int, step: int = 4) -> int:
    """Wan needs 4k+1 frames, LTX 8k+1; at most ~121 (memory)."""
    n = int(round(max(1.0, float(seconds)) * fps / step)) * step + 1
    return max(17, min(n, 121))


def videos_dir() -> Path:
    d = imagegen.root() / "video"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
    raise ImageError("ffmpeg is missing (it ships with ORACLE; reinstall, or install ffmpeg)")


def _run(cmd, timeout=600):
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
    if r.returncode != 0:
        lines = (r.stderr or "").strip().splitlines()
        raise ImageError("ffmpeg failed: " + (lines[-1][:400] if lines else f"exit {r.returncode}"))
    return r


def to_mp4(src: Path, dest: Path, fps: int | None = None, audio: bool = False) -> Path:
    """Any clip or numbered-frame pattern -> browser-playable H.264 MP4 (AAC sound kept when audio)."""
    cmd = [ffmpeg(), "-y", "-loglevel", "error"]
    if fps:
        cmd += ["-framerate", str(fps)]
    cmd += ["-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart"] + (["-c:a", "aac", "-b:a", "192k"] if audio else ["-an"]) + [str(dest)]
    _run(cmd)
    return dest


def probe(path: Path) -> dict:
    """Duration and size from ffmpeg's own report (no ffprobe needed)."""
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    err = subprocess.run([ffmpeg(), "-i", str(path)], capture_output=True, text=True, **kw).stderr or ""
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    wh = re.search(r"Video: .*?, (\d{2,5})x(\d{2,5})", err)
    return {"seconds": round(int(d[1]) * 3600 + int(d[2]) * 60 + float(d[3]), 2) if d else None,
            "width": int(wh[1]) if wh else None, "height": int(wh[2]) if wh else None}


def thumbnail(video: Path) -> Path:
    poster = video.with_suffix(".jpg")
    _run([ffmpeg(), "-y", "-loglevel", "error", "-i", str(video), "-frames:v", "1", "-q:v", "3", str(poster)])
    return poster


# ---------------------------------------------------------------- model video (text / image)

def _frame_number(p: Path):
    nums = re.findall(r"\d+", p.stem)
    return (int(nums[-1]) if nums else -1, p.name)


def _hf_find(url: str, name: str) -> str | None:
    """A Hugging Face file moved: ask the repo for its file list and find the same name (or the closest one)."""
    import urllib.request
    mm = re.match(r"https://huggingface\.co/([^/]+/[^/]+)/resolve/([^/]+)/", url)
    if not mm:
        return None
    repo, rev = mm.groups()
    req = urllib.request.Request(f"{HF}/api/models/{repo}", headers={"User-Agent": "oracle-engine"})
    with urllib.request.urlopen(req, timeout=30) as r:
        files = [x["rfilename"] for x in json.loads(r.read()).get("siblings", [])]
    return _closest(name, files) and f"{HF}/{repo}/resolve/{rev}/{_closest(name, files)}"


def _hf_mirror(url: str, name: str) -> str | None:
    """Another public Hugging Face repo holding exactly this file name (not gated)."""
    import urllib.parse
    import urllib.request
    mm = re.match(r"https://huggingface\.co/([^/]+)/([^/]+)/", url)
    terms = [mm.group(2) if mm else "", re.sub(r"[-_.](bf16|fp16|fp8|q8_0)?\.(safetensors|gguf)$", "", name, flags=re.I)]
    seen = set()
    for term in terms:
        if not term:
            continue
        q = urllib.parse.urlencode({"search": term, "limit": 30, "full": "true"})
        req = urllib.request.Request(f"{HF}/api/models?{q}", headers={"User-Agent": "oracle-engine"})
        with urllib.request.urlopen(req, timeout=30) as r:
            hits = json.loads(r.read())
        for h in hits:
            rid = h.get("id") or h.get("modelId")
            if not rid or rid in seen or h.get("gated") or h.get("private"):
                continue
            seen.add(rid)
            for f in (x.get("rfilename", "") for x in h.get("siblings") or []):
                if f.rsplit("/", 1)[-1] == name:
                    return f"{HF}/{rid}/resolve/main/{f}"
    return None


def _closest(name: str, files: list) -> str | None:
    base = [f for f in files if f.rsplit("/", 1)[-1] == name]
    if base:
        return base[0]
    ext = name.rsplit(".", 1)[-1].lower()
    want = set(re.findall(r"[a-z0-9]+", name.lower()))
    scored = [(len(want & set(re.findall(r"[a-z0-9]+", f.lower()))), f) for f in files if f.lower().endswith("." + ext)]
    scored.sort(key=lambda t: (-t[0], len(t[1])))
    return scored[0][1] if scored and scored[0][0] >= max(2, len(want) // 2) else None


def _fetch(url: str, dest: Path, progress, label: str):
    import urllib.error
    try:
        imagegen.download(url, dest, progress, label)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):  # the maker's repo is gated: look for an open copy of the same file
            alt = None
            try:
                alt = _hf_mirror(url, dest.name)
            except Exception:
                pass
            if not alt:
                raise ImageError(f"{dest.name} is behind a licence you have to accept on Hugging Face. Open "
                                 f"{url.split('/resolve/')[0]}, sign in and accept it, then make a read token at "
                                 "huggingface.co/settings/tokens and paste it in Settings → Video models.")
            imagegen.download(alt, dest, progress, label)
            return
        if e.code != 404:
            raise
        alt = None
        try:
            alt = _hf_find(url, dest.name)
        except Exception:
            pass
        if not alt or alt == url:
            raise ImageError(f"the model file {dest.name} isn't at its download address any more ({url}); "
                             "pick another video model in Settings, or tell me so I can update the address")
        imagegen.download(alt, dest, progress, label)


def ensure_model(progress=None, model_id=None, image=False) -> dict:
    m = model(model_id)
    d = imagegen.root() / "models"
    d.mkdir(parents=True, exist_ok=True)
    paths = {}
    files = m.get("image_files") if image and m.get("image_files") else m["files"]
    for role, (name, url) in files.items():
        p = d / name
        if not p.exists():
            _fetch(url, p, progress, f"downloading the video model ({m['name']}: {role})")
        paths[role] = p
    return paths


@__import__("oracle.perf", fromlist=["x"]).timed("video")
def generate(prompt: str, shape: str = "landscape", length: str = "normal", init_image: str | None = None,
             negative: str = NEGATIVE, seed: int | None = None, progress=None, model_id: str | None = None,
             width: int | None = None, height: int | None = None, seconds: float | None = None,
             fps: int | None = None, steps: int | None = None, cfg: float | None = None,
             flow_shift: float | None = None, _safe: bool = False) -> dict:
    """Text-to-video, or image-to-video when init_image is a path. Unset settings come from the model.
    Returns {path, poster, seed, seconds, ..., settings}."""
    m = model(model_id)
    if init_image and not m["image"]:  # this model can't start from a picture: use the all-rounder
        src, m = m, model(DEFAULT)
        # the first model's own defaults (FastWan's 3 steps at CFG 1, say) would ruin the all-rounder's clip
        steps, cfg, flow_shift, fps = (None if v == src.get(k) else v for k, v in
                                       (("steps", steps), ("cfg", cfg), ("flow_shift", flow_shift), ("fps", fps)))
    if not _safe:
        from . import peers  # another computer on this network may film it (Settings → Other computers)
        sent = peers.maybe_send("video", dict(prompt=prompt, shape=shape, length=length, negative=negative, seed=seed,
                                              model_id=m["id"], width=width, height=height, seconds=seconds, fps=fps,
                                              steps=steps, cfg=cfg, flow_shift=flow_shift),
                                {"init_image": init_image}, m, progress)
        if sent:
            return sent
    from . import comfy
    if not _safe and comfy.can_film(m["id"]):
        try:
            return _film_with_comfy(m, prompt, shape, length, init_image, negative, seed, progress, width, height,
                                    seconds, fps, steps, cfg, flow_shift)
        except comfy.ComfyError as e:
            if not _builtin_ready(m, bool(init_image)):
                raise ImageError(str(e))
            setup._say(progress, f"ComfyUI couldn't film this ({str(e)[:160]}); using the built-in engine")
            comfy.free()
    ltx = m.get("family") == "ltx"
    binary = imagegen.ensure_runtime(progress, need_video=True, need=("--audio-vae",) if ltx else ())
    helptext = imagegen._supported(binary)
    if "vid_gen" not in helptext:
        raise ImageError("this build of the image engine can't make video yet; try again after its next release")
    if ltx and "--audio-vae" not in helptext:
        raise ImageError("this build of the image engine can't run LTX-2.5 yet; pick a Wan video model")
    if missing_flags(m, helptext):
        raise ImageError(f"this build of the image engine can't run {m['name']} yet (it lacks "
                         f"{', '.join(missing_flags(m, helptext))}); pick another video model or update the engine")
    if ltx and negative == NEGATIVE:
        negative = m["negative"]
    files = ensure_model(progress, m["id"], image=bool(init_image))
    imagegen.free_gpu_memory()
    w, h = m["sizes"].get(shape, m["sizes"]["landscape"])
    if width and height:
        w, h = (max(256, min(int(v) // 16 * 16, 1280)) for v in (width, height))
    fps = int(fps or m["fps"])
    fps = max(8, min(fps, 30))
    step = 8 if ltx else 4
    frames = frames_for(seconds, m["fps"], step) if seconds else FRAMES.get(length, FRAMES["normal"])
    frames = (frames - 1) // step * step + 1
    if ltx and not seconds:
        frames = {"short": 49, "normal": 97, "long": 121}.get(length, 97)
    steps = max(1, min(int(steps or m["steps"]), 80))
    cfg = float(cfg if cfg not in (None, "") else m["cfg"])
    flow_shift = flow_shift if flow_shift not in (None, "") else m["flow_shift"]
    flow_shift = None if (flow_shift is None or ltx) else float(flow_shift)
    seed = random.randint(1, 2**31 - 1) if seed in (None, "", -1) else int(seed)
    stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{seed}"
    work = videos_dir() / f"work-{stamp}"
    work.mkdir()
    raw = work / ("clip.webm" if ltx else "clip.avi")

    def has(flag):
        return re.search(re.escape(flag) + r"[\s,=\[<]", helptext) is not None

    cmd = [str(binary), "-M", "vid_gen", "--diffusion-model", str(files["diffusion"]), "--vae", str(files["vae"]),
           "-p", prompt, "-n", negative, "-W", str(w), "-H", str(h), "--steps", str(steps),
           "--cfg-scale", f"{cfg:g}", "-s", str(seed), "-o", str(raw)]
    if ltx:  # Gemma reads the prompt; a second VAE makes the soundtrack
        cmd += ["--llm", str(files["llm"]), "--audio-vae", str(files["audio_vae"]), "--fps", str(m["fps"])]
    else:
        cmd += ["--t5xxl", str(files["text"])] if has("--t5xxl") else ["--text-encoder", str(files["text"])]
    for flag, val in (("--video-frames", frames), ("--flow-shift", flow_shift), ("--sampling-method", m["sampler"])):
        if val is not None and has(flag):
            cmd += [flag, str(val)]
    if m.get("sigmas") and steps == m["steps"] and has("--sigmas"):  # the distilled model's trained schedule
        cmd += ["--sigmas", m["sigmas"]]
    if "high_noise" in files:  # Wan 2.2 A14B: two experts, the high-noise one shapes the motion first
        if not has("--high-noise-diffusion-model"):
            raise ImageError("this build of the image engine can't run Wan 2.2 A14B yet; pick another video model")
        cmd += ["--high-noise-diffusion-model", str(files["high_noise"])]
        for flag, val in (("--high-noise-steps", m.get("high_noise_steps", steps // 2)), ("--high-noise-cfg-scale", f"{cfg:g}"),
                          ("--high-noise-sampling-method", m["sampler"])):
            if has(flag):
                cmd += [flag, str(val)]
    vram = (imagegen.gpu().get("vram_mb") or 0)
    savers = ["--diffusion-fa"]
    if vram < max(16000, 2 * m.get("vram", 0)):  # offloading streams the weights over PCIe every step: only where they won't fit
        savers.append("--offload-to-cpu")
    if ltx or _safe or vram < 16000:  # LTX decodes ~100 HD frames: untiled, AMD drivers time out (DeviceLost)  # tiling can leave seams and shimmer between tiles; only use it where memory is tight
        savers += ["--clip-on-cpu", "--vae-tiling"]
    for flag in savers:
        if has(flag):
            cmd.append(flag)
    cmd += imagegen.cache_args(helptext, steps, "video")  # skips near-identical steps: the biggest saving on 30-step clips
    if init_image:
        cmd += ["-i", str(init_image)]
    setup._say(progress, "filming: loading the video model (this takes a minute)")
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    t0 = time.time()
    from . import jobs
    p = jobs.track(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                    cwd=str(work), start_new_session=sys.platform != "win32", **kw))
    tail = []
    try:
        for line in p.stdout:
            line = line.rstrip()
            if line:
                tail = (tail + [line])[-12:]
            mm = re.search(r"(\d+)\s*/\s*(\d+)", line)
            if mm and ("|" in line or "it/s" in line or "s/it" in line):
                a, b = int(mm.group(1)), int(mm.group(2))
                if 0 < b <= 500:
                    el = time.time() - t0
                    eta = f", about {int(el / a * (b - a) / 60) + 1} min left" if a >= 2 else ""
                    setup._say(progress, f"filming: step {a} of {b} ({a * 100 // b}%){eta}")
            elif "decod" in line.lower():
                setup._say(progress, "filming: decoding the frames")
        p.wait(timeout=3600)
        if jobs.cancelled():
            shutil.rmtree(work, ignore_errors=True)
        jobs.check()
    except subprocess.TimeoutExpired:
        p.kill()
        raise ImageError("the video took longer than an hour")
    produced = sorted([f for f in work.iterdir() if f.suffix.lower() in (".avi", ".mp4", ".webm", ".mkv", ".gif")],
                      key=lambda f: f.stat().st_size, reverse=True)
    frames_png = sorted(work.glob("*.png"), key=_frame_number)  # numeric: clip_2 before clip_10
    if p.returncode != 0 or not (produced or frames_png):
        hint = " ".join(tail[-4:])
        if not _safe and re.search(r"DeviceLost|ErrorOutOfDeviceMemory|out of memory|cudaMalloc", " ".join(tail), re.I):
            shutil.rmtree(work, ignore_errors=True)
            setup._say(progress, "the GPU dropped out; retrying smaller and lighter")
            return generate(prompt, shape, "short", init_image, negative, seed, progress, m["id"],
                            int(w * 0.75) // 32 * 32, int(h * 0.75) // 32 * 32, None, fps, steps, cfg, flow_shift,
                            _safe=True)
        if re.search(r"DeviceLost", hint):
            hint = "the GPU driver reset during the render (too heavy for it). Try a shorter or smaller clip. " + hint
        if re.search(r"out of memory|cudaMalloc|CUDA error", hint, re.I):
            hint = "the GPU ran out of memory. Try a shorter clip, close other GPU apps, and retry. " + hint
        shutil.rmtree(work, ignore_errors=True)
        raise ImageError(f"the video engine failed (exit {p.returncode}): {hint[:600]}")
    setup._say(progress, "filming: encoding the MP4")
    out = videos_dir() / f"oracle-{stamp}.mp4"
    if produced:
        to_mp4(produced[0], out, audio=ltx)
    else:  # numbered frames: rename to a clean sequence for ffmpeg
        for i, f in enumerate(frames_png):
            f.rename(work / f"frame_{i:05d}.png")
        to_mp4(work / "frame_%05d.png", out, fps=fps)
    shutil.rmtree(work, ignore_errors=True)
    if fps != m["fps"] and produced:  # play the frames at the chosen rate (slower = slow motion)
        tmp = out.with_suffix(".fps.mp4")
        _run([ffmpeg(), "-y", "-loglevel", "error", "-i", str(out), "-vf", f"setpts={m['fps'] / fps:.4f}*PTS",
              "-r", str(fps), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
              str(tmp)])
        tmp.replace(out)
    info = probe(out)
    settings = {"step_cache": "--cache-mode" in cmd, "model_id": m["id"], "model": m["name"], "prompt": prompt, "negative": negative, "width": w, "height": h,
                "seconds": round(frames / m["fps"], 1), "fps": fps, "steps": steps, "cfg": cfg, "flow_shift": flow_shift,
                "seed": seed, "shape": shape}
    return {"path": str(out), "poster": str(thumbnail(out)), "seed": seed, "seconds": round(time.time() - t0, 1),
            "duration": info["seconds"], "width": info["width"] or w, "height": info["height"] or h,
            "mode": "image" if init_image else "text", "settings": settings}


def _builtin_ready(m: dict, image: bool = False) -> bool:
    """True when the built-in engine already has this model's files (so falling back downloads nothing)."""
    files = m.get("image_files") if image and m.get("image_files") else m["files"]
    return all((imagegen.root() / "models" / name).exists() for name, _url in files.values())


def _film_with_comfy(m, prompt, shape, length, init_image, negative, seed, progress, width, height, seconds, fps,
                     steps, cfg, flow_shift) -> dict:
    """Film through ComfyUI. Settings left at the built-in engine's defaults take ComfyUI's own recipe."""
    from . import comfy, sdserver
    w, h = m["sizes"].get(shape, m["sizes"]["landscape"])
    if width and height:
        w, h = int(width), int(height)
    frames = frames_for(seconds, m["fps"]) if seconds else FRAMES.get(length, FRAMES["normal"])
    fps = max(8, min(int(fps or m["fps"]), 30))
    keep = lambda v, k: None if v in (None, "") or v == m.get(k) else v  # noqa: E731
    seed = random.randint(1, 2**31 - 1) if seed in (None, "", -1) else int(seed)
    sdserver.stop()  # two engines can't share an 8 GB card
    imagegen.free_gpu_memory(keep_image_model=True)
    t0 = time.time()
    used = comfy.film(m["id"], prompt=prompt, negative=negative, width=w, height=h, frames=frames, fps=fps,
                      seed=seed, steps=keep(steps, "steps"), cfg=keep(cfg, "cfg"), shift=keep(flow_shift, "flow_shift"),
                      init_image=init_image, progress=progress)
    setup._say(progress, "filming: encoding the MP4")
    out = videos_dir() / f"oracle-{time.strftime('%Y%m%d-%H%M%S')}-{seed}.mp4"
    try:
        to_mp4(Path(used["path"]), out)
    finally:
        Path(used["path"]).unlink(missing_ok=True)
    info = probe(out)
    settings = {"engine": "comfyui", "model_id": m["id"], "model": m["name"], "prompt": prompt, "negative": negative,
                "width": used["width"], "height": used["height"], "seconds": round(used["frames"] / m["fps"], 1),
                "fps": fps, "steps": used["steps"], "cfg": used["cfg"], "flow_shift": used["shift"],
                "sampler": used["sampler"], "seed": seed, "shape": shape}
    return {"path": str(out), "poster": str(thumbnail(out)), "seed": seed, "seconds": round(time.time() - t0, 1),
            "duration": info["seconds"], "width": info["width"] or used["width"],
            "height": info["height"] or used["height"], "mode": "image" if init_image else "text",
            "settings": settings}


def export(path: Path, fmt: str) -> Path:
    """Re-encode a finished clip: h264, h265, webm, gif, or frames (a zip of PNGs)."""
    if fmt not in EXPORTS:
        raise ImageError(f"unknown export format {fmt!r}")
    out_dir = videos_dir() / "exports"
    out_dir.mkdir(exist_ok=True)
    stem, ff = path.stem, ffmpeg()
    if fmt == "h264":
        return path
    if fmt == "h265":
        out = out_dir / f"{stem}-h265.mp4"
        _run([ff, "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx265", "-crf", "26", "-preset", "medium",
              "-tag:v", "hvc1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(out)], timeout=900)
    elif fmt == "webm":
        out = out_dir / f"{stem}.webm"
        _run([ff, "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libvpx-vp9", "-crf", "32", "-b:v", "0",
              "-row-mt", "1", "-an", str(out)], timeout=900)
    elif fmt == "gif":
        out = out_dir / f"{stem}.gif"
        _run([ff, "-y", "-loglevel", "error", "-i", str(path), "-vf",
              "fps=12,scale='min(640,iw)':-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];"
              "[b][p]paletteuse=dither=sierra2_4a", str(out)], timeout=900)
    else:
        import zipfile
        tmp = out_dir / f"{stem}-frames"
        shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
        _run([ff, "-y", "-loglevel", "error", "-i", str(path), str(tmp / "frame_%04d.png")], timeout=900)
        out = out_dir / f"{stem}-frames.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
            for f in sorted(tmp.glob("*.png")):
                z.write(f, f.name)
        shutil.rmtree(tmp, ignore_errors=True)
    if not out.exists() or out.stat().st_size == 0:
        raise ImageError("the export didn't produce a file")
    return out


# ---------------------------------------------------------------- slideshow

def slideshow(shots: list, shape: str = "landscape", seconds_per_shot: float = 3.5, progress=None) -> dict:
    """Paint each shot with the image engine, then pan/zoom and crossfade them into an MP4."""
    W, H = (1280, 720) if shape != "portrait" else (720, 1280)
    if shape == "square":
        W, H = 1024, 1024
    iw, ih = {"landscape": (1216, 832), "portrait": (832, 1216), "square": (1024, 1024)}.get(shape, (1216, 832))
    t0 = time.time()
    stills = []
    for i, shot in enumerate(shots, 1):
        def say(msg, i=i):
            setup._say(progress, f"shot {i} of {len(shots)}: {msg}")
        stills.append(imagegen.generate(shot, imagegen.DEFAULT_NEGATIVE, iw, ih, progress=say)["path"])
    setup._say(progress, "editing: panning, zooming and crossfading the shots")
    fps, fade = 30, 0.8
    n = int(seconds_per_shot * fps)
    cmd = [ffmpeg(), "-y", "-loglevel", "error"]
    for s in stills:  # one frame in; zoompan generates the shot's frames itself
        cmd += ["-i", s]
    parts = []
    for i in range(len(stills)):
        zin = i % 2 == 0  # alternate zooming in and out, drifting in different directions
        z = "min(1.0+0.12*on/{n},1.12)".format(n=n) if zin else "max(1.12-0.12*on/{n},1.0)".format(n=n)
        x = "iw/2-(iw/zoom/2)+{d}*on".format(d=0.15 if i % 3 else -0.15)
        parts.append(f"[{i}:v]scale={W * 2}:{H * 2}:force_original_aspect_ratio=increase,crop={W * 2}:{H * 2},"
                     f"zoompan=z='{z}':x='{x}':y='ih/2-(ih/zoom/2)':d={n}:s={W}x{H}:fps={fps},setsar=1[v{i}]")
    last, offset = "v0", seconds_per_shot - fade
    for i in range(1, len(stills)):
        parts.append(f"[{last}][v{i}]xfade=transition=fade:duration={fade}:offset={offset:.2f}[x{i}]")
        last, offset = f"x{i}", offset + seconds_per_shot - fade
    out = videos_dir() / f"oracle-slides-{time.strftime('%Y%m%d-%H%M%S')}.mp4"
    cmd += ["-filter_complex", ";".join(parts), "-map", f"[{last}]", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "18", "-movflags", "+faststart", str(out)]
    _run(cmd, timeout=900)
    info = probe(out)
    return {"path": str(out), "poster": str(thumbnail(out)), "seed": None, "seconds": round(time.time() - t0, 1),
            "duration": info["seconds"], "width": info["width"] or W, "height": info["height"] or H,
            "mode": "slides", "stills": [Path(s).name for s in stills]}
