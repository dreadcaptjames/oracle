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
    "fps": 24, "steps": 20, "cfg": 5.0, "flow_shift": 5.0, "sampler": "euler",
}
SIZES = {"landscape": (832, 480), "portrait": (480, 832), "square": (640, 640)}
FRAMES = {"short": 49, "normal": 65, "long": 81}  # Wan needs 4k+1 frames
NEGATIVE = "blurry, low quality, static, flickering, distorted, deformed, watermark, text, jpeg artifacts"


def model() -> dict:
    over = imagegen.root() / "video-model.json"
    if over.exists():
        try:
            m = dict(MODEL)
            m.update(json.loads(over.read_text()))
            return m
        except Exception:
            pass
    return MODEL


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


def to_mp4(src: Path, dest: Path, fps: int | None = None) -> Path:
    """Any clip or numbered-frame pattern -> browser-playable H.264 MP4."""
    cmd = [ffmpeg(), "-y", "-loglevel", "error"]
    if fps:
        cmd += ["-framerate", str(fps)]
    cmd += ["-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", "-an", str(dest)]
    _run(cmd)
    return dest


def probe(path: Path) -> dict:
    """Duration and size from ffmpeg's own report (no ffprobe needed)."""
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    err = subprocess.run([ffmpeg(), "-i", str(path)], capture_output=True, text=True, **kw).stderr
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


def ensure_model(progress=None) -> dict:
    m = model()
    d = imagegen.root() / "models"
    d.mkdir(parents=True, exist_ok=True)
    paths = {}
    for role, (name, url) in m["files"].items():
        p = d / name
        if not p.exists():
            imagegen.download(url, p, progress, f"downloading the video model ({m['name']}: {role})")
        paths[role] = p
    return paths


def generate(prompt: str, shape: str = "landscape", length: str = "normal", init_image: str | None = None,
             negative: str = NEGATIVE, seed: int | None = None, progress=None) -> dict:
    """Text-to-video, or image-to-video when init_image is a path. Returns {path, poster, seed, seconds, ...}."""
    m = model()
    binary = imagegen.ensure_runtime(progress, need_video=True)
    helptext = imagegen._supported(binary)
    if "vid_gen" not in helptext:
        raise ImageError("this build of the image engine can't make video yet; try again after its next release")
    files = ensure_model(progress)
    imagegen.free_gpu_memory()
    w, h = SIZES.get(shape, SIZES["landscape"])
    frames = FRAMES.get(length, FRAMES["normal"])
    seed = random.randint(1, 2**31 - 1) if seed is None else int(seed)
    stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{seed}"
    work = videos_dir() / f"work-{stamp}"
    work.mkdir()
    raw = work / "clip.avi"

    def has(flag):
        return re.search(re.escape(flag) + r"[\s,=\[<]", helptext) is not None

    cmd = [str(binary), "-M", "vid_gen", "--diffusion-model", str(files["diffusion"]), "--vae", str(files["vae"]),
           "-p", prompt, "-n", negative, "-W", str(w), "-H", str(h), "--steps", str(m["steps"]),
           "--cfg-scale", str(m["cfg"]), "-s", str(seed), "-o", str(raw)]
    cmd += ["--t5xxl", str(files["text"])] if has("--t5xxl") else ["--text-encoder", str(files["text"])]
    for flag, val in (("--video-frames", frames), ("--flow-shift", m["flow_shift"]), ("--sampling-method", m["sampler"])):
        if has(flag):
            cmd += [flag, str(val)]
    for flag in ("--diffusion-fa", "--offload-to-cpu", "--clip-on-cpu", "--vae-tiling"):
        if has(flag):  # these keep a 5B video model within an 8 GB card
            cmd.append(flag)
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
        if re.search(r"out of memory|cudaMalloc|CUDA error", hint, re.I):
            hint = "the GPU ran out of memory. Try a shorter clip, close other GPU apps, and retry. " + hint
        shutil.rmtree(work, ignore_errors=True)
        raise ImageError(f"the video engine failed (exit {p.returncode}): {hint[:600]}")
    setup._say(progress, "filming: encoding the MP4")
    out = videos_dir() / f"oracle-{stamp}.mp4"
    if produced:
        to_mp4(produced[0], out)
    else:  # numbered frames: rename to a clean sequence for ffmpeg
        for i, f in enumerate(frames_png):
            f.rename(work / f"frame_{i:05d}.png")
        to_mp4(work / "frame_%05d.png", out, fps=m["fps"])
    shutil.rmtree(work, ignore_errors=True)
    info = probe(out)
    return {"path": str(out), "poster": str(thumbnail(out)), "seed": seed, "seconds": round(time.time() - t0, 1),
            "duration": info["seconds"], "width": info["width"] or w, "height": info["height"] or h,
            "mode": "image" if init_image else "text"}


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
