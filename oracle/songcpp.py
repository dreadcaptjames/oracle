"""Songs with acestep.cpp: ACE-Step 1.5 in C++/GGML. No Python packages and no PyTorch.

It runs through Vulkan on AMD, Intel and NVIDIA graphics cards (Metal on Macs, the processor otherwise), so it
doesn't depend on a PyTorch build matching the computer's GPU driver.

  1. the programs: built by this repository's "Song engine (acestep.cpp)" workflow, published to its
     "acestep-cpp" release, downloaded once
  2. the model (GGUF files from Hugging Face, about 7.7 GB), downloaded once
  3. ace-lm plans the song (structure, melody codes) from the style and lyrics; ace-synth renders it to audio

Every location can be overridden in <data folder>/music/song-engine.json under "cpp".
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

from . import imagegen, music, setup
from .imagegen import ImageError

CPP = {
    "name": "ACE-Step 1.5",
    "release": "https://api.github.com/repos/dreadcaptjames/oracle/releases/tags/acestep-cpp",
    "models_repo": "https://huggingface.co/Serveurperso/ACE-Step-1.5-GGUF/resolve/main/",
    "models": {  # file -> approximate size in bytes (for the space check)
        "vae-BF16.gguf": 322 * 2**20,
        "Qwen3-Embedding-0.6B-Q8_0.gguf": 748 * 2**20,
        "acestep-5Hz-lm-4B-Q8_0.gguf": 4200 * 2**20,
    },
    "small_lm": "acestep-5Hz-lm-1.7B-Q8_0.gguf",  # for graphics cards with under 12 GB
    # Recording models, by quality. turbo is quick (8 steps) but its instruments sound thin and synthetic;
    # sft takes 50 steps and plays far more natural instruments; xl-sft is the 4B version (needs 16 GB+).
    "dits": {
        "turbo": ("acestep-v15-turbo-Q8_0.gguf", 2400 * 2**20),
        "sft": ("acestep-v15-sft-Q8_0.gguf", 2400 * 2**20),
        "xl-sft": ("acestep-v15-xl-sft-Q8_0.gguf", 5000 * 2**20),
    },
    # Kept away from: the cheap, synthetic, squashed sound.
    "negative": "MIDI, General MIDI, synthetic instruments, cheap keyboard sounds, thin, tinny, harsh, "
                "distorted, clipping, overcompressed, muddy, low quality",
}


def cfg() -> dict:
    over = music.music_dir() / "song-engine.json"
    c = dict(CPP)
    if over.exists():
        try:
            c.update(json.loads(over.read_text()).get("cpp") or {})
        except Exception:
            pass
    return c


def home() -> Path:
    from .storage import _cfg
    base = Path(_cfg()["big"]) if _cfg().get("big") else music.music_dir()
    d = base / "acestep-cpp"
    d.mkdir(parents=True, exist_ok=True)
    return d


def asset_name() -> str | None:
    if sys.platform == "win32":
        return "acestep-windows-x64-vulkan.zip"
    if sys.platform == "darwin":
        return "acestep-macos-arm64-metal.tar.gz" if setup._arch() == "arm64" else None
    if sys.platform.startswith("linux") and setup._arch() == "amd64":
        return "acestep-linux-x86_64-vulkan.tar.gz"
    return None


def available() -> bool:
    """Can this computer use the C++ engine at all (a build exists for it)?"""
    return asset_name() is not None


def _exe(name: str) -> Path:
    return home() / "bin" / (name + (".exe" if sys.platform == "win32" else ""))


def ensure_programs(progress=None) -> Path:
    stamp = home() / "bin" / "release.json"
    if _exe("ace-lm").exists() and _exe("ace-synth").exists() and stamp.exists():
        return home() / "bin"
    name = asset_name()
    if not name:
        raise ImageError("there's no build of the song engine for this kind of computer yet")
    setup._say(progress, "finding the song engine")
    req = urllib.request.Request(cfg()["release"], headers={"User-Agent": "oracle-engine",
                                                            "Accept": "application/vnd.github+json"})
    try:
        rel = json.loads(urllib.request.urlopen(req, timeout=30).read())
    except Exception as e:
        raise ImageError(f"couldn't reach the song engine's download page: {e}")
    asset = next((a for a in rel.get("assets", []) if a["name"] == name), None)
    if not asset:
        raise ImageError(f"the song engine download ({name}) isn't published yet")
    bin_dir = home() / "bin"
    tmp = home() / name
    imagegen.download(asset["browser_download_url"], tmp, progress, "downloading the song engine")
    shutil.rmtree(bin_dir, ignore_errors=True)
    bin_dir.mkdir(parents=True)
    if name.endswith(".zip"):
        with zipfile.ZipFile(tmp) as z:
            for m in z.infolist():
                if ".." in Path(m.filename).parts or m.filename.startswith("/"):
                    continue
                z.extract(m, bin_dir)
    else:
        with tarfile.open(tmp) as t:
            t.extractall(bin_dir, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(bin_dir)
    tmp.unlink(missing_ok=True)
    if sys.platform != "win32":
        for f in bin_dir.iterdir():
            if f.is_file() and not f.suffix:
                f.chmod(0o755)
    stamp.write_text(json.dumps({"asset": name, "updated": asset.get("updated_at"), "when": time.time()}))
    return bin_dir


def lm_file() -> str:
    """The planning model: the 4B one needs a roomy graphics card; smaller cards use the 1.7B."""
    g = imagegen.gpu() or {}
    return CPP["small_lm"] if 0 < g.get("vram_mb", 0) < 12000 else "acestep-5Hz-lm-4B-Q8_0.gguf"


def dit_for(quality: str = "standard") -> str:
    """Which recording model a quality setting uses."""
    if quality == "draft":
        return "turbo"
    g = imagegen.gpu() or {}
    if g.get("vram_mb", 0) >= 16000:  # the 4B model is far better; use it whenever it fits
        return "xl-sft"
    return "sft"


def ensure_models(progress=None, dit: str = "turbo") -> Path:
    c = cfg()
    d = home() / "models"
    d.mkdir(parents=True, exist_ok=True)
    files = {k: v for k, v in c["models"].items() if "lm-" not in k}
    files[lm_file()] = c["models"].get(lm_file(), 2000 * 2**20)
    name, size = c["dits"][dit]
    files[name] = size
    missing = {f: n for f, n in files.items() if not (d / f).exists()}
    if missing:
        from . import storage
        storage.need_space(d, sum(missing.values()), "the song model")
        for i, f in enumerate(missing, 1):
            imagegen.download(c["models_repo"] + f, d / f, progress,
                              f"downloading the song model ({i}/{len(missing)}, first time only)")
    return d


def _env() -> dict:
    env = dict(os.environ)
    from . import devices
    env.update(devices.env("music"))
    if sys.platform.startswith("linux"):  # the bundled ggml backends sit next to the programs
        env["LD_LIBRARY_PATH"] = str(home() / "bin") + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env


def _device() -> list:
    from . import devices
    return ["--device", "CPU"] if devices.cpu("music") else []


def _run(args: list, cwd: Path, progress, phase: str) -> list:
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    from . import jobs
    p = jobs.track(subprocess.Popen(args, cwd=str(cwd), env=_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1, start_new_session=sys.platform != "win32", **kw))
    tail = []
    for raw in p.stdout:
        for line in raw.replace("\r", "\n").splitlines():
            line = line.strip()
            if not line:
                continue
            tail = (tail + [line])[-12:]
            m = re.search(r"(\d+)\s*/\s*(\d+)", line)
            if m and 0 < int(m.group(2)) < 100_000 and re.search(r"step|token|tile|chunk|%", line, re.I):
                setup._say(progress, f"{phase}: {int(m.group(1)) * 100 // int(m.group(2))}%")
    p.wait()
    jobs.check()
    if p.returncode != 0:
        hint = " ".join(tail[-5:])
        if re.search(r"out of memory|ErrorOutOfDeviceMemory|failed to allocate", hint, re.I):
            hint = "the graphics card ran out of memory; try a shorter song or close other GPU apps. " + hint
        raise ImageError(f"the song engine failed while {phase}: {hint[:700]}")
    return tail


def language_of(text: str) -> str:
    """The lyrics' language, for the commonest cases: English, or a script that names its language."""
    words = re.sub(r"\[[^\]]*\]", " ", text or "")
    letters = [c for c in words if c.isalpha()]
    if len(letters) < 20:
        return ""
    for lang, lo, hi in (("ja", 0x3040, 0x30FF), ("ko", 0xAC00, 0xD7AF), ("zh", 0x4E00, 0x9FFF), ("ru", 0x0400, 0x04FF),
                         ("ar", 0x0600, 0x06FF), ("hi", 0x0900, 0x097F), ("el", 0x0370, 0x03FF)):
        if sum(lo <= ord(c) <= hi for c in letters) > len(letters) * 0.3:
            return lang
    if sum(c.isascii() for c in letters) > len(letters) * 0.97:
        common = set(re.findall(r"[a-z']+", words.lower()))
        if len(common & {"the", "and", "you", "i", "my", "to", "a", "of", "in", "me", "is", "it", "your", "on"}) >= 3:
            return "en"
    return ""


def generate(caption: str, lyrics: str, duration: float = 120, seed: int | None = None, progress=None,
             steps: int | None = None, bpm: int | None = None, key: str = "", quality: str = "") -> dict:
    """Render a song. lyrics may be '[instrumental]'. Returns songgen.generate-like info."""
    bins = ensure_programs(progress)
    if not quality:  # ORACLE's old step counts: 30 draft, 60 standard, 100 studio
        quality = "standard" if not steps else "draft" if int(steps) <= 30 else "studio" if int(steps) >= 100 else "standard"
    dit = dit_for(quality)
    try:
        models = ensure_models(progress, dit)
    except Exception as e:
        if dit == "turbo":
            raise
        setup._say(progress, f"couldn't fetch the {dit} recording model ({e}); using the quick one")
        dit = "turbo"
        models = ensure_models(progress, dit)
    imagegen.free_gpu_memory()
    seed = random.randint(1, 2**31 - 1) if seed is None else int(seed)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    work = music.music_dir() / f"work-{stamp}-{seed}"
    work.mkdir()
    instrumental = not lyrics or lyrics.strip().lower() in ("[instrumental]", "[inst]")
    req = {"caption": caption[:1000], "lyrics": "[Instrumental]" if instrumental else lyrics,
           "duration": max(10.0, min(float(duration), 600.0)), "seed": seed, "output_format": "wav16"}
    lang = language_of(lyrics)
    if lang and not instrumental:  # left to itself the small planner can guess wrong (it picked Tamil for English)
        req["vocal_language"] = lang
    if bpm:
        req["bpm"] = int(bpm)
    if key:
        req["keyscale"] = key
    req["synth_model"] = cfg()["dits"][dit][0]
    req["lm_negative_prompt"] = cfg()["negative"]
    if dit != "turbo":
        req["inference_steps"] = 80 if quality == "studio" else 60
    elif steps and int(steps) <= 20:  # the turbo model is made for about 8 steps
        req["inference_steps"] = int(steps)
    (work / "request.json").write_text(json.dumps(req), encoding="utf-8")
    t0 = time.time()
    try:
        setup._say(progress, "planning the song: structure, melody and arrangement")
        _run([str(bins / _exe("ace-lm").name), "--models", str(models), "--request", "request.json"] + _device(),
             work, progress, "planning the song")
        plans = sorted(work.glob("request[0-9]*.json"))
        if not plans:
            raise ImageError("the song engine planned nothing (no request0.json)")
        setup._say(progress, "recording: singing and playing every part")
        _run([str(bins / _exe("ace-synth").name), "--models", str(models), "--request", plans[0].name] + _device(),
             work, progress, "recording")
        audio = sorted([f for f in work.iterdir() if f.suffix.lower() in (".wav", ".mp3", ".flac")],
                       key=lambda f: f.stat().st_mtime)
        if not audio:
            raise ImageError("the song engine finished but produced no audio")
        slug = re.sub(r"[^a-z0-9]+", "-", caption.lower()).strip("-")[:40] or "song"
        base = music.music_dir() / f"{slug}-{stamp}"
        wav = base.with_suffix(".wav")
        from .videogen import ffmpeg
        kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
        subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", str(audio[-1]), "-ar", str(music.RATE), "-ac", "2",
                        "-c:a", "pcm_s16le", str(wav)], check=True, **kw)
        setup._say(progress, "encoding the MP3")
        music.to_mp3(wav, base.with_suffix(".mp3"), level=False)  # it comes out mastered: levelling again squashes it
    finally:
        shutil.rmtree(work, ignore_errors=True)
    import wave
    with wave.open(str(wav), "rb") as w:
        dur = w.getnframes() / w.getframerate()
    return {"base": base.name, "duration": round(dur, 1), "render_seconds": round(time.time() - t0, 1),
            "peaks": music.peaks(wav), "seed": seed, "model": dit}


STEMS = ("vocals", "backing_vocals", "drums", "bass", "guitar", "keyboard", "percussion", "strings", "synth",
         "brass", "woodwinds", "fx")


def stem_file(base: str, track: str) -> Path:
    return music.music_dir() / f"{base}.stem-{track}.wav"


def extract_stems(base: str, tracks: list, progress=None) -> dict:
    """Pull separate instrument tracks out of a finished song with the song engine's 'extract' task.
    Each stem is one pass of the SFT recording model. Returns {track: file name}; stems already made are reused."""
    src = music.music_dir() / f"{base}.wav"
    if not src.is_file():
        raise ImageError("that song's WAV file is gone, so it can't be split")
    tracks = [t for t in tracks if t in STEMS] or ["vocals", "drums", "bass"]
    out = {t: stem_file(base, t).name for t in tracks if stem_file(base, t).exists()}
    todo = [t for t in tracks if t not in out]
    if not todo:
        return out
    bins = ensure_programs(progress)
    models = ensure_models(progress, "sft")  # extract needs the SFT (or base) model, not turbo
    imagegen.free_gpu_memory()
    import wave
    with wave.open(str(src), "rb") as w:
        dur = w.getnframes() / w.getframerate()
    from .videogen import ffmpeg
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    for i, t in enumerate(todo, 1):
        work = music.music_dir() / f"work-stem-{base[:40]}-{t}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        try:
            req = {"task_type": "extract", "track": t, "caption": t.replace("_", " "), "lyrics": "",
                   "duration": round(dur, 2), "synth_model": cfg()["dits"]["sft"][0], "inference_steps": 50,
                   "output_format": "wav16", "seed": 1}
            (work / "request.json").write_text(json.dumps(req), encoding="utf-8")
            phase = f"separating the {t.replace('_', ' ')} ({i}/{len(todo)})"
            setup._say(progress, phase)
            _run([str(bins / _exe("ace-synth").name), "--models", str(models), "--request", "request.json",
                  "--src-audio", str(src)] + _device(), work, progress, phase)
            audio = sorted([f for f in work.iterdir() if f.suffix.lower() in (".wav", ".mp3", ".flac")],
                           key=lambda f: f.stat().st_mtime)
            if not audio:
                raise ImageError(f"the song engine made no {t} track")
            subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", str(audio[-1]), "-ar", str(music.RATE),
                            "-ac", "2", "-c:a", "pcm_s16le", str(stem_file(base, t))], check=True, **kw)
            out[t] = stem_file(base, t).name
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return out
