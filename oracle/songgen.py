"""Full songs (with vocals from lyrics, or instrumental) using ACE-Step.

ACE-Step needs PyTorch, which can't live inside ORACLE's app bundle, so ORACLE builds
a private Python environment in its data folder the first time a song is requested:

  1. a portable CPython (python-build-standalone)
  2. PyTorch (CUDA build on NVIDIA GPUs) and ACE-Step, installed with pip
  3. the ACE-Step model weights (downloaded by ACE-Step on first use)

Songs are rendered in a separate worker process that reports progress. Every
download location and package spec is in ENGINE and can be overridden without a
new release by <data folder>/music/song-engine.json.
"""
from __future__ import annotations

import hashlib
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
from pathlib import Path

from . import imagegen, music, setup
from .imagegen import ImageError

ENGINE = {
    "name": "ACE-Step",
    "python_releases": "https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest",
    "python_version": "3.11",
    # torchaudio 2.9+ moved saving audio to torchcodec, which ACE-Step doesn't install: stay on 2.8
    # torchvision must be the build made for the same PyTorch, or loading the model fails with
    # "operator torchvision::nms does not exist": 0.23 goes with 2.8
    "torch": ["torch==2.8.*", "torchaudio==2.8.*", "torchvision==0.23.*"],
    "torch_index_nvidia": "https://download.pytorch.org/whl/cu126",
    "torch_index_amd": "https://download.pytorch.org/whl/rocm6.4",
    "packages": ["https://github.com/ace-step/ACE-Step/archive/refs/heads/main.zip"],
    "checkpoint_repo": "ACE-Step/ACE-Step-v1-3.5B",
    "steps": 60,
}

WORKER = r'''
"""ORACLE's ACE-Step worker: runs inside the private Python environment."""
import inspect, json, os, sys, time
job = json.load(open(sys.argv[1], encoding="utf-8"))
def say(msg): print("ORACLE " + msg, flush=True)
say("loading the song model")
from acestep.pipeline_ace_step import ACEStepPipeline
kw = dict(checkpoint_dir=job["checkpoints"], dtype=job.get("dtype") or ("bfloat16" if job["gpu"] in ("nvidia", "amd") else "float32"),
          torch_compile=False, cpu_offload=job.get("vram_mb", 0) < 16000 and job["gpu"] != "apple", overlapped_decode=True)
sig = inspect.signature(ACEStepPipeline.__init__).parameters
pipe = ACEStepPipeline(**{k: v for k, v in kw.items() if k in sig})
call = dict(format="wav", audio_duration=job["duration"], prompt=job["tags"], lyrics=job["lyrics"],
            infer_step=job["steps"], guidance_scale=15.0, scheduler_type="euler", cfg_type="apg", omega_scale=10.0,
            manual_seeds=[job["seed"]], guidance_interval=0.5, guidance_interval_decay=0.0, min_guidance_scale=3.0,
            use_erg_tag=True, use_erg_lyric=True, use_erg_diffusion=True, oss_steps=[],
            guidance_scale_text=0.0, guidance_scale_lyric=0.0, save_path=job["out"])
sig = inspect.signature(pipe.__call__).parameters
if not any(p.kind == p.VAR_KEYWORD for p in sig.values()):
    call = {k: v for k, v in call.items() if k in sig}
say("composing")
pipe(**call)
say("done")
'''


def engine() -> dict:
    over = music.music_dir() / "song-engine.json"
    if over.exists():
        try:
            e = dict(ENGINE); e.update(json.loads(over.read_text())); return e
        except Exception:
            pass
    return ENGINE


def env_dir() -> Path:
    from .storage import _cfg
    if _cfg().get("big"):  # moved to another drive in Settings -> Storage
        d = Path(_cfg()["big"]) / "song-engine"
        d.mkdir(parents=True, exist_ok=True)
        return d
    d = music.music_dir() / "song-engine"
    d.mkdir(parents=True, exist_ok=True)
    return d


def python_exe() -> Path | None:
    base = env_dir() / "python"
    for cand in (base / "python.exe", base / "bin" / "python3", base / "install" / "python.exe",
                 base / "install" / "bin" / "python3"):
        if cand.is_file():
            return cand
    return None


def _pick_python(assets: list, version: str) -> dict | None:
    if sys.platform == "win32":
        triple = "x86_64-pc-windows-msvc"
    elif sys.platform == "darwin":
        triple = ("aarch64" if setup._arch() == "arm64" else "x86_64") + "-apple-darwin"
    else:
        triple = ("aarch64" if setup._arch() == "arm64" else "x86_64") + "-unknown-linux-gnu"
    def ver(a):  # 3.11.14 must beat 3.11.9: compare numbers, not text
        m = re.match(r"cpython-(\d+)\.(\d+)\.(\d+)\+(\d+)", a["name"])
        return tuple(int(x) for x in m.groups()) if m else (0,)
    ok = [a for a in assets if a["name"].startswith(f"cpython-{version}.") and triple in a["name"]
          and a["name"].endswith("install_only.tar.gz") and "stripped" not in a["name"] and "debug" not in a["name"]]
    return max(ok, key=ver) if ok else None


def ensure_python(progress=None) -> Path:
    py = python_exe()
    if py:
        return py
    e = engine()
    setup._say(progress, "finding a private Python for the song engine")
    req = urllib.request.Request(e["python_releases"], headers={"User-Agent": "oracle-engine",
                                                                 "Accept": "application/vnd.github+json"})
    rel = json.loads(urllib.request.urlopen(req, timeout=30).read())
    a = _pick_python(rel.get("assets", []), e["python_version"])
    if not a:
        raise ImageError(f"no portable Python {e['python_version']} for this computer in release {rel.get('tag_name')}")
    tgz = env_dir() / a["name"]
    imagegen.download(a["browser_download_url"], tgz, progress, "downloading Python for the song engine")
    with tarfile.open(tgz) as t:
        t.extractall(env_dir(), filter="data") if hasattr(tarfile, "data_filter") else t.extractall(env_dir())
    tgz.unlink(missing_ok=True)
    py = python_exe()
    if not py:
        raise ImageError("the portable Python archive had an unexpected layout")
    return py


def _pip(py: Path, args: list, progress, label: str):
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    from . import jobs
    p = jobs.track(subprocess.Popen([str(py), "-m", "pip", "install", "--disable-pip-version-check", "--no-input"] + args,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         start_new_session=sys.platform != "win32", **kw))
    tail = []
    for line in p.stdout:
        line = line.strip()
        if line:
            tail = (tail + [line])[-8:]
        m = re.match(r"(Downloading|Collecting|Installing collected packages:)\s*(\S+)?(.*)", line)
        if m:
            what = (m.group(2) or "").rsplit("/", 1)[-1][:60]
            size = re.search(r"\(([\d.]+ [kMG]B)\)", line)
            setup._say(progress, f"{label}: {m.group(1).lower()} {what}{' (' + size.group(1) + ')' if size else ''}")
    p.wait()
    jobs.check()
    if p.returncode != 0:
        raise ImageError(f"installing the song engine failed: {' '.join(tail[-3:])[:500]}")


def ensure_packages(progress=None) -> Path:
    py = ensure_python(progress)
    e = engine()
    g = imagegen.gpu()
    gpu_key = True if g["vendor"] == "nvidia" else "amd" if g["vendor"] == "amd" else False  # (NVIDIA key unchanged)
    spec = json.dumps([e["torch"], e["packages"], gpu_key], sort_keys=True)  # reinstall if the GPU changes
    stamp = env_dir() / "installed.json"
    if stamp.exists() and json.loads(stamp.read_text()).get("spec") == hashlib.sha1(spec.encode()).hexdigest():
        return py
    _pip(py, ["--upgrade", "pip"], progress, "preparing the song engine")
    torch_args = list(e["torch"])
    if g["vendor"] == "nvidia" and sys.platform != "darwin":
        torch_args += ["--index-url", e["torch_index_nvidia"]]
    elif g["vendor"] == "amd" and sys.platform.startswith("linux"):
        torch_args += ["--index-url", e["torch_index_amd"]]  # PyTorch for AMD GPUs (ROCm)
    _pip(py, torch_args, progress, "installing PyTorch for your GPU (about 3 GB)")
    pins = env_dir() / "constraints.txt"  # ACE-Step's own requirements must not swap the GPU build of PyTorch
    pins.write_text("\n".join(x for x in e["torch"] if "=" in x) + "\n")
    _pip(py, list(e["packages"]) + ["-c", str(pins)], progress, f"installing {e['name']}")
    stamp.write_text(json.dumps({"spec": hashlib.sha1(spec.encode()).hexdigest(), "when": time.time()}))
    return py


def status() -> dict:
    return {"python": bool(python_exe()), "installed": (env_dir() / "installed.json").exists(),
            "engine": engine()["name"], "gpu": imagegen.gpu()}


_BROKEN = re.compile(r"torchvision::\w+ does not exist|undefined symbol|Failed to import transformers|"
                     r"No module named '(torch\w*|transformers|diffusers|acestep)'|DLL load failed|"
                     r"partially initialized module 'torch", re.I)


def repair(progress=None):
    """Mismatched PyTorch packages: reinstall the pinned set over whatever is there."""
    py = ensure_python(progress)
    e, g = engine(), imagegen.gpu()
    args = ["--force-reinstall", "--no-deps"] + list(e["torch"])
    if g["vendor"] == "nvidia" and sys.platform != "darwin":
        args += ["--index-url", e["torch_index_nvidia"]]
    elif g["vendor"] == "amd" and sys.platform.startswith("linux"):
        args += ["--index-url", e["torch_index_amd"]]
    _pip(py, args, progress, "repairing the song engine: reinstalling matching PyTorch packages")
    (env_dir() / "installed.json").unlink(missing_ok=True)
    (env_dir() / "gpu.json").unlink(missing_ok=True)
    ensure_packages(progress)


PROBE = r'''
import json, sys
out = {}
try:
    import torch
    out.update(torch=torch.__version__, hip=getattr(torch.version, "hip", None), cuda=torch.version.cuda,
               arches=(torch.cuda.get_arch_list() if torch.cuda.is_available() else []),
               devices=[dict(name=torch.cuda.get_device_name(i),
                             arch=getattr(torch.cuda.get_device_properties(i), "gcnArchName", ""))
                        for i in range(torch.cuda.device_count())])
    def test(dtype):
        x = torch.randn(256, 256, device="cuda", dtype=dtype)
        y = torch.nn.functional.softmax(x @ x, dim=-1)
        c = torch.nn.functional.conv1d(x[None, :8], torch.randn(8, 8, 3, device="cuda", dtype=dtype), padding=1)
        torch.cuda.synchronize()
        return float(y.float().sum()) + float(c.float().sum())
    for name, dt in (("float32", torch.float32), ("bfloat16", torch.bfloat16), ("float16", torch.float16)):
        try:
            test(dt); out[name] = "ok"
        except Exception as e:
            out[name] = str(e).splitlines()[0][:160]
except Exception as e:
    out["error"] = str(e).splitlines()[0][:300]
print("PROBE " + json.dumps(out))
'''


def _probe(py: Path, env: dict) -> dict:
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    script = env_dir() / "oracle_probe.py"
    script.write_text(PROBE, encoding="utf-8")
    try:
        r = subprocess.run([str(py), str(script)], capture_output=True, text=True, timeout=240, env=env, **kw)
        line = [x for x in (r.stdout or "").splitlines() if x.startswith("PROBE ")]
        return json.loads(line[-1][6:]) if line else {"error": ((r.stderr or "").strip().splitlines() or ["no output"])[-1][:300]}
    except Exception as e:
        return {"error": str(e)[:300]}


def gpu_setup(progress=None, force: bool = False) -> dict:
    """Find GPU settings that really run on this computer (which AMD GPU, which chip family, which number
    format), test each, and remember the first that works. Returns {"env": {...}, "dtype": ..., "report": ...}."""
    saved = env_dir() / "gpu.json"
    if saved.exists() and not force:
        try:
            return json.loads(saved.read_text())
        except Exception:
            pass
    py = ensure_python(progress)
    g = imagegen.gpu() or {}
    base = {}
    if g.get("vendor") == "amd":
        from .enhance import amd_env
        base = amd_env()
    cands = [base]
    if g.get("vendor") == "amd":
        # settings from the rest of the system (a global HSA_OVERRIDE_GFX_VERSION, a system ROCm on the
        # library path) can make PyTorch's own ROCm load the wrong code: None removes a variable
        clean = {k: None for k in _ROCM_VARS}
        # a system ROCm (e.g. /opt/rocm listed in ld.so.conf) can supply its own, newer copies of libraries that
        # PyTorch also brings: mixing the two fails with "invalid device function". Put PyTorch's first.
        own = torch_lib_dir()
        if own:
            mine = dict(clean, LD_LIBRARY_PATH=str(own))
            cands += [mine, dict(mine, ROCR_VISIBLE_DEVICES="0"), dict(mine, ROCR_VISIBLE_DEVICES="1")]
        cands += [clean]
        # ROCR_VISIBLE_DEVICES hides the other GPU (e.g. the processor's own graphics) from the whole runtime,
        # not just from PyTorch as HIP_VISIBLE_DEVICES does
        for i in range(2):
            cands += [dict(clean, ROCR_VISIBLE_DEVICES=str(i)),
                      dict(clean, ROCR_VISIBLE_DEVICES=str(i), HSA_OVERRIDE_GFX_VERSION="11.0.0")]
        cands += [dict(clean, HSA_OVERRIDE_GFX_VERSION="11.0.0")]
        for i in range(2):
            cands.append(dict(base, HIP_VISIBLE_DEVICES=str(i)))
    seen, tried = [], []
    for c in cands:
        if c in seen:
            continue
        seen.append(c)
        shown = {k: v for k, v in c.items() if v is not None}
        setup._say(progress, "testing the graphics card for the song engine" +
                   (f" ({', '.join(f'{k}={v}' for k, v in shown.items())})" if shown else ""))
        r = _probe(py, apply_env(dict(os.environ), c))
        tried.append({"env": shown, "clean": any(v is None for v in c.values()), **r})
        if r.get("float32") == "ok":
            dtype = "bfloat16" if r.get("bfloat16") == "ok" else "float16" if r.get("float16") == "ok" else "float32"
            out = {"env": c, "dtype": dtype, "report": r}
            saved.write_text(json.dumps(out))
            return out
    if g.get("vendor") == "amd" and sys.platform.startswith("linux") and _upgrade_rocm(progress):
        return gpu_setup(progress, force=True)  # same tests on the newer PyTorch
    raise ImageError("the song engine can't run on this graphics card. " + _gpu_report(tried))


def _ver(tag: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", tag))


def rocm_indexes() -> list:
    """PyTorch's ROCm builds that exist right now, newest first (read from PyTorch's download index)."""
    req = urllib.request.Request("https://download.pytorch.org/whl/", headers={"User-Agent": "oracle-engine"})
    html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
    tags = set(re.findall(r'(rocm\d+(?:\.\d+)*)/', html))
    return sorted(tags, key=_ver, reverse=True)


def _has_wheels(tag: str, pyver: str = "cp311") -> bool:
    """Does this ROCm folder really hold PyTorch, torchaudio and torchvision for our Python on this computer?
    (A new folder can exist before anything is built into it.)"""
    for pkg in ("torch", "torchaudio", "torchvision"):
        try:
            req = urllib.request.Request(f"https://download.pytorch.org/whl/{tag}/{pkg}/", headers={"User-Agent": "oracle-engine"})
            html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
        except Exception:
            return False
        if not re.search(rf"{pyver}-{pyver}-(?:manylinux\w*|linux)_x86_64", html):
            return False
    return True


def _upgrade_rocm(progress=None) -> bool:
    """PyTorch's bundled ROCm can be too old for a new Linux kernel's GPU driver: then nothing runs, on any
    setting. Move the song engine to PyTorch's newest ROCm build (once). Returns True if it changed."""
    over = music.music_dir() / "song-engine.json"
    cur = json.loads(over.read_text()) if over.exists() else {}
    if cur.get("rocm_upgraded"):
        return False
    try:
        tags = rocm_indexes()
    except Exception:
        return False
    now = re.search(r"rocm[\d.]+", engine()["torch_index_amd"])
    newer = [t for t in tags if not now or _ver(t) > _ver(now.group(0))][:8]
    setup._say(progress, "looking for a newer PyTorch for AMD GPUs")
    newest = next((t for t in newer if _has_wheels(t)), None)
    if not newest:
        return False
    setup._say(progress, f"this computer's GPU driver is newer than the song engine's PyTorch: moving to PyTorch for {newest} (one time, about 3 GB)")
    py = ensure_python(progress)
    index = f"https://download.pytorch.org/whl/{newest}"
    _pip(py, ["--upgrade", "--force-reinstall", "--no-deps", "torch", "torchaudio", "torchvision",
              "--index-url", index], progress, f"installing PyTorch for {newest}")
    # the PyTorch dependencies (and torchcodec, which newer torchaudio saves audio with)
    _pip(py, ["torch", "torchaudio", "torchvision", "torchcodec", "--index-url", index,
              "--extra-index-url", "https://pypi.org/simple"], progress, "completing PyTorch")
    ver = subprocess.run([str(py), "-c", "import torch;print(torch.__version__.split('+')[0])"],
                         capture_output=True, text=True).stdout.strip().splitlines()[-1:]
    cur.update(rocm_upgraded=newest, torch_index_amd=index,
               torch=[f"torch=={ver[0]}"] if ver else ["torch"])  # keep this build from now on
    over.write_text(json.dumps(cur))
    # record the new spec so the next song doesn't reinstall the old PyTorch
    e = engine(); g = imagegen.gpu()
    gpu_key = True if g["vendor"] == "nvidia" else "amd" if g["vendor"] == "amd" else False
    spec = json.dumps([e["torch"], e["packages"], gpu_key], sort_keys=True)
    (env_dir() / "installed.json").write_text(json.dumps({"spec": hashlib.sha1(spec.encode()).hexdigest(), "when": time.time()}))
    (env_dir() / "gpu.json").unlink(missing_ok=True)
    return True


_ROCM_VARS = ("HSA_OVERRIDE_GFX_VERSION", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
              "GPU_DEVICE_ORDINAL", "LD_LIBRARY_PATH", "LD_PRELOAD", "ROCM_PATH", "ROCM_HOME", "HIP_PATH",
              "HSA_PATH", "HIP_PLATFORM", "PYTORCH_ROCM_ARCH")


def torch_lib_dir() -> Path | None:
    """PyTorch's own library folder inside the private environment (it bundles its ROCm/CUDA libraries)."""
    base = env_dir() / "python"
    for cand in sorted(base.glob("**/site-packages/torch/lib")):
        if cand.is_dir():
            return cand
    return None


def apply_env(env: dict, changes: dict) -> dict:
    for k, v in (changes or {}).items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    return env


def _gpu_report(tried: list) -> str:
    """A short, readable account of the GPU test, with what in this system could interfere."""
    first = next((t for t in tried if t.get("torch")), tried[0] if tried else {})
    sysinfo = {k: os.environ[k] for k in _ROCM_VARS if os.environ.get(k)}
    rocm = ""
    for f in ("/opt/rocm/.info/version", "/opt/rocm/.info/version-dev"):
        try:
            rocm = Path(f).read_text().strip(); break
        except OSError:
            pass
    lines = [f"PyTorch {first.get('torch')} (HIP {first.get('hip')}), built for: {', '.join(first.get('arches') or []) or '?'}.",
             "System: kernel " + (os.uname().release if hasattr(os, "uname") else "?") +
             (f", system ROCm {rocm}" if rocm else ", no system ROCm in /opt/rocm") +
             (f", inherited settings {sysinfo}" if sysinfo else ", no ROCm settings inherited") + "."]
    for t in tried:
        devs = ", ".join(f"{d.get('name')} ({d.get('arch')})" for d in t.get("devices") or []) or "no GPU"
        what = ", ".join(f"{k}={v}" for k, v in t["env"].items()) or "automatic"
        lines.append(f"• {what}{' (system settings removed)' if t.get('clean') else ''}: {devs} → "
                     f"{t.get('float32') or t.get('error')}")
    return "\n".join(lines)[:2500]


@__import__("oracle.perf", fromlist=["x"]).timed("song")
def generate(tags: str, lyrics: str, duration: float = 90, seed: int | None = None, progress=None,
             steps: int | None = None, quality: str = "") -> dict:
    """Render a song. lyrics may be '[instrumental]'. Returns music.compose-like info.
    Uses ACE-Step 1.5 in C++ (Vulkan/Metal, no PyTorch) wherever a build exists; the PyTorch engine is the
    fallback for computers without one (and, for one release, if the C++ engine can't be set up)."""
    from . import songcpp
    if songcpp.available() and os.environ.get("ORACLE_SONG_ENGINE", "").lower() != "torch":
        try:
            return songcpp.generate(tags, lyrics, duration, seed, progress, steps, quality=quality)
        except ImageError as err:
            # setting it up failed (not published yet, no network): the old engine may still work, except on
            # AMD Linux where it's the one that doesn't
            if not re.search(r"isn't published|couldn't reach|no build", str(err)) or \
                    (imagegen.gpu() or {}).get("vendor") == "amd" and sys.platform.startswith("linux"):
                raise
    return _generate_torch(tags, lyrics, duration, seed, progress, steps)


def engine_name() -> str:
    from . import songcpp
    if songcpp.available() and os.environ.get("ORACLE_SONG_ENGINE", "").lower() != "torch":
        return songcpp.CPP["name"]
    return engine()["name"]


def _generate_torch(tags: str, lyrics: str, duration: float = 90, seed: int | None = None, progress=None,
                    steps: int | None = None) -> dict:
    try:
        return _generate(tags, lyrics, duration, seed, progress, steps)
    except ImageError as err:
        if re.search(r"invalid device function|no kernel image|hipErrorNoBinaryForGpu|HIP error", str(err), re.I):
            setup._say(progress, "the graphics card settings didn't work: testing what does (one time)")
            cfg = gpu_setup(progress, force=True)
            try:
                return _generate(tags, lyrics, duration, seed, progress, steps)
            except ImageError as err2:  # say what the test found, so the next fix isn't a guess
                raise ImageError(f"{err2} || GPU test passed with {cfg.get('env') or 'default settings'} "
                                 f"({cfg.get('dtype')}): {json.dumps(cfg.get('report'))[:900]}")
        if not _BROKEN.search(str(err)):
            raise
        setup._say(progress, "the song engine's packages don't match: repairing them (one time)")
        repair(progress)
        return _generate(tags, lyrics, duration, seed, progress, steps)


def _generate(tags, lyrics, duration=90, seed=None, progress=None, steps=None) -> dict:
    py = ensure_packages(progress)
    from . import devices
    e = engine()
    imagegen.free_gpu_memory()
    seed = random.randint(1, 2**31 - 1) if seed is None else int(seed)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    work = music.music_dir() / f"work-{stamp}-{seed}"
    work.mkdir()
    (work / "worker.py").write_text(WORKER, encoding="utf-8")
    job = {"tags": tags, "lyrics": lyrics or "[instrumental]", "duration": max(10, min(float(duration), 240)),
           "seed": seed, "steps": int(steps or e["steps"]), "out": str(work),
           "gpu": None if devices.cpu("music") else imagegen.gpu()["vendor"],
           "vram_mb": imagegen.gpu().get("vram_mb", 0),
           "checkpoints": str(env_dir() / "checkpoints")}
    (work / "job.json").write_text(json.dumps(job), encoding="utf-8")
    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_DISABLE_TELEMETRY="1",
               HF_HOME=str(env_dir() / "hf"), TQDM_MININTERVAL="1", **devices.env("music"))
    if job["gpu"] == "amd":  # the right AMD GPU, and the nearest chip family ROCm has kernels for
        from .enhance import amd_env
        env.update(amd_env())
        saved = env_dir() / "gpu.json"  # settings a test showed really work here
        if saved.exists():
            try:
                cfg = json.loads(saved.read_text())
                apply_env(env, cfg.get("env") or {})
                job["dtype"] = cfg.get("dtype")
                (work / "job.json").write_text(json.dumps(job), encoding="utf-8")
            except Exception:
                pass
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    setup._say(progress, "starting the song engine")
    t0 = time.time()
    from . import jobs
    p = jobs.track(subprocess.Popen([str(py), str(work / "worker.py"), str(work / "job.json")], cwd=str(work), env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                    start_new_session=sys.platform != "win32", **kw))
    tail, phase = [], "composing"
    for raw in p.stdout:
        for line in raw.replace("\r", "\n").splitlines():
            line = line.strip()
            if not line:
                continue
            tail = (tail + [line])[-12:]
            if line.startswith("ORACLE "):
                phase = line[7:]
                if phase == "loading the song model" and not (env_dir() / "checkpoints").exists():
                    phase = "downloading the song model (several GB, first time only)"
                setup._say(progress, phase)
                continue
            m = re.search(r"(\d+)\s*/\s*(\d+)", line)
            if m and ("it/s" in line or "s/it" in line or "%|" in line):
                a, b = int(m.group(1)), int(m.group(2))
                if 0 < b < 100_000:
                    setup._say(progress, f"{phase}: {a * 100 // b}%")
    p.wait()
    if jobs.cancelled():
        shutil.rmtree(work, ignore_errors=True)
    jobs.check()
    if p.returncode != 0:
        hint = " ".join(tail[-4:])
        if re.search(r"invalid device function|no kernel image", hint, re.I):
            hint = ("PyTorch has no code for this graphics chip. You can set the chip family yourself with the "
                    "HSA_OVERRIDE_GFX_VERSION environment variable, or switch music to the processor in "
                    "Settings → Processing (slow). " + hint)
        if re.search(r"out of memory|CUDA error|cudaMalloc", hint, re.I):
            hint = "the GPU ran out of memory; try a shorter song or close other GPU apps. " + hint
        shutil.rmtree(work, ignore_errors=True)
        raise ImageError(f"the song engine failed: {hint[:600]}")
    wavs = sorted([f for f in work.rglob("*") if f.suffix.lower() in (".wav", ".flac", ".mp3")],
                  key=lambda f: f.stat().st_mtime)
    if not wavs:
        shutil.rmtree(work, ignore_errors=True)
        raise ImageError("the song engine finished but produced no audio")
    slug = re.sub(r"[^a-z0-9]+", "-", tags.lower()).strip("-")[:40] or "song"
    base = music.music_dir() / f"{slug}-{stamp}"
    wav = base.with_suffix(".wav")
    from .videogen import ffmpeg
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", str(wavs[-1]), "-ar", str(music.RATE), "-ac", "2",
                    "-c:a", "pcm_s16le", str(wav)], check=True, **kw)
    setup._say(progress, "mixing: levelling and encoding the MP3")
    music.to_mp3(wav, base.with_suffix(".mp3"))
    shutil.rmtree(work, ignore_errors=True)
    with __import__("wave").open(str(wav), "rb") as w:
        dur = w.getnframes() / w.getframerate()
    return {"base": base.name, "duration": round(dur, 1), "render_seconds": round(time.time() - t0, 1),
            "peaks": music.peaks(wav), "seed": seed}
