"""Fetch whatever ORACLE is missing, automatically.

- Python packages (sympy, pywebview, a Linux GUI backend) when running from source
- The Ollama runtime: a portable copy is downloaded into ORACLE's own data folder
  (no installer, no admin rights) if Ollama isn't already on the machine
- The Ollama server: started in the background if it isn't running
- A reasoning model sized to the machine's memory, pulled with progress

Every step reports progress through a callback so the CLI, browser page and
desktop window can show it. Set ORACLE_NO_AUTO_SETUP=1 to disable all of this.
"""
from __future__ import annotations

import atexit
import importlib
import signal
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

RELEASES = "https://github.com/ollama/ollama/releases/latest/download/"
_lock = threading.Lock()
_started: list = []  # Ollama processes we launched (stopped on exit)


def enabled() -> bool:
    return os.environ.get("ORACLE_NO_AUTO_SETUP", "").lower() not in ("1", "true", "yes")


def data_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "ORACLE"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "ORACLE"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "oracle"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _say(progress, msg):
    from . import jobs
    jobs.check()  # every progress message is a chance to stop
    if progress:
        progress(msg)


def _human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024


# ----------------------------------------------------------------- python packages

def ensure_packages(packages: dict, progress=None) -> bool:
    """packages: {import_name: pip_spec}. Installs any that are missing. Returns success."""
    missing = [spec for mod, spec in packages.items() if not _importable(mod)]
    if not missing:
        return True
    if getattr(sys, "frozen", False) or not enabled():
        return False
    _say(progress, f"installing {', '.join(missing)}")
    cmd = [sys.executable, "-m", "pip", "install", "--quiet", *missing]
    if sys.prefix == sys.base_prefix and not os.access(sys.prefix, os.W_OK):
        cmd.insert(4, "--user")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 and "externally-managed" in (r.stderr or ""):
        r = subprocess.run(cmd + ["--break-system-packages"], capture_output=True, text=True)
    importlib.invalidate_caches()
    if r.returncode != 0:
        _say(progress, "could not install " + ", ".join(missing) + ": " + (r.stderr or "").strip()[-300:])
        return False
    return all(_importable(m) for m in packages)


def _importable(mod):
    try:
        importlib.import_module(mod)
        return True
    except Exception:
        return False


# ------------------------------------------------------------------------- ollama

def _arch():
    m = platform.machine().lower()
    return "arm64" if m in ("arm64", "aarch64") else "amd64"


def _portable_root() -> Path:
    return data_dir() / "ollama"


def _portable_binary() -> Path:
    root = _portable_root()
    if sys.platform == "darwin":
        return root / "Ollama.app" / "Contents" / "Resources" / "ollama"
    if sys.platform == "win32":
        return root / "ollama.exe"
    return root / "bin" / "ollama"


def find_ollama() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    candidates = [_portable_binary()]
    if sys.platform == "darwin":
        candidates += [Path("/Applications/Ollama.app/Contents/Resources/ollama"),
                       Path.home() / "Applications/Ollama.app/Contents/Resources/ollama",
                       Path("/usr/local/bin/ollama"), Path("/opt/homebrew/bin/ollama")]
    elif sys.platform == "win32":
        la = Path(os.environ.get("LOCALAPPDATA", ""))
        candidates += [la / "Programs" / "Ollama" / "ollama.exe"]
    else:
        candidates += [Path("/usr/local/bin/ollama"), Path("/usr/bin/ollama")]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    return None


def download(url: str, dest: Path, progress=None, label="download"):
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "oracle-engine"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, last = 0, 0.0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk); done += len(chunk)
            if time.time() - last > 0.5:
                last = time.time()
                pct = f" ({done * 100 // total}%)" if total else ""
                _say(progress, f"{label}: {_human(done)}{' of ' + _human(total) if total else ''}{pct}")
    tmp.replace(dest)


def _fetch_ollama_archive(name: str, progress, label) -> Path:
    """Download an Ollama release archive (.tgz, or the newer .tar.zst) and return its path."""
    base = os.environ.get("ORACLE_OLLAMA_URL")
    if base:  # tests / mirrors: a full URL to the main archive
        url = base if name.startswith(("ollama-linux-amd64.", "Ollama-", "ollama-windows")) else \
            base.rsplit("/", 1)[0] + "/" + name
        dest = data_dir() / url.rsplit("/", 1)[-1]
        download(url, dest, progress, label)
        return dest
    last = None
    for ext in ((".tgz", ".tar.zst") if name.endswith(".tgz") else ("",)):
        candidate = name[:-4] + ext if ext else name
        try:
            dest = data_dir() / candidate
            download(RELEASES + candidate, dest, progress, label)
            return dest
        except urllib.error.HTTPError as e:
            last = e
            if e.code != 404:
                raise
    raise last


def _unpack(archive: Path, root: Path):
    n = archive.name
    if n.endswith(".tar.zst"):
        try:
            with tarfile.open(archive, "r:zst") as t:  # Python 3.14+
                t.extractall(root, filter="data")
        except (tarfile.CompressionError, tarfile.ReadError, ValueError):
            subprocess.run(["tar", "--zstd", "-xf", str(archive), "-C", str(root)], check=True)
    elif n.endswith((".tgz", ".tar.gz")):
        with tarfile.open(archive) as t:
            t.extractall(root, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(root)
    elif sys.platform == "darwin" and shutil.which("ditto"):
        subprocess.run(["ditto", "-x", "-k", str(archive), str(root)], check=True)  # keeps app symlinks
    else:
        with zipfile.ZipFile(archive) as z:
            z.extractall(root)
    archive.unlink(missing_ok=True)


def install_ollama(progress=None) -> str:
    """Download a portable Ollama into ORACLE's data folder. Returns the binary path.
    On Linux with an AMD GPU the ROCm add-on is unpacked alongside, so models run on the GPU."""
    root = _portable_root()
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    if sys.platform == "darwin":
        asset = "Ollama-darwin.zip"
    elif sys.platform == "win32":
        asset = f"ollama-windows-{_arch()}.zip"
    else:
        asset = f"ollama-linux-{_arch()}.tgz"
    _say(progress, "fetching the reasoning runtime (Ollama)")
    _unpack(_fetch_ollama_archive(asset, progress, "downloading the reasoning runtime"), root)
    if sys.platform.startswith("linux") and _arch() == "amd64":
        from .imagegen import amd_gpu
        if amd_gpu():
            _say(progress, "fetching GPU support for your AMD card (ROCm)")
            _unpack(_fetch_ollama_archive("ollama-linux-amd64-rocm.tgz", progress,
                                          "downloading AMD GPU support for the reasoning runtime"), root)
    binary = _portable_binary()
    if not binary.is_file():
        raise RuntimeError(f"Ollama archive did not contain {binary.name}")
    if sys.platform != "win32":
        binary.chmod(0o755)
    return str(binary)


def host() -> str:
    return os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")


def running() -> bool:
    try:
        urllib.request.urlopen(host() + "/api/tags", timeout=2).read()
        return True
    except Exception:
        return False


def start_ollama(binary: str, progress=None, wait=45) -> bool:
    _say(progress, "waking the reasoning runtime")
    kw = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "stdin": subprocess.DEVNULL}
    if sys.platform == "win32":
        kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
    else:
        kw["start_new_session"] = True
    env = dict(os.environ)
    env.setdefault("OLLAMA_HOST", host().replace("http://", ""))
    # long contexts (up to 128k tokens): flash attention and an 8-bit cache halve the memory they need
    env.setdefault("OLLAMA_FLASH_ATTENTION", "1")
    env.setdefault("OLLAMA_KV_CACHE_TYPE", "q8_0")
    try:  # language models moved to another drive (Settings -> Storage)
        from .storage import _cfg
        if _cfg().get("ollama"):
            env.setdefault("OLLAMA_MODELS", _cfg()["ollama"])
    except Exception:
        pass
    _started.append(subprocess.Popen([binary, "serve"], env=env, **kw))
    end = time.time() + wait
    while time.time() < end:
        if running():
            return True
        time.sleep(0.5)
    return False


def install_exit_handlers():
    """Call from the main thread of a long-running ORACLE (window, server, interactive
    session): the Ollama it started is stopped when it exits, however it exits.
    One-shot terminal questions skip this so the model stays loaded between them."""
    atexit.register(stop_started)
    for name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, lambda *a: (stop_started(), os._exit(0)))
            except ValueError:
                pass


def stop_started():
    for p in _started:
        try:
            p.terminate()
        except Exception:
            pass
    _started.clear()


def models() -> list:
    try:
        data = json.loads(urllib.request.urlopen(host() + "/api/tags", timeout=5).read())
        return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def has_model(name: str) -> bool:
    want = name if ":" in name else name + ":latest"
    return any(m == want or m == name for m in models())


def total_ram_gb() -> float:
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong), ("c", ctypes.c_ulonglong),
                            ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong), ("f", ctypes.c_ulonglong)]
            m = MS(); m.l = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.total / 2**30
        if sys.platform == "darwin":
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 2**30
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except Exception:
        return 8.0


def recommended_model() -> str:
    """Largest sensible default for this machine's memory."""
    ram = total_ram_gb()
    if ram >= 12:
        return "qwen3.5:9b"
    return "qwen3.5:4b"


# If this computer's Ollama is too old for a current model, fall back to the previous generation.
LEGACY = {"qwen3.5:27b": "qwen2.5:32b", "qwen3.5:9b": "llama3.1:8b", "qwen3.5:4b": "llama3.2:3b",
          "qwen3.5:2b": "qwen2.5:3b"}
_FALLBACK = {}


def effective(model):
    return _FALLBACK.get(model, model)


def recommended_vision_model() -> str:
    """Model that can look at pictures, sized to this machine's memory."""
    return effective("qwen3.5:9b" if total_ram_gb() >= 12 else "qwen3.5:4b")


def recommended_code_model() -> str:
    """The coding agent's model, sized to this machine. Qwen 3.5 rather than the older Qwen 2.5 Coder: it is a newer,
    stronger generation at both code and design, and it can SEE, so the agent can review screenshots of the pages it
    builds. The graphics card's memory first (the 27B on 24 GB cards), then system memory."""
    try:
        from .imagegen import gpu
        vram = gpu().get("vram_mb") or 0
    except Exception:
        vram = 0
    if vram >= 22000:
        return "qwen3.5:27b"
    if total_ram_gb() >= 12 or vram >= 8000:
        return "qwen3.5:9b"
    return "qwen3.5:4b"


def pull_model(name: str, progress=None):
    body = json.dumps({"model": name, "stream": True}).encode()
    req = urllib.request.Request(host() + "/api/pull", body, {"Content-Type": "application/json"})
    last = 0.0
    checked = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("error"):
                raise RuntimeError(ev["error"])
            total, done = ev.get("total"), ev.get("completed")
            if total and not checked.get(ev.get("digest")):
                checked[ev.get("digest")] = True
                from .storage import need_space, ollama_models_dir
                need_space(ollama_models_dir(), max(0, total - (done or 0)), f"the {name} language model")
            if total and done is not None:
                if time.time() - last > 0.5 or done == total:
                    last = time.time()
                    _say(progress, f"downloading the {name} mind: {_human(done)} of {_human(total)} "
                                   f"({done * 100 // total}%)")
            elif ev.get("status"):
                _say(progress, f"{name}: {ev['status']}")


# ------------------------------------------------------------------------ overall

def status(model: str | None = None) -> dict:
    model = effective(model or recommended_model())
    up = running()
    return {"enabled": enabled(), "installed": bool(find_ollama()) or up, "running": up,
            "model": model, "model_ready": up and has_model(model)}


def ensure_llm(model: str | None = None, progress=None) -> bool:
    """Make sure Ollama is installed, running and has `model`. Safe to call repeatedly."""
    model = model or recommended_model()
    with _lock:
        try:
            if not running():
                binary = find_ollama()
                if not binary:
                    if not enabled():
                        return False
                    binary = install_ollama(progress)
                if not start_ollama(binary, progress):
                    _say(progress, "the reasoning runtime did not start")
                    return False
            model = effective(model)
            if not has_model(model):
                if not enabled():
                    return False
                try:
                    pull_model(model, progress)
                except Exception as e:
                    if model not in LEGACY:
                        raise
                    old = LEGACY[model]
                    _say(progress, f"couldn't get {model} ({e}); using {old} instead. Updating Ollama brings the newer model")
                    _FALLBACK[model] = old
                    model = old
                    if not has_model(model):
                        pull_model(model, progress)
            _say(progress, f"{model} is ready")
            return True
        except Exception as e:
            _say(progress, f"setup failed: {e}")
            return False


def wake_if_installed():
    """Cheap: start an already-installed Ollama without downloading anything."""
    if not running():
        b = find_ollama()
        if b:
            threading.Thread(target=start_ollama, args=(b,), daemon=True).start()


def main(argv=None):
    """`oracle setup`: fetch everything now."""
    import argparse
    p = argparse.ArgumentParser(prog="oracle setup")
    p.add_argument("-m", "--model", help=f"model to install (default for this machine: {recommended_model()})")
    a = p.parse_args(argv)
    os.environ.pop("ORACLE_NO_AUTO_SETUP", None)

    def show(m):
        print(f"\r\033[K  ✧ {m}", end="", flush=True) if sys.stdout.isatty() else print(f"  ✧ {m}")
    ok = ensure_packages({"sympy": "sympy>=1.12"}, show)
    ok = ensure_llm(a.model or os.environ.get("ORACLE_MODEL"), show) and ok
    print("\n  ORACLE is fully awake." if ok else "\n  Setup did not finish; see the message above.")
    return 0 if ok else 1
