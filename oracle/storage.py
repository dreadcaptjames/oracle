"""Disk space: what ORACLE stores, how much room is left, and where the big files live.

Models are large (an image model ~7 GB, the photo editor 10-17 GB, video models 10-30 GB,
language models 2-20 GB each). ORACLE:

  * checks free space before every big download and explains what's needed instead of
    failing halfway with "No space left on device";
  * lists what's using space (Settings → Storage) and lets you remove models you don't use
    and unfinished downloads;
  * can move its big files (image/video models, the image engine, pictures, videos, music
    engine, and the language models it manages) to another folder or drive.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import urllib.request
from pathlib import Path

from . import setup

MARGIN = 1 * 2**30  # keep 1 GB free for the system
_move = {"busy": False, "msg": "", "error": None}


class StorageError(Exception):
    pass


def _cfg_path() -> Path:
    return setup.data_dir() / "storage.json"


def _cfg() -> dict:
    try:
        return json.loads(_cfg_path().read_text())
    except Exception:
        return {}


def big_dir() -> Path:
    """Where ORACLE keeps its big files (ORACLE's data folder unless moved)."""
    d = _cfg().get("big")
    if d and Path(d).is_dir():
        return Path(d)
    return setup.data_dir()


def ollama_models_dir() -> Path:
    env = os.environ.get("OLLAMA_MODELS")
    if env:
        return Path(env)
    moved = _cfg().get("ollama")
    if moved and Path(moved).is_dir():
        return Path(moved)
    return Path.home() / ".ollama" / "models"


def human(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:.1f} {u}" if u in ("GB", "TB") else f"{n:.0f} {u}"
        n /= 1024


def free_bytes(path: Path) -> int:
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    return shutil.disk_usage(p).free


def need_space(path: Path, needed: int, what: str):
    """Raise a clear error if `needed` bytes won't fit (keeping a safety margin)."""
    free = free_bytes(path)
    if needed + MARGIN > free:
        raise StorageError(
            f"not enough disk space for {what}: it needs {human(needed)}, and the drive holding "
            f"{_short(path)} has {human(free)} free. Free up space, or move ORACLE's big files to a larger drive "
            "in Settings → Storage, then try again (the download resumes where it stopped)")


def _short(p: Path) -> str:
    try:
        return "~/" + str(Path(p).relative_to(Path.home()))
    except ValueError:
        return str(p)


def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    total = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def usage() -> dict:
    from . import imagegen, music, projects
    img = imagegen.root()
    groups = [
        ("Image, video and editor models", img / "models"), ("Your LoRAs", img / "loras"),
        ("Image & video engine", img / "runtime"), ("Pictures", img / "out"), ("Videos", img / "video"),
        ("Music & song engine", music.music_dir()), ("Web projects", projects.projects_dir()),
        ("Attachments", setup.data_dir() / "uploads"), ("Fonts", setup.data_dir() / "fonts-cache"),
        ("Document search index", setup.data_dir() / "rag"),
    ]
    cats = [{"name": n, "path": str(p), "bytes": _size(p) if p.exists() else 0} for n, p in groups]
    files = []
    md = img / "models"
    if md.is_dir():
        for f in sorted(md.iterdir()):
            if f.is_file():
                files.append({"name": f.name, "bytes": f.stat().st_size, "partial": f.name.endswith(".part")})
    partial = [f for f in files if f["partial"]]
    llms = _ollama_models()
    out = {"categories": cats, "model_files": [f for f in files if not f["partial"]], "unfinished": partial,
           "language_models": llms, "big_dir": str(big_dir()), "data_dir": str(setup.data_dir()),
           "drives": _drives([img, ollama_models_dir()]), "moving": dict(_move)}
    out["language_models_bytes"] = sum(m["bytes"] for m in llms)
    return out


def _drives(paths) -> list:
    seen, out = set(), []
    for p in paths:
        q = Path(p)
        while not q.exists() and q.parent != q:
            q = q.parent
        try:
            u = shutil.disk_usage(q)
            dev = os.stat(q).st_dev
        except OSError:
            continue
        if dev in seen:
            continue
        seen.add(dev)
        out.append({"path": _short(q), "total": u.total, "free": u.free, "used": u.total - u.free})
    return out


def _ollama_models() -> list:
    try:
        data = json.loads(urllib.request.urlopen(setup.host() + "/api/tags", timeout=3).read())
        return [{"name": m["name"], "bytes": int(m.get("size") or 0)} for m in data.get("models", [])]
    except Exception:
        return []


def remove(kind: str, name: str):
    from . import imagegen
    if kind in ("model_file", "unfinished"):
        f = imagegen.root() / "models" / Path(name).name
        if not f.is_file():
            raise StorageError("that file is already gone")
        f.unlink()
        from . import imagemodels
        try:  # forget it if it was one of the user's own image models
            reg = imagemodels._load()
            for group in ("models", "loras"):
                for k, v in list(reg[group].items()):
                    if v.get("file") == f.name:
                        reg[group].pop(k)
            imagemodels._save(reg)
        except Exception:
            pass
        return
    if kind == "language_model":
        req = urllib.request.Request(setup.host() + "/api/delete", json.dumps({"model": name}).encode(),
                                     {"Content-Type": "application/json"}, method="DELETE")
        urllib.request.urlopen(req, timeout=30).read()
        return
    raise StorageError("unknown item")


def move_big_files(target: str, progress=None):
    """Move ORACLE's big files to `target` (another folder or drive), then use it from now on."""
    t = Path(os.path.expanduser(str(target).strip()))
    if not t.is_absolute():
        raise StorageError("give a full folder path, e.g. D:\\ORACLE or /mnt/storage/oracle")
    t.mkdir(parents=True, exist_ok=True)
    probe = t / ".oracle-write-test"
    try:
        probe.write_text("x")
        probe.unlink()
    except OSError:
        raise StorageError(f"ORACLE can't write to {t}")
    src_img = setup.data_dir() if not _cfg().get("big") else Path(_cfg()["big"])
    moves = [(src_img / "image", t / "image"), (setup.data_dir() / "music" / "song-engine", t / "song-engine")]
    manage_llm = bool(setup._started) or not setup.running()  # ORACLE runs the language-model runtime itself
    llm_src = ollama_models_dir()
    if manage_llm and llm_src.exists() and not os.environ.get("OLLAMA_MODELS"):
        moves.append((llm_src, t / "language-models"))
    needed = sum(_size(s) for s, d in moves if s.exists() and os.stat(s).st_dev != os.stat(t).st_dev)
    need_space(t, needed, "moving ORACLE's files")
    say = progress or (lambda m: None)
    if manage_llm:
        setup.stop_started()
    for s, d in moves:
        if not s.exists() or s.resolve() == d.resolve():
            continue
        say(f"moving {s.name} ({human(_size(s))})")
        d.parent.mkdir(parents=True, exist_ok=True)
        if d.exists():
            for item in s.iterdir():
                shutil.move(str(item), str(d / item.name))
            shutil.rmtree(s, ignore_errors=True)
        else:
            shutil.move(str(s), str(d))
    cfg = _cfg()
    cfg["big"] = str(t)
    if any(d.name == "language-models" for _, d in moves):
        cfg["ollama"] = str(t / "language-models")
    _cfg_path().write_text(json.dumps(cfg))
    say("done")


def start_move(target: str):
    if _move["busy"]:
        raise StorageError("a move is already running")
    _move.update(busy=True, msg="starting", error=None)

    def run():
        try:
            move_big_files(target, lambda m: _move.update(msg=m))
        except Exception as e:
            _move.update(error=str(e))
        finally:
            _move["busy"] = False
    threading.Thread(target=run, daemon=True).start()
