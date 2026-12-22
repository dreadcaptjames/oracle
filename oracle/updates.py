"""Keeping ORACLE and its models up to date.

What is checked (Settings → Updates; each can be automatic, ask first, or off):

  app      a newer ORACLE release on GitHub. Downloaded in the background, installed when you
           close ORACLE (or straight away with "Restart now"). Windows: the installer runs
           silently. CachyOS/Arch: pacman installs the package after your password prompt.
           macOS: the app bundle is replaced. Running from source: you're told, nothing more.
  models   newer builds of the language models you have (Ollama only downloads what changed)
           and of the image/video engine. A new engine is installed beside the old one, must
           pass a self-test before it's switched in, and the old one is kept for Roll back.
  own      new versions of image models you added from Civitai. Always asks first: a new
           checkpoint changes your pictures and is often several GB.

"Only when idle" waits until ORACLE has no job running and the graphics card is quiet (so
updates don't slow a game or a stream). Nothing ever interrupts a running job.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import setup

REPO = os.environ.get("ORACLE_UPDATE_REPO", "dreadcaptjames/oracle")
API = "https://api.github.com/repos/"
OLLAMA_REGISTRY = "https://registry.ollama.ai/v2/"
CHECK_EVERY = 6 * 3600
DEFAULTS = {"app": "auto", "models": "auto", "own": "ask", "idle_only": True}
MODES = ("auto", "ask", "off")
_lock = threading.Lock()


class UpdateError(Exception):
    pass


# ---------------------------------------------------------------- state

def _dir() -> Path:
    d = setup.data_dir() / "updates"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _state() -> dict:
    try:
        return json.loads((_dir() / "state.json").read_text())
    except Exception:
        return {}


def _save(st: dict):
    tmp = _dir() / "state.json.tmp"
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(_dir() / "state.json")


def settings() -> dict:
    s = dict(DEFAULTS)
    s.update({k: v for k, v in (_state().get("settings") or {}).items() if k in DEFAULTS})
    return s


def set_settings(new: dict) -> dict:
    st = _state()
    cur = settings()
    for k in ("app", "models", "own"):
        if new.get(k) in MODES:
            cur[k] = new[k]
    if "idle_only" in new:
        cur["idle_only"] = bool(new["idle_only"])
    st["settings"] = cur
    _save(st)
    return cur


def log(msg: str):
    st = _state()
    st["log"] = ([{"t": time.time(), "msg": msg}] + (st.get("log") or []))[:60]
    _save(st)


def version() -> str:
    from . import __version__
    return __version__


def parse_version(v: str) -> tuple:
    nums = re.findall(r"\d+", str(v).split("-")[0].split("+")[0])
    return tuple(int(n) for n in nums[:4]) if nums else (0,)


def github_token() -> str:
    """Read-only GitHub token for a private repository's releases (Settings → Updates)."""
    env = os.environ.get("ORACLE_GITHUB_TOKEN")
    if env:
        return env
    from .imagemodels import _secrets_path
    try:
        return json.loads(_secrets_path().read_text()).get("github", "")
    except Exception:
        return ""


def set_github_token(token: str):
    from .imagemodels import _secrets_path
    p = _secrets_path()
    try:
        data = json.loads(p.read_text())
    except Exception:
        data = {}
    data["github"] = token.strip()[:300]
    p.write_text(json.dumps(data))
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass


def _get_json(url: str, headers: dict | None = None, timeout: int = 20):
    h = {"User-Agent": "oracle-engine", "Accept": "application/json"}
    if url.startswith(API) and github_token():
        h["Authorization"] = f"Bearer {github_token()}"
    h.update(headers or {})
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout) as r:
        return json.loads(r.read())


# ---------------------------------------------------------------- what kind of install is this?

def install_kind() -> str:
    """windows-installer | windows-portable | pacman | macos | source"""
    if not getattr(sys, "frozen", False):
        return "source"
    exe = Path(sys.executable)
    if sys.platform == "win32":
        return "windows-installer" if any(exe.parent.glob("unins*.exe")) else "windows-portable"
    if sys.platform == "darwin":
        return "macos"
    return "pacman" if str(exe).startswith("/opt/oracle/") else "source"


def _asset_for(kind: str, assets: list) -> dict | None:
    want = {"windows-installer": r"^ORACLE-Setup\.exe$", "windows-portable": r"^ORACLE-Windows-portable\.zip$",
            "macos": r"^ORACLE-macOS\.zip$", "pacman": r"^oracle-engine-.*x86_64\.pkg\.tar\.zst$"}.get(kind)
    return next((a for a in assets if want and re.search(want, a.get("name", ""))), None)


# ---------------------------------------------------------------- checks

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def asset_download_url(asset: dict) -> str:
    """Where to download a release file. Public repository: its normal link. Private: ask the API with the
    token, which answers with a short-lived signed link (fetched without the token)."""
    tok = github_token()
    if not tok or not asset.get("api_url"):
        return asset["url"]
    req = urllib.request.Request(asset["api_url"], headers={"User-Agent": "oracle-engine",
                                                            "Accept": "application/octet-stream",
                                                            "Authorization": f"Bearer {tok}"})
    try:
        urllib.request.build_opener(_NoRedirect).open(req, timeout=30)
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
            return e.headers["Location"]
        raise
    return asset["url"]


def check_app() -> dict | None:
    try:
        rel = _get_json(f"{API}{REPO}/releases/latest", {"Accept": "application/vnd.github+json"})
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):
            raise UpdateError("ORACLE's releases aren't public, so updates need a GitHub access token: add one "
                              "under Updates (or make the repository public)" if not github_token() else
                              "GitHub refused the access token: check that it's valid and can read this repository")
        raise
    latest, cur = rel.get("tag_name", ""), version()
    if parse_version(latest) <= parse_version(cur):
        return None
    kind = install_kind()
    a = _asset_for(kind, rel.get("assets", []))
    item = {"kind": "app", "id": "app", "name": f"ORACLE {latest}", "current": cur, "latest": latest,
            "notes": (rel.get("body") or "")[:3000], "url": rel.get("html_url"), "install": kind,
            "asset": a and {"name": a["name"], "url": a["browser_download_url"], "api_url": a.get("url"),
                            "size": a.get("size")},
            "can_install": bool(a) and kind not in ("source", "windows-portable")}
    p = _patch_for(rel, latest)
    if p:
        item.update(patch=p, can_install=True)
    return item


def _patch_for(rel: dict, latest: str) -> dict | None:
    """The release's patch, if it fits this app build (then it's used instead of the full installer)."""
    from . import patching
    if install_kind() == "source":
        return None
    assets = rel.get("assets", [])
    man_a = next((x for x in assets if x.get("name") == patching.MANIFEST_NAME), None)
    zip_a = next((x for x in assets if x.get("name") == patching.ZIP_NAME), None)
    if not (man_a and zip_a):
        return None
    try:
        man = _get_json(asset_download_url({"url": man_a["browser_download_url"], "api_url": man_a.get("url")}),
                        {"Accept": "application/octet-stream"})
    except Exception:
        return None
    if patching.fits(man) and str(man.get("version")).lstrip("v") == latest.lstrip("v"):
        return {"manifest": man, "asset": {"name": zip_a["name"], "url": zip_a["browser_download_url"],
                                           "api_url": zip_a.get("url"), "size": zip_a.get("size")}}
    return None


def _registry_digest(model: str) -> str | None:
    name, _, tag = model.partition(":")
    path = name if "/" in name else f"library/{name}"
    req = urllib.request.Request(f"{OLLAMA_REGISTRY}{path}/manifests/{tag or 'latest'}", headers={
        "User-Agent": "oracle-engine", "Accept": "application/vnd.docker.distribution.manifest.v2+json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return hashlib.sha256(r.read()).hexdigest()


def _local_models() -> list:
    try:
        data = _get_json(setup.host() + "/api/tags", timeout=5)
        return [{"name": m["name"], "digest": str(m.get("digest", "")).replace("sha256:", "")}
                for m in data.get("models", [])]
    except Exception:
        return []


def check_models() -> list:
    out, st = [], _state()
    seen = st.get("registry_seen") or {}
    for m in _local_models():
        try:
            remote = _registry_digest(m["name"])
        except Exception:
            continue
        if remote and remote != m["digest"] and remote != seen.get(m["name"]):
            out.append({"kind": "model", "id": f"llm:{m['name']}", "name": m["name"], "detail": "newer build available"})
    return out


def check_engine() -> dict | None:
    from . import imagegen
    if not imagegen.find_binary():
        return None  # not installed yet: it downloads the newest when first needed
    rel = imagegen.latest_runtime_release()
    cur, latest = imagegen.runtime_tag(), rel.get("tag_name")
    if latest and latest != cur:
        return {"kind": "model", "id": "engine:image", "name": "Image & video engine (stable-diffusion.cpp)",
                "current": cur or "unknown", "latest": latest}
    return None


def _civitai_latest(entry: dict) -> dict | None:
    from . import imagemodels
    src = str(entry.get("source") or "")
    if "civitai" not in src:
        return None
    token = imagemodels.civitai_token()
    m = re.search(r"/models/(\d+)", urllib.parse.urlparse(src).path)
    mid = m.group(1) if m else None
    if not mid:
        vid = (re.search(r"modelVersionId=(\d+)", src) or re.search(r"/api/download/models/(\d+)", src))
        if not vid:
            return None
        mid = str(imagemodels._api(f"{imagemodels.CIVITAI_API}/model-versions/{vid.group(1)}", token).get("modelId", ""))
    if not mid:
        return None
    mod = imagemodels._api(f"{imagemodels.CIVITAI_API}/models/{mid}", token)
    ver = (mod.get("modelVersions") or [None])[0]
    if not ver:
        return None
    files = [f for f in ver.get("files", []) if str(f.get("name", "")).endswith(".safetensors")]
    f = next((x for x in files if x.get("primary")), files[0] if files else None)
    if not f:
        return None
    if re.sub(r"[^\w.\-]+", "_", f["name"]) == entry.get("file"):
        return None
    return {"version": ver.get("name", ""), "url": f"https://civitai.com/models/{mid}?modelVersionId={ver.get('id')}",
            "size_mb": round((f.get("sizeKB") or 0) / 1024)}


def check_own() -> list:
    from . import imagemodels
    out = []
    reg = imagemodels._load()
    for kind in ("models", "loras"):
        for e in reg.get(kind, {}).values():
            try:
                new = _civitai_latest(e)
            except Exception:
                continue
            if new:
                out.append({"kind": "own", "id": f"own:{kind}:{e['id']}", "name": e["name"],
                            "detail": f"new version: {new['version']}" + (f" ({new['size_mb']} MB)" if new["size_mb"] else ""),
                            "url": new["url"], "group": kind})
    return out


def _patch_status() -> dict:
    try:
        from . import patching
        return patching.status()
    except Exception:
        return {}


def check_all(progress=None) -> dict:
    """Look for every kind of update that isn't turned off. Never raises."""
    s = settings()
    found, errors = [], []
    jobs_ = []
    if s["app"] != "off":
        jobs_.append(("ORACLE", lambda: [x for x in [check_app()] if x]))
    if s["models"] != "off":
        jobs_ += [("language models", check_models), ("image engine", lambda: [x for x in [check_engine()] if x])]
    if s["own"] != "off":
        jobs_.append(("your image models", check_own))
    for label, fn in jobs_:
        setup._say(progress, f"checking {label}")
        try:
            found += fn()
        except Exception as e:
            errors.append(f"{label}: {e}")
    st = _state()
    st.update(available=found, last_check=time.time(), errors=errors)
    _save(st)
    return status()


def status() -> dict:
    st = _state()
    return {"version": version(), "install": install_kind(), "settings": settings(),
            "available": st.get("available") or [], "last_check": st.get("last_check"),
            "errors": st.get("errors") or [], "log": (st.get("log") or [])[:20], "staged": st.get("staged"),
            "github_token": bool(github_token()), "patch": _patch_status(),
            "can_roll_back": {"engine": _engine_prev().exists(),
                              "app": bool(st.get("previous_version")) or bool(_patch_status().get("running"))},
            "busy": _lock.locked()}


# ---------------------------------------------------------------- applying

def apply(item_id: str, progress=None) -> str:
    """Install one available update. Returns a short note for the log."""
    st = _state()
    item = next((x for x in st.get("available") or [] if x["id"] == item_id), None)
    if not item:
        raise UpdateError("that update is no longer available; check again")
    with _lock:
        if item["kind"] == "app":
            note = stage_app(item, progress)
        elif item_id == "engine:image":
            note = update_engine(progress)
        elif item_id.startswith("llm:"):
            name = item_id[4:]
            setup.pull_model(name, progress)
            try:
                seen = st.get("registry_seen") or {}
                seen[name] = _registry_digest(name)
                cur = _state()
                cur["registry_seen"] = seen
                _save(cur)
            except Exception:
                pass
            note = f"Updated the language model {name}"
        elif item_id.startswith("own:"):
            note = update_own(item, progress)
        else:
            raise UpdateError("unknown update")
    st = _state()
    st["available"] = [x for x in st.get("available") or [] if x["id"] != item_id]
    _save(st)
    log(note)
    return note


def update_own(item: dict, progress=None) -> str:
    from . import imagemodels
    group, old_id = item["group"], item["id"].split(":", 2)[2]
    reg = imagemodels._load()
    old = reg[group].get(old_id)
    new = imagemodels.add_from_url(item["url"], progress)
    if old:
        if group == "models":
            imagemodels.set_preset(new["id"], old.get("preset", new.get("preset")))
            if imagemodels._load().get("default") == old_id:
                imagemodels.set_default(new["id"])
        if new.get("file") != old.get("file"):
            imagemodels.remove(old_id, "lora" if group == "loras" else "model")
    return f"Updated {item['name']} to {item.get('detail', 'the newest version').replace('new version: ', '')}"


def _engine_prev() -> Path:
    from . import imagegen
    return imagegen.root() / "runtime-previous"


def engine_self_test(binary: Path) -> bool:
    from . import imagegen
    imagegen._HELP_CACHE.pop(str(binary), None)
    helptext = imagegen._supported(binary)
    return all(f in helptext for f in ("--steps", "--cfg-scale", "--prompt")) or (
        "-p" in helptext and "--steps" in helptext)


def update_engine(progress=None) -> str:
    """Install the newest engine beside the old one; switch only if it passes a self-test."""
    from . import imagegen
    rel = imagegen.latest_runtime_release()
    root = imagegen.root()
    new, cur, prev = root / "runtime-new", root / "runtime", _engine_prev()
    old_tag = imagegen.runtime_tag()
    b = imagegen.install_runtime(rel, new, progress)
    setup._say(progress, "testing the new image engine")
    if not engine_self_test(b):
        shutil.rmtree(new, ignore_errors=True)
        raise UpdateError(f"the new engine ({rel.get('tag_name')}) failed its self-test; kept {old_tag}")
    shutil.rmtree(prev, ignore_errors=True)
    if cur.exists():
        cur.rename(prev)
    new.rename(cur)
    imagegen._HELP_CACHE.clear()
    return f"Image engine updated {old_tag or ''} → {rel.get('tag_name')}".replace("  ", " ")


def roll_back_engine() -> str:
    from . import imagegen
    root, prev = imagegen.root(), _engine_prev()
    if not prev.exists():
        raise UpdateError("there's no earlier engine to go back to")
    cur, tmp = root / "runtime", root / "runtime-swap"
    shutil.rmtree(tmp, ignore_errors=True)
    if cur.exists():
        cur.rename(tmp)
    prev.rename(cur)
    if tmp.exists():
        tmp.rename(prev)
    imagegen._HELP_CACHE.clear()
    note = f"Rolled the image engine back to {imagegen.runtime_tag() or 'the earlier version'}"
    log(note)
    return note


# ---------------------------------------------------------------- the app itself

def stage_app(item: dict, progress=None) -> str:
    if item.get("patch"):
        return stage_patch(item, progress)
    if not item.get("can_install"):
        if item.get("install") == "windows-portable":
            raise UpdateError("this is the portable copy: download the new zip from the release page")
        raise UpdateError("ORACLE is running from source: update it with git pull / pip install")
    from .imagegen import download
    a = item["asset"]
    dest = _dir() / a["name"]
    for old in _dir().glob("*"):
        if old.is_file() and old.name not in ("state.json",) and old != dest and not old.name.endswith(".part"):
            old.unlink(missing_ok=True)
    download(asset_download_url(a), dest, progress, f"downloading {item['name']}")
    if a.get("size") and dest.stat().st_size != a["size"]:
        dest.unlink(missing_ok=True)
        raise UpdateError("the download was incomplete; it will be tried again")
    st = _state()
    st["staged"] = {"version": item["latest"], "file": str(dest), "install": item["install"]}
    _save(st)
    return f"Downloaded {item['name']}; it installs when you close ORACLE"


def stage_patch(item: dict, progress=None) -> str:
    """Download and unpack a patch. It's used from the next start: no installer runs."""
    from . import patching
    from .imagegen import download
    p = item["patch"]
    dest = _dir() / patching.ZIP_NAME
    download(asset_download_url(p["asset"]), dest, progress, f"downloading the {item['name']} patch")
    try:
        patching.install(dest, p["manifest"])
    except patching.PatchError as e:
        dest.unlink(missing_ok=True)
        raise UpdateError(str(e))
    st = _state()
    st["staged"] = {"version": item["latest"], "patch": True}
    _save(st)
    return f"Downloaded the {item['name']} patch; it's used from the next start (restart takes seconds)"


def install_staged(relaunch: bool = False) -> bool:
    """Hand the staged update to the platform's installer. Returns True if it was started
    (ORACLE should then exit). Called when the window closes, or by "Restart now"."""
    st = _state()
    staged = st.get("staged")
    if not staged or not (staged.get("patch") or Path(staged.get("file") or "").is_file()):
        return False
    if staged.get("patch"):  # already unpacked: a new start uses it
        st["staged"] = None
        _save(st)
        log(f"Using the ORACLE {staged['version']} patch from this start")
        if relaunch:
            from . import patching
            patching.relaunch()
        return relaunch
    f, kind = Path(staged["file"]), staged["install"]
    exe = Path(sys.executable)
    st["staged"] = None
    st["previous_version"] = version()
    _save(st)
    log(f"Installing ORACLE {staged['version']} (from {version()})")
    try:
        if kind == "windows-installer":
            script = _dir() / "install.cmd"
            lines = ["@echo off", "ping -n 3 127.0.0.1 >nul",
                     f'"{f}" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CLOSEAPPLICATIONS /DIR="{exe.parent}"']
            if relaunch:
                lines.append(f'start "" "{exe}"')
            script.write_text("\r\n".join(lines) + "\r\n")
            subprocess.Popen(["cmd", "/c", str(script)], creationflags=0x08000000 | 0x00000008, close_fds=True)
            return True
        if kind == "pacman":
            cmd = (f"sleep 1; pkexec pacman -U --noconfirm '{f}'" + ("; setsid /opt/oracle/oracle >/dev/null 2>&1 &"
                                                                    if relaunch else ""))
            subprocess.Popen(["sh", "-c", cmd], start_new_session=True)
            return True
        if kind == "macos":
            app = exe.parents[2]  # …/ORACLE.app/Contents/MacOS/ORACLE
            new_dir = _dir() / "unpacked"
            cmd = (f"sleep 2; rm -rf '{new_dir}'; mkdir -p '{new_dir}' && ditto -x -k '{f}' '{new_dir}' && "
                   f"rm -rf '{app}' && mv '{new_dir}/ORACLE.app' '{app}'" + (f" && open '{app}'" if relaunch else ""))
            subprocess.Popen(["sh", "-c", cmd], start_new_session=True)
            return True
    except Exception as e:
        log(f"Couldn't start the installer: {e}")
        st = _state()
        st["staged"] = staged
        _save(st)
    return False


def roll_back_app(progress=None) -> str:
    """Running on a patch: turn it off (the built-in version is used from the next start). Otherwise
    download and stage the previous release (installs on close, like an update)."""
    from . import patching
    if patching.running():
        patching.turn_off()
        note = f"Turned off the {patching.running()} patch; ORACLE {patching.built_version()} is used from the next start"
        log(note)
        return note
    st = _state()
    prev = st.get("previous_version")
    if not prev:
        raise UpdateError("there's no earlier version recorded")
    rel = _get_json(f"{API}{REPO}/releases/tags/v{prev.lstrip('v')}", {"Accept": "application/vnd.github+json"})
    kind = install_kind()
    a = _asset_for(kind, rel.get("assets", []))
    item = {"name": f"ORACLE {rel.get('tag_name')}", "latest": rel.get("tag_name"), "install": kind,
            "asset": a and {"name": a["name"], "url": a["browser_download_url"], "api_url": a.get("url"),
                            "size": a.get("size")},
            "can_install": bool(a) and kind not in ("source", "windows-portable")}
    note = stage_app(item, progress).replace("Downloaded", "Rolling back to")
    log(note)
    return note


# ---------------------------------------------------------------- automatic updates

def gpu_busy() -> int:
    """Rough graphics-card load in percent (0 if unknown)."""
    try:
        if shutil.which("nvidia-smi"):
            kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5, **kw).stdout
            return max(int(x) for x in out.split() if x.strip().isdigit())
        for p in Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"):
            return int(p.read_text().strip())
    except Exception:
        pass
    return 0


def idle(busy_check=None) -> bool:
    from . import jobs
    if jobs.any_active() or (busy_check and busy_check()):
        return False
    return gpu_busy() < 30


def run_automatic(busy_check=None, progress=None) -> list:
    """Install what's set to automatic (respecting 'only when idle'). Returns notes."""
    s = settings()
    notes = []
    for item in list(_state().get("available") or []):
        mode = s["app"] if item["kind"] == "app" else s["models"] if item["kind"] == "model" else "ask"
        if mode != "auto":
            continue
        if item["kind"] == "app" and (_state().get("staged") or not item.get("can_install")):
            continue
        if s["idle_only"] and not idle(busy_check):
            break
        try:
            notes.append(apply(item["id"], progress))
        except Exception as e:
            log(f"{item['name']}: update failed ({e})")
    return notes


def start_background(busy_check=None):
    """Check shortly after start, then every few hours; install automatic updates when allowed."""
    if os.environ.get("ORACLE_NO_UPDATES") or os.environ.get("ORACLE_NO_AUTO_SETUP"):
        return

    def loop():
        time.sleep(90)
        while True:
            try:
                if time.time() - (_state().get("last_check") or 0) > CHECK_EVERY - 60:
                    check_all()
                run_automatic(busy_check)
            except Exception as e:
                try:
                    log(f"Update check failed: {e}")
                except Exception:
                    pass
            time.sleep(15 * 60)
    threading.Thread(target=loop, daemon=True, name="oracle-updates").start()
