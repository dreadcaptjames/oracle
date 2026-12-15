"""ORACLE's own meta search engine: SearXNG, run privately on this computer.

SearXNG (free software, AGPL) asks several search engines at once (Google, Bing, Brave, DuckDuckGo,
Startpage, Qwant, Yahoo, Wikipedia), merges their results and ranks them by how many engines agree. When one
engine shows an "are you human?" check, SearXNG rests that engine and the others carry on, so search keeps
working and the quality is better than any single engine.

ORACLE manages it like the language-model runtime:
  * first use: downloads SearXNG's source (~10 MB) and installs its libraries in its own environment inside
    ORACLE's private Python (a minute or two, in the background; searches use DuckDuckGo meanwhile);
  * runs it on 127.0.0.1 only (nothing outside this computer can reach it), started on demand and stopped
    when ORACLE closes;
  * refreshes it every two weeks, because search engines change their pages and SearXNG keeps up with them.

Settings → Web search can turn it off, or point ORACLE at a SearXNG you already run elsewhere (its JSON
output must be enabled there).
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from . import setup

SOURCE = os.environ.get("ORACLE_SEARXNG_SOURCE", "https://codeload.github.com/searxng/searxng/zip/refs/heads/master")
PORT = int(os.environ.get("ORACLE_SEARXNG_PORT", "47779"))
ENGINES = ["google", "bing", "brave", "duckduckgo", "startpage", "qwant", "yahoo", "wikipedia"]
# picture searches use SearXNG's separate image engines; without these, image searches return nothing
IMAGE_ENGINES = ["bing images", "google images", "duckduckgo images", "brave.images", "qwant images",
                 "startpage images", "wikicommons.images"]
REFRESH_DAYS = 14
_state = {"status": "off", "error": None, "proc": None}
_lock = threading.Lock()


def home() -> Path:
    d = setup.data_dir() / "searxng"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cfg_path() -> Path:
    return setup.data_dir() / "metasearch.json"


def settings() -> dict:
    try:
        d = json.loads(_cfg_path().read_text())
    except Exception:
        d = {}
    return {"enabled": d.get("enabled", True), "url": str(d.get("url") or "").strip().rstrip("/")}


def set_settings(enabled=None, url=None) -> dict:
    d = settings()
    if enabled is not None:
        d["enabled"] = bool(enabled)
    if url is not None:
        url = str(url).strip().rstrip("/")
        if url and not url.startswith(("http://", "https://")):
            raise ValueError("give the full address, e.g. http://192.168.1.20:8888")
        d["url"] = url
    _cfg_path().write_text(json.dumps(d))
    if not d["enabled"]:
        stop()
    return status()


def settings_yml(secret: str) -> str:
    """SearXNG's configuration: local only, JSON output on, no rate limiter (only ORACLE uses it), our engines."""
    lines = ["use_default_settings:", "  engines:", f"    keep_only: [{', '.join(ENGINES + IMAGE_ENGINES + ['wikidata'])}]",
             "general:", '  instance_name: "ORACLE search"', "server:", f'  secret_key: "{secret}"',
             '  bind_address: "127.0.0.1"', f"  port: {PORT}", "  limiter: false", "  public_instance: false",
             "  image_proxy: false", "search:", "  formats: [html, json]", "  safe_search: 0", "valkey:",
             "  url: false", "engines:"]
    lines += [f"  - {{name: {e}, disabled: false}}" for e in ENGINES + IMAGE_ENGINES]
    return "\n".join(lines) + "\n"


def _src() -> Path:
    return home() / "src"


def _venv_python() -> Path | None:
    for c in (home() / "venv" / "bin" / "python3", home() / "venv" / "Scripts" / "python.exe"):
        if c.is_file():
            return c
    return None


def installed() -> bool:
    return _venv_python() is not None and (_src() / "searx" / "webapp.py").is_file()


def _stale() -> bool:
    try:
        return time.time() - json.loads((home() / "installed.json").read_text())["when"] > REFRESH_DAYS * 86400
    except Exception:
        return True


def install(progress=None):
    """Download SearXNG and install its libraries in a private environment (replacing an older copy)."""
    from . import songgen
    say = lambda m: setup._say(progress, m)  # noqa: E731
    base = songgen.ensure_python(progress)  # ORACLE's private Python
    say("search engine: downloading SearXNG")
    tmp = home() / "download.zip"
    req = urllib.request.Request(SOURCE, headers={"User-Agent": "oracle-engine"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    new = home() / "src-new"
    shutil.rmtree(new, ignore_errors=True)
    with zipfile.ZipFile(tmp) as z:
        top = z.namelist()[0].split("/")[0]
        z.extractall(home() / "unzip")
    tmp.unlink(missing_ok=True)
    shutil.move(str(home() / "unzip" / top), str(new))
    shutil.rmtree(home() / "unzip", ignore_errors=True)
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    venv = home() / "venv"
    if not _venv_python():
        say("search engine: creating its environment")
        subprocess.run([str(base), "-m", "venv", str(venv)], check=True, capture_output=True, timeout=300, **kw)
    py = _venv_python()
    say("search engine: installing its libraries (one time)")
    p = subprocess.run([str(py), "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "-q", "-r",
                        str(new / "requirements.txt")], capture_output=True, text=True, timeout=1800, **kw)
    if p.returncode != 0:
        shutil.rmtree(new, ignore_errors=True)
        raise RuntimeError("installing SearXNG's libraries failed: " + (p.stdout + p.stderr).strip()[-400:])
    stop()
    shutil.rmtree(_src(), ignore_errors=True)
    new.rename(_src())
    (home() / "installed.json").write_text(json.dumps({"when": time.time()}))


def _secret() -> str:
    f = home() / "secret"
    if not f.exists():
        f.write_text(secrets.token_hex(32))
        try:
            os.chmod(f, 0o600)
        except OSError:
            pass
    return f.read_text().strip()


def _up(url: str, timeout: float = 2) -> bool:
    try:
        urllib.request.urlopen(f"{url}/healthz", timeout=timeout).read()
        return True
    except Exception:
        try:
            urllib.request.urlopen(f"{url}/", timeout=timeout).read(100)
            return True
        except Exception:
            return False


def start(progress=None) -> bool:
    url = f"http://127.0.0.1:{PORT}"
    if _up(url, 1):
        return True
    cfg = home() / "settings.yml"
    cfg.write_text(settings_yml(_secret()))
    env = dict(os.environ, SEARXNG_SETTINGS_PATH=str(cfg), PYTHONPATH=str(_src()), PYTHONIOENCODING="utf-8")
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    log = open(home() / "searxng.log", "ab")
    proc = subprocess.Popen([str(_venv_python()), "-m", "searx.webapp"], cwd=str(_src()), env=env, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=sys.platform != "win32", **kw)
    _state["proc"] = proc
    setup._started.append(proc)  # stopped with the language-model runtime when ORACLE closes
    setup._say(progress, "search engine: starting")
    for _ in range(90):
        if proc.poll() is not None:
            tail = (home() / "searxng.log").read_text(errors="replace")[-400:]
            raise RuntimeError(f"SearXNG stopped while starting: {tail}")
        if _up(url, 1):
            return True
        time.sleep(1)
    raise RuntimeError("SearXNG didn't start within 90 seconds")


def stop():
    p = _state.get("proc")
    if p is not None and p.poll() is None:
        try:
            p.terminate()
        except Exception:
            pass
    _state["proc"] = None
    if _state["status"] == "ready":
        _state["status"] = "off"


def _bring_up():
    try:
        if not installed():
            _state["status"] = "installing"
            install()
        elif _stale():
            _state["status"] = "updating"
            try:
                install()
            except Exception:
                pass  # keep the copy we have
        _state["status"] = "starting"
        start()
        _state.update(status="ready", error=None)
    except Exception as e:
        _state.update(status="failed", error=str(e)[:500], failed_at=time.time())
    finally:
        _state["busy"] = False


def ensure_background():
    """Start installing/starting SearXNG in the background if it isn't running (never blocks a search)."""
    if not settings()["enabled"] or settings()["url"]:
        return
    with _lock:
        if _state.get("busy") or _state["status"] == "ready":
            return
        if _state["status"] == "failed" and time.time() - _state.get("failed_at", 0) < 3600:
            return  # don't retry a failing install on every search; try again in an hour
        _state["busy"] = True
    threading.Thread(target=_bring_up, daemon=True, name="oracle-searxng").start()


def base_url() -> str | None:
    """Where to send searches right now, or None (not enabled / not ready yet)."""
    s = settings()
    if not s["enabled"]:
        return None
    if s["url"]:
        return s["url"]
    if _state["status"] == "ready":
        p = _state.get("proc")
        if p is not None and p.poll() is not None:  # it died: bring it back in the background
            _state["status"] = "off"
            ensure_background()
            return None
        return f"http://127.0.0.1:{PORT}"
    ensure_background()
    return None


def query(q: str, n: int = 8, timeout: float = 12) -> list:
    """[{title, url, snippet, engines}] from SearXNG, best first."""
    url = base_url()
    if not url:
        raise RuntimeError("SearXNG isn't ready")
    params = urllib.parse.urlencode({"q": q, "format": "json", "categories": "general", "language": "auto"})
    req = urllib.request.Request(f"{url}/search?{params}", headers={"User-Agent": "oracle-engine",
                                                                   "X-Forwarded-For": "127.0.0.1",
                                                                   "X-Real-IP": "127.0.0.1"})
    data = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    out, seen = [], set()
    for r in data.get("results", []):
        u = r.get("url") or ""
        if not u.startswith("http") or u in seen:
            continue
        seen.add(u)
        out.append({"title": r.get("title") or u, "url": u, "snippet": r.get("content") or "",
                    "engines": r.get("engines") or []})
        if len(out) >= n:
            break
    return out


def images(q: str, n: int = 6, timeout: float = 12) -> list:
    """[{title, url, img}] image results from SearXNG, best first."""
    url = base_url()
    if not url:
        raise RuntimeError("SearXNG isn't ready")
    params = urllib.parse.urlencode({"q": q, "format": "json", "categories": "images", "language": "auto"})
    req = urllib.request.Request(f"{url}/search?{params}", headers={"User-Agent": "oracle-engine",
                                                                   "X-Forwarded-For": "127.0.0.1",
                                                                   "X-Real-IP": "127.0.0.1"})
    data = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    out, seen = [], set()
    for r in data.get("results", []):
        img = r.get("img_src") or ""
        if img.startswith("//"):
            img = "https:" + img
        if not img.startswith("http") or img in seen:
            continue
        seen.add(img)
        out.append({"title": r.get("title") or "", "url": r.get("url") or img, "img": img})
        if len(out) >= n:
            break
    return out


def status() -> dict:
    s = settings()
    st = _state["status"] if not s["url"] else "external"
    return dict(s, status=st, error=_state.get("error"), engines=ENGINES, installed=installed())
