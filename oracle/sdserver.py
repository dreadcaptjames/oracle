"""Keep the image model loaded between pictures.

stable-diffusion.cpp's own server (sd-server, shipped beside sd-cli) loads a model once and paints many pictures
with it. ORACLE starts it for the model in use, sends each picture to it, and stops it when another model is
wanted, when another GPU job needs the card, or after a few idle minutes. Anything it can't do (LoRAs,
restyling a picture, an engine without the server) goes the old way: one sd-cli run per picture.
"""
from __future__ import annotations

import base64
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

IDLE_SECONDS = 600          # free the card after 10 idle minutes
START_TIMEOUT = 900         # big models can take minutes to load from disk
MIN_VRAM_MB = 16000         # smaller cards need the memory for the language model between pictures

# Options that change per picture: sent in each request, not used to start the server.
PER_PICTURE = {"-p", "--prompt", "-n", "--negative-prompt", "-W", "--width", "-H", "--height", "--steps",
               "--cfg-scale", "-s", "--seed", "-o", "--output", "--sampling-method", "--clip-skip", "--cache-mode"}

_lock = threading.RLock()
_state = {"proc": None, "key": None, "port": None, "last": 0.0, "timer": None, "broken": set()}


class Unavailable(RuntimeError):
    """The server route can't be used for this picture; paint the old way."""


def server_binary(cli: Path) -> Path | None:
    for name in ("sd-server.exe", "sd-server"):
        p = Path(cli).parent / name
        if p.is_file():
            if sys.platform != "win32":
                try:
                    p.chmod(0o755)  # zip archives don't keep the executable bit
                except OSError:
                    pass
            return p
    return None


def split(cmd: list) -> tuple:
    """sd-cli command -> (startup options, per-picture values)."""
    start, pic, i = [], {}, 1
    while i < len(cmd):
        a = cmd[i]
        if a in PER_PICTURE:
            pic[a] = cmd[i + 1] if i + 1 < len(cmd) else ""
            i += 2
            continue
        start.append(a)
        i += 1
    return start, pic


def request_body(pic: dict) -> dict:
    g = lambda *k: next((pic[x] for x in k if x in pic), None)
    body = {"prompt": g("-p", "--prompt") or "", "negative_prompt": g("-n", "--negative-prompt") or "",
            "width": int(g("-W", "--width") or 1024), "height": int(g("-H", "--height") or 1024),
            "steps": int(g("--steps") or 20), "cfg_scale": float(g("--cfg-scale") or 7),
            "seed": int(g("-s", "--seed") or -1), "batch_size": 1}
    if g("--sampling-method"):
        body["sampler_name"] = g("--sampling-method")
    if g("--clip-skip"):
        body["clip_skip"] = int(g("--clip-skip"))
    if g("--cache-mode"):  # native options ride in the prompt (the server's documented sd_cpp_extra_args)
        body["prompt"] += "<sd_cpp_extra_args>" + json.dumps({"cache_mode": g("--cache-mode")}) + "</sd_cpp_extra_args>"
    return body


def usable(cli: Path, vram_mb: int) -> bool:
    return vram_mb >= MIN_VRAM_MB and "runtime-cpu" not in str(cli) and server_binary(cli) is not None \
        and str(cli) not in _state["broken"]


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _get(port, path, timeout=5):
    return urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout).read()


def stop():
    """Unload the image model (frees the graphics card)."""
    with _lock:
        p = _state["proc"]
        _state.update(proc=None, key=None, port=None)
        if _state["timer"]:
            _state["timer"].cancel()
            _state["timer"] = None
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=10)
        except Exception:
            p.kill()


def running() -> bool:
    p = _state["proc"]
    return bool(p and p.poll() is None)


def _arm_idle():
    if _state["timer"]:
        _state["timer"].cancel()

    def idle():
        if time.time() - _state["last"] >= IDLE_SECONDS - 1:
            stop()
    t = threading.Timer(IDLE_SECONDS, idle)
    t.daemon = True
    t.start()
    _state["timer"] = t


def _start(cli: Path, startup: list, say, cwd):
    stop()
    srv = server_binary(cli)
    port = _free_port()
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    log = []
    p = subprocess.Popen([str(srv)] + startup + ["--listen-ip", "127.0.0.1", "--listen-port", str(port)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=str(cwd), **kw)
    threading.Thread(target=lambda: [log.append(l.rstrip()) or log.__delitem__(slice(0, -20)) for l in p.stdout],
                     daemon=True).start()
    say("loading the model (it stays loaded for the next pictures)")
    t0 = time.time()
    while time.time() - t0 < START_TIMEOUT:
        _check_cancel(p)
        if p.poll() is not None:
            raise Unavailable("the image server stopped while loading: " + " ".join(log[-4:])[:400])
        try:
            _get(port, "/sdapi/v1/samplers", timeout=2)
            return p, port
        except Exception:
            time.sleep(0.5)
    p.kill()
    raise Unavailable("the image server took too long to load the model")


def _check_cancel(p=None):
    from . import jobs
    if jobs.cancelled():
        if p is not None and p is not _state["proc"]:
            p.kill()
        stop()
        jobs.check()


def paint(cmd: list, out: Path, progress=None, cwd=None, verb: str = "painting", timeout: int = 900) -> None:
    """Paint one picture with the loaded model; start (or restart) the server when the model changed."""
    from . import setup
    say = lambda m: setup._say(progress, f"{verb}: {m}")
    startup, pic = split(cmd)
    key = json.dumps([str(cmd[0])] + startup)
    with _lock:
        if not (running() and _state["key"] == key):
            try:
                proc, port = _start(Path(cmd[0]), startup, say, cwd or Path(cmd[0]).parent)
            except Unavailable:
                _state["broken"].add(str(cmd[0]))  # don't try again this session
                raise
            _state.update(proc=proc, key=key, port=port)
        else:
            say("model already loaded")
        port = _state["port"]
        _state["last"] = time.time()
        if _state["timer"]:
            _state["timer"].cancel()
    body = json.dumps(request_body(pic)).encode()
    result = {}

    def send():
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/sdapi/v1/txt2img", body,
                                         {"Content-Type": "application/json"})
            result["data"] = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
        except Exception as e:
            result["error"] = e
    th = threading.Thread(target=send, daemon=True)
    th.start()
    t0, shown = time.time(), None
    while th.is_alive():
        th.join(0.5)
        _check_cancel()
        if not running():
            break
        try:
            st = json.loads(_get(port, "/sdapi/v1/progress?skip_current_image=true", timeout=2)).get("state", {})
            a, b = int(st.get("sampling_step") or 0), int(st.get("sampling_steps") or 0)
            if 0 < b <= 200 and (a, b) != shown:
                shown = (a, b)
                say(f"step {a} of {b} ({a * 100 // b}%)" if a < b else "decoding the image")
        except Exception:
            pass
        if time.time() - t0 > timeout:
            stop()
            raise Unavailable(f"the image server took longer than {timeout // 60} minutes")
    _state["last"] = time.time()
    if "data" not in result or not result["data"].get("images"):
        stop()
        raise Unavailable(f"the image server failed: {result.get('error') or 'no picture returned'}")
    b64 = result["data"]["images"][0]
    Path(out).write_bytes(base64.b64decode(b64.split(",", 1)[-1]))
    with _lock:
        _arm_idle()


import atexit  # noqa: E402
atexit.register(stop)
