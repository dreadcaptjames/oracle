"""Other computers: send pictures and videos to another computer running ORACLE on the same network.

On the computer with the graphics card to share: Settings → Other computers → "Let other computers on this
network use this one". It then shows a six-digit pairing code and listens on port 47779 (and answers "is
anyone there?" on UDP 47779 so it can be found).

On the computer that wants the help: Find, pick it, type the code. From then on ORACLE sends each picture or
video to it when it's free and has the stronger card (or always, or never: Settings picks), brings the finished
file back into this computer's gallery, and makes it here instead if the other computer is off, busy, lacks the
model or drops out part-way.

Batches and variations (2-4 pictures) are shared: this computer and every free paired computer paint at the same
time, each taking the next picture when it's done, and the other computer fixes faces / upscales its own pictures.
With a named computer as the route, that one takes the whole batch and this one only makes what it can't, so
this computer's card stays free (e.g. for the chat model).

Big chat models (oracle/pool.py): with "Run big chat models across both computers" on, a chat model too big for
this card but small enough for both is run by llama.cpp with its layers split between the two cards. The other
computer's llama.cpp rpc-server listens only on 127.0.0.1 and is reached through this listener's authenticated
/peer/pool/connect, never directly from the network.

Safety and privacy:
  * only paired computers can send work: each holds a long random token, of which the sharing computer keeps
    only a hash; removing a computer on either side ends the pairing
  * this listener answers nothing else: no chats, files, settings or collections are reachable through it (a
    lent card only does arithmetic on model numbers; the words of the chat stay on the computer that asked,
    which applies all of its own checks before and after, exactly as when it runs a model alone)
  * the sharing computer checks every prompt itself, with its own rules, before painting it
  * the files that come back are kept only on the computer that asked; the sharing computer deletes its copy
  * plain home-network traffic isn't encrypted, so pair computers only on networks you trust (or over Tailscale)
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import jobs, setup

PORT = int(os.environ.get("ORACLE_PEER_PORT", "47779"))
HELLO = b"ORACLE-PEER?"
CODE_MINUTES = 10
MAX_BODY = 96 * 2**20
ROUTES = ("auto", "local")  # or a paired computer's id: always that one when it can
IMAGE_ARGS = ("prompt", "negative", "width", "height", "seed", "strength", "model_id", "steps", "cfg", "sampler",
              "clip_skip", "loras", "finish")
VIDEO_ARGS = ("prompt", "shape", "length", "negative", "seed", "model_id", "width", "height", "seconds", "fps",
              "steps", "cfg", "flow_shift")
FILES = {"image": ("init_image", "mask"), "video": ("init_image",)}

_mu = threading.RLock()
_server = {"srv": None, "udp": None, "lock": None}
_code = {"code": None, "expires": 0.0}
_fails: dict = {}
_serving: dict = {}  # peer id -> Job, so that computer can stop what it asked for
_forwarding = [0]
_local = threading.local()
_gpu_cache = {"at": 0.0, "gpu": None}
_found_cache = {"at": 0.0, "list": []}


class PeerError(Exception):
    pass


class Skip(Exception):
    """The one computer this thread was given can't take this item; spread() hands it back to this computer."""


# ---------------------------------------------------------------- settings

def _path() -> Path:
    return setup.data_dir() / "peers.json"


def _load() -> dict:
    try:
        d = json.loads(_path().read_text())
        d = d if isinstance(d, dict) else {}
    except Exception:
        d = {}
    if not d.get("id"):
        d["id"] = uuid.uuid4().hex
        d.setdefault("name", socket.gethostname() or "ORACLE")
        _save(d)
    d.setdefault("name", socket.gethostname() or "ORACLE")
    d.setdefault("allowed", {})
    d.setdefault("paired", {})
    d.setdefault("route", "auto")
    d.setdefault("pool", False)
    return d


def _save(d: dict):
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(p)
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def settings() -> dict:
    d = _load()
    from .remote import lan_ip
    lan = lan_ip()
    code = _code["code"] if d.get("sharing") and _code["expires"] > time.time() else None
    return {"id": d["id"], "name": d["name"], "sharing": bool(d.get("sharing")), "port": PORT,
            "running": _server["srv"] is not None, "address": f"{lan}" if lan else None,
            "code": code, "code_minutes": max(0, round((_code["expires"] - time.time()) / 60)) if code else 0,
            "allowed": [{"id": k, "name": v.get("name", "")} for k, v in d["allowed"].items()],
            "paired": [{"id": k, "name": v.get("name", ""), "url": v.get("url", "")} for k, v in d["paired"].items()],
            "route": d["route"] if d["route"] in ROUTES or d["route"] in d["paired"] else "auto",
            "pool": bool(d.get("pool"))}


def set_pool(on: bool):
    """Run chat models too big for this card across this computer and a paired one (oracle/pool.py)."""
    d = _load()
    d["pool"] = bool(on)
    _save(d)
    if not on:
        from . import pool
        pool.stop()


def set_route(route: str):
    d = _load()
    if route not in ROUTES and route not in d["paired"]:
        raise ValueError("pick Automatic, This computer only, or a paired computer")
    d["route"] = route
    _save(d)


def set_name(name: str):
    name = re.sub(r"\s+", " ", str(name or "")).strip()[:40]
    if not name:
        raise ValueError("give this computer a name")
    d = _load()
    d["name"] = name
    _save(d)


def new_code() -> str:
    with _mu:
        _code.update(code=f"{secrets.randbelow(10**6):06d}", expires=time.time() + CODE_MINUTES * 60)
        return _code["code"]


def set_sharing(on: bool, lock=None):
    d = _load()
    d["sharing"] = bool(on)
    _save(d)
    if on:
        new_code()
        start(lock)
    else:
        stop()


def remove(peer_id: str):
    """Forget a computer both ways: stop sending it work, and stop accepting work from it."""
    d = _load()
    d["paired"].pop(peer_id, None)
    d["allowed"].pop(peer_id, None)
    if d["route"] == peer_id:
        d["route"] = "auto"
    _save(d)


# ---------------------------------------------------------------- what this computer can do

def power(g: dict | None) -> int:
    """How much a graphics card can take on, in MB of video memory (0: no usable card)."""
    g = g or {}
    if g.get("vendor") == "apple":
        return int(g.get("vram_mb") or 12000)
    if g.get("vendor"):
        return int(g.get("vram_mb") or 4000)
    return 0


def local_gpu() -> dict:
    if not _gpu_cache["gpu"] or time.time() - _gpu_cache["at"] > 600:
        from . import imagegen
        try:
            _gpu_cache.update(gpu=imagegen.gpu(), at=time.time())
        except Exception:
            _gpu_cache.update(gpu={"vendor": None}, at=time.time())
    return _gpu_cache["gpu"]


def status_here() -> dict:
    from . import imagemodels, videogen
    from . import __version__
    g = local_gpu()
    lock = _server["lock"]
    try:
        lst = imagemodels.listing()
        images = [{"id": m["id"], "file": m.get("file") or "", "installed": bool(m.get("installed")),
                   "catalogue": bool(m.get("builtin"))} for m in lst["models"]]
        loras = [{"id": l["id"], "file": l.get("file") or ""} for l in lst["loras"] if l.get("installed")]
    except Exception:
        images, loras = [], []
    try:
        videos = {m["id"]: bool(m.get("installed")) for m in videogen.listing()["models"]}
    except Exception:
        videos = {}
    return {"id": _load()["id"], "name": _load()["name"], "version": __version__, "gpu": g, "power": power(g),
            "busy": bool((lock and lock.locked()) or _forwarding[0]), "images": images, "loras": loras,
            "videos": videos, "pool": True, "pooling": _pooling_name()}


def _pooling_name() -> str:
    from . import pool
    pid = pool.serving()
    return (_load()["allowed"].get(pid) or {}).get("name", "another computer") if pid else ""


# ---------------------------------------------------------------- the listener (on the sharing computer)

class _Handler(BaseHTTPRequestHandler):
    server_version = "ORACLE-peer"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise PeerError("too large")
        try:
            out = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            raise PeerError("not JSON")
        if not isinstance(out, dict):
            raise PeerError("not an object")
        return out

    def _who(self) -> tuple:
        """(peer id, name) of a paired computer, else (None, None)."""
        pid = self.headers.get("X-Oracle-Peer", "")
        tok = (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
        a = _load()["allowed"].get(pid)
        if a and tok and hmac.compare_digest(_hash(tok), a.get("hash", "")):
            return pid, a.get("name") or "another computer"
        return None, None

    def do_GET(self):
        if not _load().get("sharing"):
            return self._json(403, {"error": "this computer isn't shared"})
        if self.path == "/peer/hello":
            d = _load()
            return self._json(200, {"oracle": "peer", "id": d["id"], "name": d["name"]})
        pid, _ = self._who()
        if not pid:
            return self._json(401, {"error": "not paired"})
        if self.path == "/peer/status":
            return self._json(200, status_here())
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if not _load().get("sharing"):
            return self._json(403, {"error": "this computer isn't shared"})
        try:
            if self.path == "/peer/pair":
                return self._pair(self._body())
            pid, name = self._who()
            if not pid:
                return self._json(401, {"error": "not paired"})
            if self.path == "/peer/cancel":
                job = _serving.get(pid)
                if job:
                    jobs.cancel_one(job)
                return self._json(200, {"stopped": bool(job)})
            if self.path == "/peer/run":
                return self._run(pid, name, self._body())
            if self.path.startswith("/peer/pool/"):
                return self._pool(pid)
        except PeerError as e:
            return self._json(400, {"error": str(e)})
        self._json(404, {"error": "not found"})

    def _pool(self, pid):
        """Lend this graphics card to a paired computer's big chat model (oracle/pool.py)."""
        from . import pool
        if self.path == "/peer/pool/start":
            self._body()
            try:
                return self._json(200, pool.serve_start(pid))
            except Exception as e:
                return self._json(503, {"error": str(e)[:300]})
        if self.path == "/peer/pool/stop":
            self._body()
            if pool.serving() == pid:
                pool.serve_stop()
            return self._json(200, {"ok": True})
        if self.path == "/peer/pool/connect":
            if pool.serving() != pid:
                return self._json(409, {"error": "not lending to that computer"})
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            self.wfile.flush()
            self.close_connection = True
            pool.serve_connect(self.connection, self.rfile.read1)
            return
        self._json(404, {"error": "not found"})

    def _pair(self, body):
        client = self.client_address[0]
        now = time.time()
        with _mu:
            f = [t for t in _fails.get(client, []) if now - t < 600]
            _fails[client] = f
            if len(f) >= 5:
                return self._json(429, {"error": "too many wrong codes; try again in 10 minutes"})
            code = str(body.get("code") or "").strip().replace(" ", "")
            good = _code["code"] and _code["expires"] > now and hmac.compare_digest(code, _code["code"])
            if not good:
                f.append(now)
                return self._json(403, {"error": "that code is wrong or has expired; check the code on the "
                                                 "other computer (Settings → Other computers)"})
            _code.update(code=None, expires=0)  # one pairing per code
        pid = re.sub(r"[^0-9a-f]", "", str(body.get("id") or ""))[:64]
        if len(pid) < 16:
            return self._json(400, {"error": "missing computer id"})
        tok = secrets.token_urlsafe(32)
        d = _load()
        d["allowed"][pid] = {"name": str(body.get("name") or "another computer")[:40], "hash": _hash(tok),
                             "added": time.time()}
        _save(d)
        new_code()  # a fresh code for the next computer
        return self._json(200, {"id": d["id"], "name": d["name"], "token": tok})

    def _run(self, pid, name, body):
        kind = body.get("kind")
        if kind not in FILES:
            raise PeerError("unknown kind of work")
        if _forwarding[0]:  # this computer is itself sending work out: don't wait on each other
            return self._json(409, {"error": "busy", "busy": True})
        allowed = IMAGE_ARGS if kind == "image" else VIDEO_ARGS
        args = {k: v for k, v in (body.get("args") or {}).items() if k in allowed}
        if not isinstance(args.get("prompt"), str):
            raise PeerError("missing prompt")
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        gone = [False]

        def line(obj):
            if gone[0]:
                return
            try:
                self.wfile.write(json.dumps(obj).encode() + b"\n")
                self.wfile.flush()
            except OSError:
                gone[0] = True
                jobs.cancel_one(job)  # the asking computer went away: stop painting for it

        tmp = Path(tempfile.mkdtemp(prefix="oracle-peer-"))
        job = jobs.begin()
        _serving[pid] = job
        out_files = []
        try:
            for k in FILES[kind]:
                b64 = (body.get("files") or {}).get(k)
                if b64:
                    f = tmp / (k + ".png")
                    f.write_bytes(base64.b64decode(b64))
                    args[k] = str(f)
            lock = _server["lock"]
            from . import activity
            activity.set_task(("Painting a picture" if kind == "image" else "Making a video") + f" for {name}", name)
            if lock is not None and lock.locked():
                line({"progress": "waiting for this computer's own work to finish"})
            if lock is not None:
                lock.acquire()
            try:
                _local.serving = True

                def say(msg):
                    jobs.check()  # Stop from the asking computer (or this one)
                    if isinstance(msg, str):
                        activity.status(msg)
                        line({"progress": re.sub(r"\s*\u27e6preview:[^\u27e7]*\u27e7", "", msg)})

                r = _do(kind, args, say)
            finally:
                _local.serving = False
                if lock is not None:
                    lock.release()
            out_files = [r.get("path"), r.get("poster"), r.get("raw")]
            p = Path(r["path"])
            res = {k: v for k, v in r.items() if k not in ("path", "poster", "raw")}
            line({"done": res, "name": p.name, "file": base64.b64encode(p.read_bytes()).decode()})
        except jobs.Cancelled:
            line({"error": "stopped", "stopped": True})
        except Exception as e:
            from . import adult
            line({"error": str(e)[:600] or type(e).__name__, "refused": isinstance(e, adult.Refused)})
        finally:
            jobs.end()
            _serving.pop(pid, None)
            for f in out_files:  # the asking computer keeps the file; nothing is left here
                if f:
                    Path(f).unlink(missing_ok=True)
            for f in tmp.iterdir():
                f.unlink(missing_ok=True)
            tmp.rmdir()


def _do(kind, args, say) -> dict:
    """Paint or film with this computer's own checks and engines."""
    from . import adult
    adult.check(args["prompt"])
    if kind == "image":
        from . import imagegen
        finish = args.pop("finish", None)
        r = imagegen.generate(progress=say, **args)
        if isinstance(finish, dict) and (finish.get("fix_faces") or finish.get("upscale")):
            from .solvers.image import ImageSolver  # fix faces / upscale here too, so the asker's card stays free
            notes = []
            st = {"prompt": args["prompt"], "negative": args.get("negative") or "",
                  "fix_faces": bool(finish.get("fix_faces")), "upscale": int(finish.get("upscale") or 0)}
            path, extra = ImageSolver.finish(r["path"], st, r["settings"], say, notes)
            r = dict(r, path=path, raw=r["path"] if path != r["path"] else None, finished=True, extra=extra,
                     notes=notes)
        elif isinstance(finish, dict):
            r = dict(r, finished=True, extra={}, notes=[])
        return r
    from . import videogen
    return videogen.generate(progress=say, **args)


def _udp_loop(sock):
    while _server["udp"] is sock:
        try:
            data, addr = sock.recvfrom(256)
        except OSError:
            break
        if data.strip() == HELLO and _load().get("sharing"):
            d = _load()
            try:
                sock.sendto(json.dumps({"oracle": "peer", "id": d["id"], "name": d["name"], "port": PORT}).encode(),
                            addr)
            except OSError:
                pass


def start(lock=None) -> bool:
    if lock is not None:
        _server["lock"] = lock
    if _server["srv"] is not None or not _load().get("sharing"):
        return False
    try:
        srv = ThreadingHTTPServer(("0.0.0.0", PORT), _Handler)
    except OSError as e:
        setup._say(None, f"sharing couldn't start on port {PORT}: {e}")
        return False
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True, name="oracle-peers").start()
    _server["srv"] = srv
    if not _code["code"]:
        new_code()
    try:
        u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        u.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        u.bind(("0.0.0.0", PORT))
        _server["udp"] = u
        threading.Thread(target=_udp_loop, args=(u,), daemon=True, name="oracle-peers-find").start()
    except OSError:
        pass  # it can still be paired by typing its address
    return True


def stop():
    srv, u = _server["srv"], _server["udp"]
    _server.update(srv=None, udp=None)
    if srv is not None:
        threading.Thread(target=srv.shutdown, daemon=True).start()
    if u is not None:
        try:
            u.close()
        except OSError:
            pass
    from . import pool
    pool.serve_stop()  # sharing off: stop lending this card too


# ---------------------------------------------------------------- finding and pairing (on the asking computer)

def _url(address: str) -> str:
    a = str(address or "").strip().rstrip("/")
    if not a:
        raise ValueError("type the other computer's address")
    if not re.match(r"^https?://", a):
        a = "http://" + a
    if not re.search(r":\d+$", a.split("//", 1)[1]):
        a += f":{PORT}"
    return a


def _http(url: str, data: dict | None = None, peer: dict | None = None, timeout: float = 5):
    req = urllib.request.Request(url, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    if peer:
        req.add_header("Authorization", "Bearer " + peer["token"])
        req.add_header("X-Oracle-Peer", _load()["id"])
    return urllib.request.urlopen(req, timeout=timeout)


def find(wait: float = 1.5) -> list:
    """Computers on this network that are sharing ORACLE: [{id, name, address}]."""
    me = _load()["id"]
    from .remote import lan_ip
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.settimeout(0.3)
    targets = {"255.255.255.255"}
    ip = lan_ip()
    if ip:
        targets.add(ip.rsplit(".", 1)[0] + ".255")
    for t in targets:
        try:
            s.sendto(HELLO, (t, PORT))
        except OSError:
            pass
    out, end = {}, time.time() + wait
    while time.time() < end:
        try:
            data, addr = s.recvfrom(1024)
            d = json.loads(data)
            if d.get("oracle") == "peer" and d.get("id") != me:
                out[d["id"]] = {"id": d["id"], "name": str(d.get("name", ""))[:40],
                                "address": f"{addr[0]}:{int(d.get('port') or PORT)}"}
        except (socket.timeout, ValueError, TypeError):
            continue
        except OSError:
            break
    s.close()
    paired = _load()["paired"]
    found = [dict(v, paired=v["id"] in paired) for v in out.values()]
    _found_cache.update(at=time.time(), list=found)
    return found


def pair(address: str, code: str) -> dict:
    url = _url(address)
    d = _load()
    try:
        hello = json.loads(_http(url + "/peer/hello").read())
    except Exception:
        raise PeerError(f"couldn't reach ORACLE at {url}. Check that it's open there with “Let other computers "
                        "use this one” turned on, and that its firewall allows ORACLE")
    if hello.get("id") == d["id"]:
        raise PeerError("that's this computer")
    try:
        r = json.loads(_http(url + "/peer/pair", {"code": code, "id": d["id"], "name": d["name"]}).read())
    except urllib.error.HTTPError as e:
        try:
            raise PeerError(json.loads(e.read()).get("error") or f"pairing failed (HTTP {e.code})")
        except ValueError:
            raise PeerError(f"pairing failed (HTTP {e.code})")
    d = _load()
    d["paired"][r["id"]] = {"name": r.get("name") or hello.get("name") or url, "url": url, "token": r["token"],
                            "added": time.time()}
    _save(d)
    return {"id": r["id"], "name": d["paired"][r["id"]]["name"]}


def _status(pid: str, p: dict) -> dict:
    try:
        s = json.loads(_http(p["url"] + "/peer/status", peer=p, timeout=2.5).read())
        return dict(s, online=True)
    except urllib.error.HTTPError as e:
        why = "it no longer accepts this computer; pair again" if e.code == 401 else \
              "sharing is turned off there" if e.code == 403 else f"HTTP {e.code}"
        return {"online": False, "why": why}
    except Exception:
        return {"online": False, "why": "it isn't answering (off, asleep, or ORACLE is closed)"}


def _refresh_address(pid: str) -> bool:
    """A paired computer may have a new address (routers hand them out again): look for it by its id."""
    if time.time() - _found_cache["at"] > 60:
        try:
            find(1.0)
        except Exception:
            return False
    hit = next((f for f in _found_cache["list"] if f["id"] == pid), None)
    if not hit:
        return False
    d = _load()
    if pid in d["paired"] and d["paired"][pid]["url"] != "http://" + hit["address"]:
        d["paired"][pid]["url"] = "http://" + hit["address"]
        _save(d)
        return True
    return False


def statuses() -> list:
    """Each paired computer, asked in parallel: [{id, name, online, gpu, busy, ...}]."""
    d = _load()
    out = {}

    def ask(pid, p):
        s = _status(pid, p)
        if not s["online"] and _refresh_address(pid):
            s = _status(pid, _load()["paired"][pid])
        out[pid] = s

    ts = [threading.Thread(target=ask, args=(k, v), daemon=True) for k, v in d["paired"].items()]
    for t in ts:
        t.start()
    for t in ts:
        t.join(6)
    rows = []
    for pid, p in _load()["paired"].items():
        s = out.get(pid) or {"online": False, "why": "it isn't answering"}
        rows.append({"id": pid, "name": p.get("name", ""), "url": p.get("url", ""), "online": s["online"],
                     "why": s.get("why", ""), "gpu": (s.get("gpu") or {}).get("name", ""), "power": s.get("power", 0),
                     "busy": bool(s.get("busy")), "version": s.get("version", ""), "_s": s})
    return rows


# ---------------------------------------------------------------- sending work

class local_only:
    """with peers.local_only(): ... — work inside stays on this computer (e.g. speed tests)."""

    def __enter__(self):
        self.prev = getattr(_local, "serving", False)
        _local.serving = True

    def __exit__(self, *a):
        _local.serving = self.prev


def _match_image(args: dict, model: dict, s: dict, strict: bool):
    """args for the other computer (its model and LoRA ids), or (None, why)."""
    if model.get("builtin"):  # ORACLE's own catalogue: the same id on every computer
        hit = next((m for m in s.get("images", []) if m["id"] == model["id"]), None)
    else:
        hit = next((m for m in s.get("images", []) if m.get("file") and m["file"] == model.get("file")), None)
    if not hit or (strict and not hit["installed"]) or (not hit["installed"] and not hit.get("catalogue")):
        return None, f"it doesn't have {model.get('name') or 'this model'}"
    out = dict(args, model_id=hit["id"])
    if args.get("loras"):
        from . import imagemodels
        reg = imagemodels._load()["loras"]
        theirs = {l["file"]: l["id"] for l in s.get("loras", [])}
        mapped = []
        for l in args["loras"]:
            mine = reg.get(str(l.get("id")))
            if not mine or mine.get("file") not in theirs:
                return None, f"it doesn't have the LoRA {mine['name'] if mine else l.get('id')}"
            mapped.append({"id": theirs[mine["file"]], "weight": l.get("weight", 0.8)})
        out["loras"] = mapped
    return out, ""


def _match_video(args: dict, model_id: str, s: dict, strict: bool):
    have = s.get("videos", {})
    if model_id not in have or (strict and not have[model_id]):
        return None, "it doesn't have this video model yet"
    return dict(args, model_id=model_id), ""


def _choose(kind: str, args: dict, model: dict, progress):
    d = _load()
    forced = getattr(_local, "force", None)
    if forced:  # spread() gave this thread one computer: that one or nothing
        s = forced["_s"]
        sent, why = (_match_image(args, model, s, strict=True) if kind == "image"
                     else _match_video(args, model["id"], s, strict=True))
        if sent is None:
            raise Skip(why)
        return forced, sent
    route = d["route"]
    if getattr(_local, "serving", False) or route == "local" or not d["paired"]:
        return None
    if route != "auto" and route not in d["paired"]:
        route = "auto"
    rows = [r for r in statuses() if route == "auto" or r["id"] == route]
    mine = power(local_gpu())
    best, note = None, ""
    for r in rows:
        s = r["_s"]
        if not r["online"]:
            note = f"{r['name']} isn't available ({r['why']})"
            continue
        if route == "auto" and (r["busy"] or s.get("power", 0) <= 0 or s.get("power", 0) < mine * 1.3):
            continue
        sent, why = (_match_image(args, model, s, strict=route == "auto") if kind == "image"
                     else _match_video(args, model["id"], s, strict=route == "auto"))
        if sent is None:
            note = f"{r['name']} can't take this ({why})"
            continue
        if best is None or s.get("power", 0) > best[0]["_s"].get("power", 0):
            best = (r, sent)
    if best is None and route != "auto" and note:
        setup._say(progress, note + "; making it on this computer")
    return best


def maybe_send(kind: str, args: dict, files: dict, model: dict, progress=None) -> dict | None:
    """Make this on another computer when Settings and the computers allow; None means make it here.
    Returns the same result as imagegen.generate / videogen.generate, with the file saved on this computer."""
    forced = getattr(_local, "force", None)

    def none(why=""):  # make it here, unless this thread may only use one computer (then spread() decides)
        if forced:
            raise Skip(why)
        return None

    try:
        picked = _choose(kind, args, model, progress)
    except (jobs.Cancelled, Skip):
        raise
    except Exception as e:
        return none(str(e))
    if not picked:
        return None
    r, sent = picked
    peer = _load()["paired"].get(r["id"])
    if not peer:
        return none("no longer paired")
    name = r["name"]
    fin = getattr(_local, "finish", None)
    if kind == "image" and fin is not None:
        sent = dict(sent, finish=fin)
    body = {"kind": kind, "args": sent, "files": {}}
    for k, path in (files or {}).items():
        if path:
            try:
                body["files"][k] = base64.b64encode(Path(path).read_bytes()).decode()
            except OSError:
                return none("couldn't read the input picture")
    setup._say(progress, f"sending this to {name}" + (f" ({r['gpu']})" if r.get("gpu") else ""))
    t0 = time.time()
    with _mu:
        _forwarding[0] += 1
    try:
        try:
            resp = _http(peer["url"] + "/peer/run", body, peer=peer, timeout=900)
        except urllib.error.HTTPError as e:
            if forced:
                return none("busy" if e.code == 409 else f"HTTP {e.code}")
            setup._say(progress, f"{name} is busy" if e.code == 409 else f"{name} couldn't take it (HTTP {e.code})")
            return None
        except Exception:
            if forced:
                return none("not answering")
            setup._say(progress, f"couldn't reach {name}; making it on this computer")
            return None
        def tell_them():  # Stop here stops it there too, right away, not at its next progress message
            try:
                _http(peer["url"] + "/peer/cancel", {}, peer=peer, timeout=3).read()
            except Exception:
                pass
            jobs._shut(resp)
        undo = jobs.on_cancel(tell_them)
        with resp, _finally(undo):
            while True:
                try:
                    raw = resp.readline()
                except Exception:
                    raw = b""
                if not raw:
                    undo()
                    jobs.check()
                    if forced:
                        return none("lost the connection")
                    setup._say(progress, f"lost the connection to {name}; making it on this computer instead")
                    return None
                msg = json.loads(raw)
                if "progress" in msg:
                    setup._say(progress, f"on {name}: {msg['progress']}")
                elif "error" in msg:
                    if msg.get("stopped"):
                        raise jobs.Cancelled("stopped")
                    if msg.get("refused"):
                        from . import adult
                        raise adult.Refused(f"{name} refused this: {msg['error']}")
                    if forced:
                        return none(msg["error"][:160])
                    setup._say(progress, f"{name} couldn't make it ({msg['error'][:160]}); making it here instead")
                    return None
                elif "done" in msg:
                    return _keep(kind, msg, name, time.time() - t0)
    finally:
        with _mu:
            _forwarding[0] -= 1


class _finally:
    def __init__(self, fn):
        self.fn = fn

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.fn()
        return False


def _keep(kind: str, msg: dict, name: str, seconds: float) -> dict:
    from . import imagegen, videogen
    folder = imagegen.images_dir() if kind == "image" else videogen.videos_dir()
    folder.mkdir(parents=True, exist_ok=True)
    fn = Path(str(msg.get("name") or "")).name
    ext = ".png" if kind == "image" else ".mp4"
    if not re.fullmatch(r"[\w.-]{1,120}", fn) or not fn.endswith(ext):
        fn = f"oracle-{time.strftime('%Y%m%d-%H%M%S')}{ext}"
    out = folder / fn
    if out.exists():
        out = folder / f"{out.stem}-{secrets.token_hex(2)}{ext}"
    out.write_bytes(base64.b64decode(msg["file"]))
    r = dict(msg["done"], path=str(out))
    r["settings"] = dict(r.get("settings") or {}, computer=name)
    if r.get("finished"):  # fixed faces / upscaled over there: keep only plain numbers and short notes
        ex = r.get("extra") if isinstance(r.get("extra"), dict) else {}
        r["extra"] = {k: int(ex[k]) for k in ("faces", "upscaled", "width", "height")
                      if isinstance(ex.get(k), (int, float)) and not isinstance(ex.get(k), bool)}
        r["notes"] = [f"On {name}: " + str(x)[:300] for x in (r.get("notes") or [])[:6] if isinstance(x, str)]
    else:
        r.pop("extra", None), r.pop("notes", None), r.pop("finished", None)
    r["seconds"] = round(seconds, 1)
    if kind == "video":
        r["poster"] = str(videogen.thumbnail(out))
    return r


# ---------------------------------------------------------------- sharing a batch (Stage 2)

class finishing:
    """with peers.finishing({"fix_faces": bool, "upscale": 0|2|4}): a picture sent to another computer comes back
    with its faces fixed and upscaled there (result["finished"]), so this computer's card stays free."""

    def __init__(self, opts: dict | None):
        self.opts = opts

    def __enter__(self):
        self.prev = getattr(_local, "finish", None)
        _local.finish = self.opts

    def __exit__(self, *a):
        _local.finish = self.prev


def helpers(kind: str, args: dict, model: dict) -> list:
    """Paired computers that can take a share of a batch right now: online, free, with a graphics card and the
    model (and LoRAs) installed. Slower ones help too: each takes the next picture only when it's done."""
    d = _load()
    if getattr(_local, "serving", False) or getattr(_local, "force", None) or d["route"] == "local" \
            or not d["paired"]:
        return []
    route = d["route"] if d["route"] in d["paired"] else "auto"
    out = []
    for r in statuses():
        s = r["_s"]
        if (route != "auto" and r["id"] != route) or not r["online"] or r["busy"] or s.get("power", 0) <= 0:
            continue
        sent, _ = (_match_image(args, model, s, strict=True) if kind == "image"
                   else _match_video(args, model["id"], s, strict=True))
        if sent is not None:
            out.append(r)
    return out


def spread(n: int, work, done=None, kind: str = "image", args: dict | None = None, model: dict | None = None,
           progress=None) -> list:
    """Make n items at once on this computer and any free paired computers.

    work(i) makes item i (it calls imagegen.generate, which sends it to the computer this thread was given);
    done(i, result) runs on this thread, one at a time, as each item arrives (fix faces, save, show it).
    Returns a list of n entries, each done()'s return value or the exception that item ended with.
    With no computer to help, items are simply made here one after another. If the route names one computer,
    this computer only makes what that one can't (so it stays free, e.g. for the chat model)."""
    import collections
    import queue
    done = done or (lambda i, r: r)
    results: list = [None] * n
    hs = helpers(kind, args or {}, model or {}) if n > 1 else []
    if not hs:
        for i in range(n):
            try:
                results[i] = done(i, work(i))
            except Exception as e:
                results[i] = e
                for k in range(i + 1, n):
                    results[k] = RuntimeError("stopped after an earlier picture failed")
                break
        return results
    route = _load()["route"]
    here_too = route == "auto"
    names = ", ".join(r["name"] for r in hs)
    setup._say(progress, f"sharing {n} pictures with {names}" if here_too else f"sending {n} pictures to {names}")
    todo = collections.deque(range(n))
    arrived: queue.Queue = queue.Queue()
    mu = threading.Lock()
    job_list: list = []
    fin = getattr(_local, "finish", None)

    def take():
        with mu:
            return todo.popleft() if todo else None

    def helper(r):
        job = jobs.begin()
        with mu:
            job_list.append(job)
        _local.force, _local.finish = r, fin
        try:
            while not job.event.is_set():
                i = take()
                if i is None:
                    return
                try:
                    arrived.put((i, work(i), None))
                except Skip:
                    with mu:
                        todo.appendleft(i)  # this computer makes it instead
                    return
                except jobs.Cancelled:
                    with mu:
                        todo.appendleft(i)
                    return
                except Exception as e:
                    arrived.put((i, None, e))
        finally:
            _local.force = None
            jobs.end()

    ts = [threading.Thread(target=helper, args=(r,), daemon=True, name=f"peer-{r['name']}") for r in hs]
    for t in ts:
        t.start()
    left = n
    try:
        while left:
            while True:  # finish whatever the other computers sent back so far
                try:
                    i, res, err = arrived.get_nowait()
                except queue.Empty:
                    break
                left -= 1
                try:
                    results[i] = err if err is not None else done(i, res)
                except Exception as e:
                    results[i] = e
            if not left:
                break
            alive = any(t.is_alive() for t in ts)
            i = take() if (here_too or not alive) else None
            if i is not None:
                with local_only():
                    try:
                        results[i] = done(i, work(i))
                    except Exception as e:
                        results[i] = e
                left -= 1
                continue
            if not alive and arrived.empty():
                break  # nothing is left that anyone will make
            jobs.check()
            try:
                i, res, err = arrived.get(timeout=0.25)
                arrived.put((i, res, err))
            except queue.Empty:
                pass
    except BaseException:
        for j in list(job_list):
            jobs.cancel_one(j)
        for t in ts:
            t.join(5)
        raise
    finally:
        for t in ts:
            t.join(0.1)
    for i in range(n):
        if results[i] is None:
            results[i] = RuntimeError("not made")
    return results
