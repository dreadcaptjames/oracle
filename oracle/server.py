"""Local browser interface. Standard library only; binds to 127.0.0.1."""
import argparse
from pathlib import Path
import os
import json
import re
import shutil
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path

from . import jobs, setup
from .imagegen import ImageError
from .core import Answer, Oracle
from .pretty import kind, pretty

SETUP = {"busy": False, "message": "", "ok": None}


def start_setup(oracle):
    """Fetch anything missing in the background, recording progress for the page."""
    if SETUP["busy"] or oracle.llm is None or not setup.enabled():
        return
    SETUP.update(busy=True, ok=None, message="checking what ORACLE needs")

    def run():
        ok = setup.ensure_llm(oracle.llm.model, lambda m: SETUP.update(message=m))
        SETUP.update(busy=False, ok=ok)
    threading.Thread(target=run, daemon=True).start()


DETACHED = {"/api/image/paint", "/api/image/generate", "/api/image/enhance", "/api/image/edit", "/api/image/mask",
            "/api/video/render", "/api/video/animate", "/api/video/retake", "/api/video/export", "/api/audio/rerender",
            "/api/audio/stems"}


MAX_ADD = 30  # examples added in one go


def vary_settings(body: dict) -> dict:
    """Variations of an earlier picture: its settings, new seeds, `batch` pictures (1-4). Reference pictures are kept only
    when they are ORACLE's own files (collections, its pictures, uploads)."""
    from . import attachments as att, imagegen, vaults
    st = dict(body.get("settings")) if isinstance(body.get("settings"), dict) else {}
    st.update(prompt=str(body.get("prompt") or st.get("prompt") or "")[:4000],
              negative=str(body.get("negative") or st.get("negative") or imagegen.DEFAULT_NEGATIVE)[:2000],
              width=int(body.get("width") or st.get("width") or 1024),
              height=int(body.get("height") or st.get("height") or 1024),
              seed=None, batch=max(1, min(int(body.get("batch") or 1), 4)), init_image=None)
    for k in ("steps", "cfg", "sampler", "loras", "model_id"):
        st.setdefault(k, None)
    roots = [d.resolve() for d in (vaults.root(), imagegen.images_dir(), att.uploads_dir())]
    refs = []
    for r in st.get("refs") or []:
        try:
            p = Path(str(r)).resolve()
        except Exception:
            continue
        if p.is_file() and any(p.is_relative_to(d) for d in roots):
            refs.append(str(p))
    st["refs"] = refs[:4]
    st.pop("style_id", None)  # no critic retry: a variation is one more picture
    return st


def make_handler(oracle, remote=False, lock=None):
    """remote: the handler for other devices (sign-in required, some actions refused). Pass the same `lock` to
    every handler so jobs from all devices share one queue."""
    page = resources.files("oracle.web").joinpath("index.html").read_bytes()
    from . import activity
    lock = lock or activity.TrackedLock()
    from . import updates as _updates
    _updates.start_background(busy_check=lock.locked)
    if not remote:
        try:  # scheduled tasks and watched pages (oracle.schedules)
            from . import schedules as _sched
            _sched.start(oracle, lock)
        except Exception:
            pass
        try:  # bring the library and conversation index up to date in the background
            from . import library as _library
            t = threading.Timer(20, _library.index_soon)
            t.daemon = True
            t.start()
        except Exception:
            pass
        try:  # study any collection that changed while ORACLE was closed, then look again now and then
            from . import vaults as _vaults
            _vaults.attach(oracle.llm)

            def _rescan():
                while True:
                    time.sleep(45)
                    try:
                        _vaults.attach(oracle.llm)
                        _vaults.rescan_changed()
                    except Exception:
                        pass
                    time.sleep(255)
            threading.Thread(target=_rescan, daemon=True, name="oracle-collections-watch").start()
        except Exception:
            pass

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            if self._common():
                return
            if remote and not self._gate("GET"):
                return
            return self._get()

        def do_POST(self):
            if remote and not self._gate("POST"):
                return
            from . import activity
            activity.set_task(activity.label_for_path(self.path), "phone or other device" if remote else "this PC")
            return self._dispatch_post()

        def _common(self) -> bool:
            """Files anyone may fetch (needed to show the sign-in page and install the home-screen app)."""
            from . import remote as rm
            p = self.path.split("?")[0]
            if p == "/manifest.webmanifest":
                self._send(200, rm.MANIFEST, "application/manifest+json"); return True
            if p == "/icon.png":
                self._send(200, resources.files("oracle.web").joinpath("icon.png").read_bytes(), "image/png"); return True
            return False

        def _gate(self, method) -> bool:
            """Other devices: signed in, and not asking for something only the computer itself may do."""
            from . import remote as rm
            p = self.path.split("?")[0]
            if method == "POST" and p == "/api/remote/login":
                self._login(); return False
            tok = rm.token_from(self.headers)
            if not rm.valid(tok):
                if method == "GET" and p in ("/", "/index.html"):
                    self._send(200, rm.login_page(), "text/html; charset=utf-8")
                else:
                    self._send(401, b'{"error":"sign in first"}', "application/json")
                return False
            if p == "/api/remote/logout":
                rm.end_session(tok)
                self.send_response(303)
                self.send_header("Set-Cookie", f"{rm.COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict")
                self.send_header("Location", "/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return False
            if rm.LOCAL_ONLY.match(p):
                self._send(403, b'{"error":"that can only be done on the computer running ORACLE"}', "application/json")
                return False
            return True

        def _login(self):
            from urllib.parse import parse_qs
            from . import remote as rm
            n = min(int(self.headers.get("Content-Length", 0) or 0), 4096)
            raw = self.rfile.read(n).decode("utf-8", "replace")
            try:
                pw = json.loads(raw).get("password", "") if raw.lstrip().startswith("{") else parse_qs(raw).get("password", [""])[0]
            except Exception:
                pw = ""
            try:
                ok = rm.check_password(str(pw), self.client_address[0])
            except PermissionError as e:
                return self._send(429, rm.login_page(str(e)), "text/html; charset=utf-8")
            if not ok:
                time.sleep(1)
                return self._send(401, rm.login_page("Wrong password."), "text/html; charset=utf-8")
            tok = rm.new_session(self.headers.get("User-Agent", ""))
            self.send_response(303)
            self.send_header("Set-Cookie", f"{rm.COOKIE}={tok}; Path=/; Max-Age={rm.SESSION_DAYS * 86400}; HttpOnly; "
                                           "SameSite=Strict")
            self.send_header("Location", "/")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _get(self):
            if self.path.startswith("/api/stream/"):  # reconnect to a question that's still running (or just finished)
                from urllib.parse import parse_qs, urlsplit
                from . import streams
                u = urlsplit(self.path)
                job = streams.get(u.path.rsplit("/", 1)[-1])
                if job is None:
                    return self._send(404, b'{"error":"that question is no longer available"}', "application/json")
                try:
                    frm = max(0, int((parse_qs(u.query).get("from") or ["0"])[0]))
                except ValueError:
                    frm = 0
                return self._pipe(job, frm)
            if self.path == "/vendor/qrcode.js":
                from .projects import vendor_dir
                return self._send(200, (vendor_dir() / "qrcode" / "qrcode.js").read_bytes(), "text/javascript")
            if self.path == "/api/remote":
                from . import remote as rm
                out = rm.settings()
                out["remote"] = remote
                return self._send(200, json.dumps(out).encode(), "application/json")
            if self.path == "/api/peers":
                from . import peers
                out = peers.settings()
                out["computers"] = [{k: v for k, v in r.items() if k != "_s"} for r in peers.statuses()]
                return self._send(200, json.dumps(out).encode(), "application/json")
            if self.path in ("/", "/index.html"):
                return self._send(200, page, "text/html; charset=utf-8")
            if self.path == "/api/status":
                llm = oracle.llm
                ready = bool(llm and llm.available() and setup.has_model(llm.model))
                st = {"llm": ready, "model": llm.model if llm else None, "web": oracle.web,
                      "solvers": [s.name for s in oracle.solvers]}
                from . import activity
                st["activity"] = activity.snapshot()
                return self._send(200, json.dumps(st).encode(), "application/json")
            if self.path.startswith("/api/upload/"):
                return self._upload_file()
            if self.path == "/api/taste":
                from . import taste
                return self._send(200, json.dumps(taste.status()).encode(), "application/json")
            if self.path.startswith("/api/subjects/img/"):  # /api/subjects/img/<id>/<file>
                from . import subjects
                parts = self.path.split("?")[0].split("/")
                f = subjects.picture_path(parts[4], parts[5]) if len(parts) == 6 else None
                if not f:
                    return self._send(404, b"not found", "text/plain")
                ct = {".png": "image/png", ".webp": "image/webp"}.get(f.suffix.lower(), "image/jpeg")
                return self._send(200, f.read_bytes(), ct)
            if self.path.startswith("/api/cases/file/"):  # /api/cases/file/<id>/<name>
                from . import cases
                from urllib.parse import unquote
                parts = self.path.split("?")[0].split("/")
                f = cases.file_path(parts[4], unquote(parts[5])) if len(parts) == 6 else None
                if not f:
                    return self._send(404, b"not found", "text/plain")
                import mimetypes
                return self._send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")
            if self.path.split("?")[0] == "/api/cases":
                from . import cases
                from urllib.parse import urlparse, parse_qs
                cid = (parse_qs(urlparse(self.path).query).get("id") or [""])[0]
                if cid:
                    c = cases.full(cid)
                    if not c:
                        return self._send(404, b'{"error":"no such case"}', "application/json")
                    c["busy"] = cases.busy(cid)
                    return self._send(200, json.dumps(c).encode(), "application/json")
                return self._send(200, json.dumps({"cases": cases.listing()}).encode(), "application/json")
            if self.path == "/api/subjects":
                from . import subjects
                return self._send(200, json.dumps({"subjects": subjects.listing()}).encode(), "application/json")
            if self.path == "/api/vaults":
                from . import vaults
                return self._send(200, json.dumps({"collections": vaults.listing(),
                                                   "folder": str(vaults.root())}).encode(), "application/json")
            if self.path.startswith("/api/vaults/file/"):  # /api/vaults/file/<id>/<relative path>
                from . import vaults
                from urllib.parse import unquote
                parts = self.path.split("?")[0].split("/", 5)
                f = vaults.file_path(unquote(parts[4]), unquote(parts[5])) if len(parts) == 6 else None
                if not f or f.suffix.lower() not in vaults.IMG_EXT:
                    return self._send(404, b"not found", "text/plain")
                ct = {".png": "image/png", ".webp": "image/webp"}.get(f.suffix.lower(), "image/jpeg")
                return self._send(200, f.read_bytes(), ct)
            if self.path.startswith("/api/taste/img/"):  # /api/taste/img/<profile>/<file>
                from . import taste
                parts = self.path.split("?")[0].split("/")
                try:
                    f = taste.example_path(parts[4], parts[5]) if len(parts) == 6 else None
                except ValueError:
                    f = None
                if not f:
                    return self._send(404, b"not found", "text/plain")
                return self._send(200, f.read_bytes(), "image/png")
            if self.path.startswith("/api/video/file/"):
                return self._video_file(self.path.rsplit("/", 1)[-1])
            if self.path.startswith("/api/audio/file/"):
                from . import music
                name = self.path.rsplit("/", 1)[-1]
                if not re.fullmatch(r"[\w.-]+\.(mp3|wav|mid)", name):
                    return self._send(404, b"not found", "text/plain")
                return self._ranged(music.music_dir() / name)
            if self.path.startswith("/api/project/"):  # /api/project/<id>/<path>: a project's files and its libraries
                from . import projects
                m = re.match(r"/api/project/([0-9a-f]{12})/(.*)$", self.path)
                f = projects.resolve(m.group(1), m.group(2) or "index.html") if m else None
                if not f:
                    return self._send(404, b"not found", "text/plain")
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", projects.CTYPES.get(f.suffix.lower(), "application/octet-stream"))
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")  # the preview runs in a sandbox (opaque origin)
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/api/image/file/"):
                return self._image_file(self.path.split("?")[0].rsplit("/", 1)[-1])
            if self.path == "/api/clipboard":  # right-click Paste in the desktop window
                from . import clipboard
                return self._send(200, json.dumps({"text": clipboard.read_text()[:1_000_000]}).encode(), "application/json")
            if self.path.startswith("/api/agent/live"):  # live view of the agent's browser
                from . import agent
                return self._send(200, json.dumps(agent.live_frame()).encode(), "application/json")
            if self.path.startswith("/api/agent/file/"):  # files the agent saved
                from urllib.parse import unquote
                from . import agent
                import mimetypes
                raw, _, qs = self.path.partition("?")
                name = unquote(raw.rsplit("/", 1)[-1])
                f = agent.out_dir() / name
                if "/" in name or "\\" in name or name.startswith(".") or not f.is_file():
                    return self._send(404, b"not found", "text/plain")
                ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
                if ctype.startswith("text/") or name.endswith((".md", ".py", ".json", ".csv", ".log")):
                    ctype = (ctype if ctype.startswith("text/") else "text/plain") + "; charset=utf-8"
                data = f.read_bytes()
                if "download=1" in qs:
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Content-Disposition", 'attachment; filename="%s"' % name.replace('"', ""))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                return self._send(200, data, ctype)
            if self.path.startswith("/api/code/"):
                return self._code_get()
            if self.path == "/api/logos":
                from . import logos
                return self._send(200, json.dumps({"logos": logos.listing()}).encode(), "application/json")
            if self.path == "/api/metasearch":
                from . import metasearch
                return self._send(200, json.dumps(metasearch.status()).encode(), "application/json")
            if self.path == "/api/library":
                from . import library
                if not library.status()["indexing"]["busy"]:
                    library.index_soon()
                return self._send(200, json.dumps(library.status()).encode(), "application/json")
            if self.path == "/api/schedules":
                from . import schedules
                return self._send(200, json.dumps(schedules.listing()).encode(), "application/json")
            if self.path == "/api/devices":
                from . import devices
                return self._send(200, json.dumps(devices.info()).encode(), "application/json")
            if self.path == "/api/timings":
                from . import perf
                return self._send(200, json.dumps({"recent": perf.recent()[:30]}).encode(), "application/json")
            if self.path == "/api/benchmark":
                from . import benchmark
                return self._send(200, json.dumps({"last": benchmark.last(), "history": benchmark.history()}).encode(),
                                  "application/json")
            if self.path == "/api/convs" or self.path.startswith("/api/convs/get?"):
                from . import library
                if self.path == "/api/convs":
                    return self._send(200, json.dumps(library.list_conversations()).encode(), "application/json")
                from urllib.parse import parse_qs, urlsplit
                cid = (parse_qs(urlsplit(self.path).query).get("id") or [""])[0]
                c = library.get_conversation(cid) if cid else None
                if c is None:
                    return self._send(404, b'{"error":"no such conversation"}', "application/json")
                return self._send(200, json.dumps(c).encode(), "application/json")
            if self.path == "/api/spaces":
                from . import spaces
                return self._send(200, json.dumps(spaces.listing()).encode(), "application/json")
            if self.path == "/api/storage":
                from . import storage
                return self._send(200, json.dumps(storage.usage()).encode(), "application/json")
            if self.path == "/api/connections":
                from . import connections
                return self._send(200, json.dumps(connections.status()).encode(), "application/json")
            if self.path.startswith("/api/google/callback"):  # Google sends the browser back here after sign-in
                from urllib.parse import parse_qs, urlparse
                from . import connections
                q = parse_qs(urlparse(self.path).query)
                try:
                    if q.get("error"):
                        raise connections.ConnectionError_(q["error"][0])
                    who = connections.google_callback(q.get("code", [""])[0], q.get("state", [""])[0])
                    msg = f"ORACLE is connected to Google{' as ' + who['email'] if who.get('email') else ''}."
                except Exception as e:
                    msg = f"Google sign-in didn't complete: {e}"
                import html as _h
                page_ = (f"<!DOCTYPE html><html lang=en><meta charset=utf-8><title>ORACLE</title><body style='font:16px "
                         f"system-ui;background:#07060d;color:#eee;display:grid;place-items:center;height:100vh'><div>"
                         f"<h1 style='font-weight:300;letter-spacing:.3em'>ORACLE</h1><p>{_h.escape(msg)}</p>"
                         f"<p>You can close this tab and go back to ORACLE.</p></div>").encode()
                return self._send(200, page_, "text/html; charset=utf-8")
            if self.path == "/api/updates":
                from . import updates
                return self._send(200, json.dumps(updates.status()).encode(), "application/json")
            if self.path == "/api/fonts":
                from . import typefaces
                try:
                    names = sorted({k for k in typefaces.installed()})  # normalised; for counting only
                except Exception:
                    names = []
                return self._send(200, json.dumps({"catalog": sorted(typefaces.catalog()), "user": typefaces.user_fonts(),
                                                   "installed": len(names), "folder": str(typefaces.user_dir())}).encode(),
                                  "application/json")
            if self.path == "/api/video/models":
                from . import videogen
                return self._send(200, json.dumps(videogen.listing()).encode(), "application/json")
            if self.path == "/api/image/models":
                from . import imagegen, imagemodels
                out = imagemodels.listing()
                out["samplers"] = imagegen.samplers_supported()
                out["folder"] = str(imagemodels.models_dir())
                return self._send(200, json.dumps(out).encode(), "application/json")
            if self.path == "/api/image/status":
                from . import imagegen
                return self._send(200, json.dumps(imagegen.status()).encode(), "application/json")
            if self.path == "/api/setup":
                st = setup.status(oracle.llm.model) if oracle.llm else {"enabled": False}
                st.update(SETUP)
                return self._send(200, json.dumps(st).encode(), "application/json")
            self._send(404, b"not found", "text/plain")

        def _dispatch_post(self):
            if self.path.startswith("/api/remote/"):  # on the computer itself (other devices are refused above)
                from . import remote as rm
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(min(n, 10_000)) or b"{}")
                    if self.path == "/api/remote/settings":
                        if body.get("password"):
                            rm.set_password(str(body["password"]))
                        if "enabled" in body:
                            rm.enable(bool(body["enabled"]), oracle, lock)
                        out = rm.settings()
                    elif self.path == "/api/remote/signout-all":
                        rm.sign_out_everywhere(); out = rm.settings()
                    else:
                        return self._send(404, b"not found", "text/plain")
                except ValueError as e:
                    return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
                return self._send(200, json.dumps(out).encode(), "application/json")
            if self.path.startswith("/api/peers/"):  # on the computer itself (other devices are refused above)
                from . import peers
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(min(n, 10_000)) or b"{}")
                    if self.path == "/api/peers/settings":
                        if "name" in body:
                            peers.set_name(body["name"])
                        if "route" in body:
                            peers.set_route(str(body["route"]))
                        if "sharing" in body:
                            peers.set_sharing(bool(body["sharing"]), lock)
                        if "pool" in body:
                            peers.set_pool(bool(body["pool"]))
                        if body.get("new_code"):
                            peers.new_code()
                        out = peers.settings()
                    elif self.path == "/api/peers/find":
                        out = {"found": peers.find()}
                    elif self.path == "/api/peers/pair":
                        out = peers.pair(str(body.get("address", "")), str(body.get("code", "")))
                    elif self.path == "/api/peers/remove":
                        peers.remove(str(body.get("id", ""))); out = peers.settings()
                    else:
                        return self._send(404, b"not found", "text/plain")
                except (ValueError, peers.PeerError) as e:
                    return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
                return self._send(200, json.dumps(out).encode(), "application/json")
            if self.path == "/api/cancel":
                n = jobs.cancel()
                return self._send(200, json.dumps({"stopped": n}).encode(), "application/json")
            if self.path.startswith("/api/code/") or self.path.startswith("/api/agent/"):
                return self._code_post()
            if self.path in DETACHED:  # long jobs from buttons: keep running if the page looks away
                return self._detached()
            jobs.begin()
            try:
                return self._post()
            except jobs.Cancelled:
                try:
                    self._send(200, b'{"stopped": true}', "application/json")
                except Exception:
                    pass
            finally:
                jobs.end()

        def _upload_file(self):
            from urllib.parse import unquote
            from . import attachments as att
            parts = self.path.split("/")  # /api/upload/<id>/<name|thumb>
            if len(parts) < 5:
                return self._send(404, b"not found", "text/plain")
            f = att.find(parts[3])
            if not f:
                return self._send(404, b"not found", "text/plain")
            if unquote(parts[4]) in ("transcript.srt", "transcript.vtt", "transcript.txt"):
                t = f.parent / "transcripts" / unquote(parts[4])
                if not t.is_file():
                    return self._send(404, b"no transcript yet", "text/plain")
                return self._send(200, t.read_bytes(), "text/plain; charset=utf-8")
            if unquote(parts[4]) == "thumb":
                if att.kind_of(f.name) == "video":
                    frames = att.video_frames(f, n=1)
                    if frames:
                        return self._send(200, frames[0][1].read_bytes(), "image/jpeg")
                if att.kind_of(f.name) == "image":
                    v = att.vision_image(f)
                    return self._send(200, v.read_bytes(), "image/png" if v.suffix == ".png" else "image/jpeg")
                return self._send(404, b"no preview", "text/plain")
            import mimetypes
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            if ctype.startswith(("video/", "audio/")):
                return self._ranged(f, ctype)
            self._send(200, f.read_bytes(), ctype)

        def _post(self):
            if self.path == "/api/upload":
                from urllib.parse import unquote
                from . import attachments as att
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    info = att.save(unquote(self.headers.get("X-Filename", "file")), self.rfile, n)
                except att.AttachmentError as e:
                    return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
                return self._send(200, json.dumps(info).encode(), "application/json")
            if self.path == "/api/upload-path":
                # Files dropped from the desktop on Linux (WebKitGTK) arrive as file:// paths, not bytes.
                # Only ORACLE's own window on this machine may ask for a local file to be copied in.
                from . import attachments as att
                from urllib.parse import urlparse
                from urllib.request import url2pathname
                if self.client_address[0] not in ("127.0.0.1", "::1", "::ffff:127.0.0.1") or not self._same_origin():
                    return self._send(403, b'{"error":"refused"}', "application/json")
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    uris = json.loads(self.rfile.read(min(n, 1_000_000)) or b"{}").get("uris") or []
                except Exception:
                    return self._send(400, b'{"error":"bad request"}', "application/json")
                out = []
                for u in uris[:20]:
                    try:
                        u = str(u).strip()
                        fp = Path(url2pathname(urlparse(u).path)) if u.startswith("file:") else Path(u)
                        if not fp.is_file():
                            out.append({"error": f"{fp.name or u} is not a file"}); continue
                        with open(fp, "rb") as fh:
                            out.append(att.save(fp.name, fh, fp.stat().st_size))
                    except att.AttachmentError as e:
                        out.append({"error": str(e)})
                    except Exception as e:
                        out.append({"error": f"could not read the file: {e}"})
                return self._send(200, json.dumps({"files": out}).encode(), "application/json")
            if self.path == "/api/setup":
                start_setup(oracle)
                return self._send(202, b"{}", "application/json")
            if self.path == "/api/metasearch":
                from . import metasearch
                if not self._same_origin():
                    return self._send(403, b'{"error":"refused"}', "application/json")
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(min(n, 10_000)) or b"{}")
                    out = metasearch.set_settings(body.get("enabled"), body.get("url"))
                except ValueError as e:
                    return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
                return self._send(200, json.dumps(out).encode(), "application/json")
            if self.path.startswith("/api/convs/") or self.path.startswith("/api/library/"):
                return self._library_api()
            if self.path.startswith("/api/schedules/"):
                return self._schedules_api()
            if self.path == "/api/voice/listen":
                return self._voice_listen()
            if self.path == "/api/taste":
                return self._taste_api()
            if self.path == "/api/cases":
                from . import cases
                if not self._same_origin():
                    return self._send(403, b'{"error":"refused"}', "application/json")
                out = {}
                try:
                    body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 100_000)) or b"{}")
                    act, cid = body.get("action"), str(body.get("id") or "")[:60]
                    if act == "create":
                        out = cases.create(str(body.get("name") or ""))
                    elif act == "add":
                        from . import attachments
                        files = [attachments.find(str(a)) for a in (body.get("uploads") or [])[:200]]
                        out = cases.add_files(cid, [f for f in files if f])
                    elif act == "unfile":
                        out = cases.remove_file(cid, str(body.get("file", "")))
                    elif act == "analyse":
                        cases.analyse(cid, oracle.llm)
                    elif act == "theory":
                        cases.test_theory(cid, str(body.get("theory") or ""), oracle.llm)
                    elif act == "suggest":
                        out = {"theories": cases.suggest(cid, oracle.llm)}
                    elif act == "ask":
                        cases.ask(cid, str(body.get("question") or ""), oracle.llm)
                    elif act == "delete":
                        cases.delete(cid)
                    else:
                        raise ValueError("unknown action")
                except ValueError as e:
                    return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
                return self._send(200, json.dumps(out).encode(), "application/json")
            if self.path == "/api/vaults":
                from . import vaults
                if not self._same_origin():
                    return self._send(403, b'{"error":"refused"}', "application/json")
                try:
                    body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 100_000))
                                      or b"{}")
                    act, cid = body.get("action"), str(body.get("id") or "")[:80]
                    vaults.attach(oracle.llm)
                    if act == "create":
                        cid = vaults.create(str(body.get("name") or ""), body.get("aliases"))["id"]
                    elif act == "update":
                        cid = vaults.update(cid, body.get("name"), body.get("aliases"))["id"]
                    elif act == "add":
                        from . import attachments
                        files = [attachments.find(str(a)) for a in (body.get("uploads") or [])[:500]]
                        vaults.add_files(cid, [f for f in files if f])
                    elif act == "remove":
                        vaults.remove_file(cid, str(body.get("file") or ""))
                    elif act == "delete":
                        vaults.delete(cid)
                    elif act == "rescan":
                        if cid and vaults.folder(cid):
                            d = vaults.folder(cid)
                            vaults._set_digest(d, status="stale", sig="", doc_sig="", pic_sig="")
                        vaults.digest_soon(cid or None)
                    elif act == "open":
                        if remote:
                            raise ValueError("folders open on the computer ORACLE runs on")
                        d = vaults.folder(cid) if cid else vaults.root()
                        webbrowser.open((d or vaults.root()).as_uri())
                    else:
                        raise ValueError("unknown action")
                except ValueError as e:
                    return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
                return self._send(200, json.dumps({"collections": vaults.listing(), "id": cid,
                                                   "folder": str(vaults.root())}).encode(), "application/json")
            if self.path == "/api/subjects":
                from . import subjects
                if not self._same_origin():
                    return self._send(403, b'{"error":"refused"}', "application/json")
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                    act = body.get("action")
                    if act == "learn":
                        subjects.start(str(body.get("name") or body.get("id") or "")[:60], oracle.llm,
                                       web=bool(body.get("web", True)))
                    elif act == "add":
                        from . import attachments
                        files = [attachments.find(str(a)) for a in (body.get("uploads") or [])[:60]]
                        subjects.add_pictures(str(body.get("id") or body.get("name") or "")[:60], [f for f in files if f])
                    elif act == "unpic":
                        subjects.remove_picture(str(body.get("id", "")), str(body.get("file", "")))
                    elif act == "forget":
                        subjects.forget(subjects.slug(str(body.get("id", ""))))
                    elif act == "weight":
                        subjects.set_weight(subjects.slug(str(body.get("id", ""))), float(body.get("weight", 0.9)))
                    else:
                        raise ValueError("unknown action")
                except ValueError as e:
                    return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
                return self._send(200, json.dumps({"subjects": subjects.listing()}).encode(), "application/json")
            if self.path in ("/api/benchmark", "/api/warm", "/api/helper", "/api/adult/writer", "/api/comfy/setup",
                             "/api/comfy/editor"):
                return self._speed_api()
            if self.path == "/api/devices":
                from . import devices
                if not self._same_origin():
                    return self._send(403, b'{"error":"refused"}', "application/json")
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(min(n, 10_000)) or b"{}")
                    if "context" in body:
                        devices.set_context(int(body["context"]))
                    elif "adult_model_id" in body:
                        from . import adult
                        adult.set_model(str(body["adult_model_id"] or ""))
                    elif "adult" in body:
                        from . import adult
                        adult.set_enabled(bool(body["adult"]))
                    elif "comfy" in body:
                        from . import comfy
                        comfy.set_enabled(bool(body["comfy"]))
                    elif "thinking" in body:
                        devices.set_thinking(str(body["thinking"]))
                    else:
                        devices.set_choice(str(body.get("task")), str(body.get("value")))
                except Exception as e:
                    return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
                return self._send(200, json.dumps(devices.info()).encode(), "application/json")
            if self.path in ("/api/storage/remove", "/api/storage/move"):
                from . import storage
                if not self._same_origin():
                    return self._send(403, b'{"error":"refused"}', "application/json")
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(min(n, 10_000)) or b"{}")
                    if self.path == "/api/storage/remove":
                        storage.remove(str(body.get("kind")), str(body.get("name", "")))
                    else:
                        if lock.locked():
                            raise storage.StorageError("ORACLE is busy; move the files when it has finished")
                        storage.start_move(str(body.get("path", "")))
                    out = storage.usage()
                except (storage.StorageError, OSError) as e:
                    return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
                return self._send(200, json.dumps(out).encode(), "application/json")
            if self.path.startswith("/api/connections/") or self.path.startswith("/api/share/"):
                return self._connections_api()
            if self.path.startswith("/api/projects/"):
                return self._projects_api()
            if self.path == "/api/spaces":
                return self._spaces_api()
            if self.path.startswith("/api/design/"):
                return self._design_api()
            if self.path.startswith("/api/updates/") or self.path == "/api/cache/clear":
                return self._updates_api()
            if self.path == "/api/fonts/upload":  # a .ttf/.otf picked in the window
                from urllib.parse import unquote
                from . import attachments as att, typefaces
                n = int(self.headers.get("Content-Length", 0))
                if n > 60 * 2**20:
                    return self._send(413, b'{"error":"too large for a font"}', "application/json")
                name = att.safe_name(unquote(self.headers.get("X-Filename", "font.ttf")))
                tmp = typefaces.user_dir() / f".upload-{name}"
                tmp.write_bytes(self.rfile.read(n))
                try:
                    out = typefaces.add_user_font(tmp, name)
                except Exception as e:
                    tmp.unlink(missing_ok=True)
                    return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
                return self._send(200, json.dumps(out).encode(), "application/json")
            if self.path in ("/api/fonts/open", "/api/fonts/remove"):
                from . import typefaces
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 10_000)) or b"{}")
                if self.path == "/api/fonts/open":
                    webbrowser.open(typefaces.user_dir().as_uri())
                else:
                    p = typefaces.user_dir() / Path(str(body.get("file", ""))).name
                    if p.suffix.lower() in typefaces.FONT_EXT and p.is_file():
                        p.unlink()
                        typefaces.installed(refresh=True)
                return self._send(200, b'{"ok":true}', "application/json")
            if self.path == "/api/graphic/render":  # re-set the text on a graphic (no repainting)
                return self._graphic_render()
            if self.path in ("/api/image/edit", "/api/image/mask", "/api/video/plan", "/api/video/render",
                             "/api/video/export", "/api/video/models/default"):
                return self._media_api()
            if self.path.startswith("/api/image/models/") or self.path in ("/api/image/plan", "/api/image/paint"):
                return self._studio_api()
            if self.path.startswith("/api/image/"):
                return self._image_api()
            if self.path.startswith("/api/video/"):
                return self._video_api()
            if self.path.startswith("/api/audio/"):
                return self._audio_api()
            if self.path not in ("/api/ask", "/api/stream"):
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 4_000_000)))  # earlier turns can include whole pages
                q = body["question"].strip()[:20000]
                history = clean_history(body.get("history"))
                reply_to = body.get("reply_to")
                reply_to = reply_to if isinstance(reply_to, int) and history and 0 <= reply_to < len(history) else None
                image_mode = "plan" if body.get("image_mode") == "plan" else None
                effort = str(body.get("effort") or "")[:20] or None
                direction = body.get("direction") if isinstance(body.get("direction"), dict) else None
                force = str(body.get("force") or "")[:20] or None
                web = body.get("web")
                web = None if web is None else bool(web)
                attach = [str(x)[:20] for x in body.get("attachments", [])][:12]
                oracle._conv = {"id": re.sub(r"[^\w-]", "", str(body.get("conv_id") or ""))[:64] or None,
                                "private": bool(body.get("private")), "temporary": bool(body.get("temporary")),
                                "style_off": body.get("style") is False,
                                "space": re.sub(r"[^\w-]", "", str(body.get("space") or ""))[:40] or None}
                from . import conversation as _cv
                _cv.REQUEST["space"] = oracle._conv["space"]
                from . import taste
                taste.REQUEST["off"] = oracle._conv["style_off"]
            except Exception:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            if self.path == "/api/stream":
                return self._stream(q, web, attach, history, reply_to, image_mode, effort, direction, force)
            with lock:
                a = oracle.ask(q, web=web, effort=effort)
            self._send(200, json.dumps(result(q, a)).encode(), "application/json")

        def _voice_listen(self):
            """A recorded voice message -> its text (streams progress: the first use installs the engine)."""
            from . import voice
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 40_000_000)) or b"{}")
            except Exception:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                self._event("done", voice.listen_b64(body, lambda m: self._event("status", m)))
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                try:
                    self._event("error", str(e))
                except Exception:
                    pass

        def _schedules_api(self):
            from . import schedules
            if not self._same_origin():
                return self._send(403, b'{"error":"refused"}', "application/json")
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 20_000)) or b"{}")
                tid = str(body.get("id") or "")[:20]
                if self.path == "/api/schedules/delete":
                    schedules.delete(tid)
                elif self.path == "/api/schedules/update":
                    ch = {k: body[k] for k in ("enabled", "run_now") if k in body}
                    for k in ("name", "prompt"):
                        if isinstance(body.get(k), str) and body[k].strip():
                            ch[k] = body[k].strip()[:2000]
                    schedules.update(tid, **ch)
                elif self.path == "/api/schedules/add":
                    t, hint = schedules.from_text("watch" if body.get("watch") else "schedule",
                                                  str(body.get("text") or "")[:4000])
                    if t is None:
                        return self._send(400, json.dumps({"error": hint}).encode(), "application/json")
                else:
                    return self._send(404, b"not found", "text/plain")
            except ValueError as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            except Exception:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            return self._send(200, json.dumps(schedules.listing()).encode(), "application/json")

        def _image_file(self, name):
            from . import imagegen
            if not re.fullmatch(r"[\w.-]+\.png", name):
                return self._send(404, b"not found", "text/plain")
            f = imagegen.images_dir() / name
            if not f.is_file():
                return self._send(404, b"not found", "text/plain")
            self._send(200, f.read_bytes(), "image/png")

        def _video_file(self, name):
            from . import videogen
            if not re.fullmatch(r"[\w.-]+\.(mp4|jpg)", name):
                return self._send(404, b"not found", "text/plain")
            return self._ranged(videogen.videos_dir() / name)

        def _ranged(self, f, ctype=None):
            """Serves media with HTTP range support so players can seek."""
            if not f.is_file():
                return self._send(404, b"not found", "text/plain")
            ctype = ctype or {".mp4": "video/mp4", ".jpg": "image/jpeg", ".mp3": "audio/mpeg", ".wav": "audio/wav",
                              ".mid": "audio/midi"}[f.suffix]
            size = f.stat().st_size
            m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if not m or not ctype.startswith(("video/", "audio/")) or ctype == "audio/midi":
                return self._send(200, f.read_bytes(), ctype)
            start = int(m.group(1) or 0)
            end = min(int(m.group(2)) if m.group(2) else size - 1, size - 1)
            if start >= size:
                self.send_response(416); self.send_header("Content-Range", f"bytes */{size}"); self.end_headers()
                return
            with open(f, "rb") as fh:
                fh.seek(start)
                chunk = fh.read(end - start + 1)
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)

        def _audio_api(self):
            from . import music
            from .solvers.music import MusicSolver
            if self.path.startswith("/api/audio/mixdown"):  # the mixer's rendered WAV -> a new song file
                return self._mixdown()
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 200_000)))
            except Exception:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            if self.path == "/api/audio/rerender":  # another take, edited lyrics, or composed piece -> full song
                q = str(body.get("question", ""))[:2000]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    with lock:
                        if body.get("from_lyrics"):
                            a = MusicSolver(oracle.llm).from_lyrics(
                                str(body.get("lyrics", ""))[:8000], style=str(body.get("style") or "")[:300],
                                vocal=str(body.get("vocal") or "")[:40], length=body.get("length"),
                                quality=str(body.get("quality") or "standard"),
                                title=str(body.get("title") or "")[:80], on_status=lambda m: self._event("status", m))
                        else:
                          a = MusicSolver(oracle.llm).solve(
                            q, on_status=lambda m: self._event("status", m), mode=body.get("mode") or None,
                            tags=(str(body["tags"])[:1000] if body.get("tags") else None),
                            lyrics=(str(body["lyrics"])[:6000] if body.get("lyrics") else None),
                            duration=body.get("duration"), title=(str(body["title"])[:80] if body.get("title") else None),
                            quality=str(body.get("quality") or "")[:20])
                    self._event("answer", result(q, a))
                except jobs.Cancelled:
                    self._stopped()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            if self.path == "/api/audio/stems":  # split a song into instrument tracks for the mixer
                base = str(body.get("base", ""))
                tracks = [str(t) for t in (body.get("tracks") or [])][:12]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    if not re.fullmatch(r"[\w.-]+", base):
                        raise ValueError("no such song")
                    from . import songcpp
                    with lock:
                        out = songcpp.extract_stems(base, tracks, lambda m: self._event("status", m))
                    self._event("stems", out)
                except jobs.Cancelled:
                    self._stopped()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as e:
                    self._event("error", str(e)[:800])
                return
            base, ext = str(body.get("base", "")), str(body.get("ext", "mp3"))
            src = music.music_dir() / f"{base}.{ext}"
            if not re.fullmatch(r"[\w.-]+", base) or ext not in ("mp3", "wav", "mid") or not src.is_file():
                return self._send(404, b'{"error":"no such file"}', "application/json")
            if self.path == "/api/audio/save":
                home = Path.home()
                dest_dir = next((d for d in (home / "Music", home / "OneDrive" / "Music") if d.is_dir()), home) / "ORACLE"
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest_dir / src.name)
                return self._send(200, json.dumps({"path": str(dest_dir / src.name)}).encode(), "application/json")
            if self.path == "/api/audio/open":
                webbrowser.open(src.as_uri())
                return self._send(200, json.dumps({"path": str(src)}).encode(), "application/json")
            self._send(404, b"not found", "text/plain")

        def _mixdown(self):
            from . import music
            origin, host = self.headers.get("Origin"), self.headers.get("Host", "")
            ctype = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if ctype != "audio/wav" or (origin and origin not in (f"http://{host}", "null")):  # audio/wav needs a CORS preflight
                return self._send(403, b'{"error":"refused"}', "application/json")
            from urllib.parse import parse_qs, urlparse
            base = (parse_qs(urlparse(self.path).query).get("base") or [""])[0]
            n = int(self.headers.get("Content-Length", 0))
            if not re.fullmatch(r"[\w.-]+", base) or not 44 < n < 400_000_000:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            data = self.rfile.read(n)
            if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
                return self._send(400, b'{"error":"not a WAV file"}', "application/json")
            root = re.sub(r"\.(mix|stem)-[\w-]+$", "", base)
            new = f"{root}.mix-{time.strftime('%Y%m%d-%H%M%S')}"
            wav = music.music_dir() / f"{new}.wav"
            wav.write_bytes(data)
            try:
                music.to_mp3(wav, wav.with_suffix(".mp3"), level=False)
                import wave
                with wave.open(str(wav), "rb") as w:
                    dur = w.getnframes() / w.getframerate()
                out = {"base": new, "duration": round(dur, 1), "peaks": music.peaks(wav)}
            except Exception as e:
                return self._send(500, json.dumps({"error": str(e)[:500]}).encode(), "application/json")
            return self._send(200, json.dumps(out).encode(), "application/json")

        def _video_api(self):
            from . import imagegen, videogen
            from .solvers.video import VideoSolver
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 100_000)))
            except Exception:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            if self.path in ("/api/video/animate", "/api/video/retake"):
                init = None
                if self.path == "/api/video/animate":
                    name = str(body.get("image", ""))
                    init = imagegen.images_dir() / name
                    if not re.fullmatch(r"[\w.-]+\.png", name) or not init.is_file():
                        return self._send(404, b'{"error":"no such image"}', "application/json")
                q = str(body.get("question") or body.get("prompt") or "")[:2000]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    with lock:
                        a = VideoSolver(oracle.llm).solve(q, on_status=lambda m: self._event("status", m),
                                                          init_image=str(init) if init else None)
                    self._event("answer", result(q, a))
                except jobs.Cancelled:
                    self._stopped()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            name = str(body.get("file", ""))
            src = videogen.videos_dir() / name
            if not re.fullmatch(r"[\w.-]+\.mp4", name) or not src.is_file():
                return self._send(404, b'{"error":"no such video"}', "application/json")
            if self.path == "/api/video/save":
                home = Path.home()
                dest_dir = next((d for d in (home / "Videos", home / "Movies", home / "OneDrive" / "Videos")
                                 if d.is_dir()), home) / "ORACLE"
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest_dir / name)
                return self._send(200, json.dumps({"path": str(dest_dir / name)}).encode(), "application/json")
            if self.path == "/api/video/open":
                webbrowser.open(src.as_uri())
                return self._send(200, json.dumps({"path": str(src)}).encode(), "application/json")
            self._send(404, b"not found", "text/plain")

        def _updates_api(self):
            from . import updates
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 10_000)) or b"{}")
            except Exception:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            try:
                if self.path == "/api/updates/settings":
                    if isinstance(body.get("github_token"), str):
                        updates.set_github_token(body["github_token"])
                    updates.set_settings(body)
                    return self._send(200, json.dumps(updates.status()).encode(), "application/json")
                if self.path == "/api/updates/restart":  # install the downloaded update now and reopen
                    if lock.locked():
                        return self._send(409, b'{"error":"ORACLE is busy; try again when it has finished"}',
                                          "application/json")
                    ok = updates.install_staged(relaunch=True)
                    self._send(200, json.dumps({"ok": ok}).encode(), "application/json")
                    if ok:
                        threading.Timer(1.0, lambda: os._exit(0)).start()
                    return
                if self.path == "/api/cache/clear":
                    if lock.locked():
                        return self._send(409, b'{"error":"ORACLE is busy answering; try again when it has finished"}',
                                          "application/json")
                    from . import cachedump
                    return self._send(200, json.dumps(cachedump.clear()).encode(), "application/json")
                if self.path == "/api/updates/rollback-engine":
                    return self._send(200, json.dumps({"note": updates.roll_back_engine()}).encode(), "application/json")
            except updates.UpdateError as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            # checking and installing take a while: stream progress
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            say = lambda m: self._event("status", m)
            try:
                if self.path == "/api/updates/check":
                    self._event("done", updates.check_all(say))
                elif self.path == "/api/updates/apply":
                    if lock.locked():
                        raise updates.UpdateError("ORACLE is busy; the update will wait until it has finished")
                    with lock:
                        note = updates.apply(str(body.get("id", "")), say)
                    self._event("done", dict(updates.status(), note=note))
                elif self.path == "/api/updates/rollback-app":
                    self._event("done", dict(updates.status(), note=updates.roll_back_app(say)))
                else:
                    self._event("error", "unknown")
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                try:
                    self._event("error", str(e))
                except Exception:
                    pass

        def _graphic_render(self):
            from . import graphics, imagegen
            try:
                n = int(self.headers.get("Content-Length", 0))
                spec = dict(json.loads(self.rfile.read(min(n, 100_000))).get("graphic") or {})
                bg = imagegen.images_dir() / Path(str(spec.get("background", ""))).name
                if not re.fullmatch(r"graphic-bg-[\w.-]+\.png", bg.name) or not bg.is_file():
                    return self._send(404, b'{"error":"the background is no longer available"}', "application/json")
                out = imagegen.images_dir() / f"oracle-graphic-{graphics.stamp()}-{int(__import__('time').time() * 1000) % 100000}.png"
                used = graphics.render(bg, spec, out)
                used["background"] = bg.name
            except Exception as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            self._send(200, json.dumps({"file": out.name, "graphic": used}).encode(), "application/json")

        def _source_image(self, ref):
            """A picture ORACLE painted (file name) or one the user attached (upload id)."""
            from . import attachments as att, imagegen
            ref = str(ref or "")
            if re.fullmatch(r"[0-9a-f]{12}", ref):
                p = att.find(ref)
                return p if p and att.kind_of(p.name) == "image" else None
            p = imagegen.images_dir() / Path(ref).name
            return p if re.fullmatch(r"[\w.-]+\.png", p.name) and p.is_file() else None

        def _media_api(self):
            """Photo editing, the video studio, video models and video export."""
            from . import imageedit, imagegen, videogen
            from .solvers.image import EditSolver
            from .solvers.video import VideoSolver
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > 48 * 2**20:
                    return self._send(413, b'{"error":"too large"}', "application/json")
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            try:
                if self.path == "/api/video/models/default":
                    if "step_cache" in body:
                        from . import imagegen as _ig
                        sc = body.get("step_cache") or {}
                        for k in ("video", "pictures"):
                            if k in sc:
                                _ig.set_step_cache(k, bool(sc[k]))
                        return self._send(200, json.dumps(_ig.step_cache_settings()).encode(), "application/json")
                    if "hf_token" in body:
                        from . import imagegen as _ig
                        _ig.set_hf_token(str(body.get("hf_token") or ""))
                        return self._send(200, b'{"ok":true}', "application/json")
                    videogen.set_default(str(body.get("id")))
                    return self._send(200, b'{"ok":true}', "application/json")
                if self.path == "/api/video/export":
                    name = str(body.get("file", ""))
                    src = videogen.videos_dir() / name
                    if not re.fullmatch(r"[\w.-]+\.mp4", name) or not src.is_file():
                        return self._send(404, b'{"error":"no such video"}', "application/json")
                    with lock:
                        out = videogen.export(src, str(body.get("format", "h264")))
                    home = Path.home()
                    dest_dir = next((d for d in (home / "Videos", home / "Movies", home / "OneDrive" / "Videos")
                                     if d.is_dir()), home) / "ORACLE"
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(out, dest_dir / out.name)
                    return self._send(200, json.dumps({"path": str(dest_dir / out.name)}).encode(), "application/json")
                if self.path == "/api/video/plan":
                    init = self._source_image(body.get("image")) if body.get("image") else None
                    with lock:
                        st = VideoSolver(oracle.llm).plan(str(body.get("question", ""))[:4000],
                                                          init_image=str(init) if init else None,
                                                          model_id=body.get("model_id") or None,
                                                          base=body.get("base") if isinstance(body.get("base"), dict) else None)
                    return self._send(200, json.dumps(st).encode(), "application/json")
            except ImageError as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            # the rest take minutes: stream progress
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            say = lambda m: self._event("status", m)
            try:
                with lock:
                    if self.path == "/api/video/render":
                        st = dict(body.get("settings") or {})
                        init = st.get("init_image")
                        if init:
                            from . import attachments as att
                            if re.fullmatch(r"[0-9a-f]{12}", str(init)):
                                init = att.find(str(init)) or ""
                            p = Path(str(init)).resolve()
                            from . import attachments as att
                            ok = any(str(p).startswith(str(d.resolve())) for d in (imagegen.images_dir(), att.uploads_dir()))
                            st["init_image"] = str(p) if ok and p.is_file() else None
                        st["prompt"] = str(st.get("prompt", ""))[:4000]
                        a = VideoSolver(oracle.llm).render(st, on_status=say)
                        q = str(body.get("question") or st["prompt"])[:2000]
                    else:
                        src = self._source_image(body.get("image"))
                        if not src:
                            raise ImageError("that picture is no longer available")
                        if self.path == "/api/image/mask":
                            m = imageedit.select(src, str(body.get("target", "")), progress=say)
                            self._event("mask", {"file": m.name, "url": "/api/image/file/" + m.name})
                            return
                        q = str(body.get("question") or body.get("instruction") or body.get("prompt") or "")[:2000]
                        if body.get("mode") == "mask":
                            if body.get("mask_data"):
                                mask = imageedit.save_mask(str(body["mask_data"]))
                            else:
                                mask = self._source_image(body.get("mask"))
                            if not mask:
                                raise ImageError("mark the area to change first")
                            st = dict(body.get("settings") or {}, prompt=str(body.get("prompt", ""))[:4000],
                                      question=q)
                            a = EditSolver(oracle.llm).masked(st, src, mask, on_status=say)
                        else:
                            a = EditSolver(oracle.llm).solve(str(body.get("instruction", ""))[:2000], src,
                                                             on_status=say, seed=body.get("seed"),
                                                             quality={"large": "large", "small": "small"}.get(str(body.get("quality") or "")))
                self._event("answer", result(q, a))
            except jobs.Cancelled:
                self._stopped()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                try:
                    self._event("error", str(e))
                except Exception:
                    pass

        def _studio_api(self):
            """Image models (add / remove / default / Civitai key) and the image studio (plan, paint)."""
            from . import attachments as att, imagegen, imagemodels
            from .solvers.image import ImageSolver
            if self.path == "/api/image/models/upload":  # a .safetensors file picked in the window
                from urllib.parse import unquote
                n = int(self.headers.get("Content-Length", 0))
                name = att.safe_name(unquote(self.headers.get("X-Filename", "model.safetensors")))
                tmp = imagemodels.models_dir() / f".upload-{name}"
                try:
                    with open(tmp, "wb") as f:
                        left = n
                        while left > 0:
                            chunk = self.rfile.read(min(1 << 20, left))
                            if not chunk:
                                break
                            f.write(chunk); left -= len(chunk)
                    final = tmp.with_name(name)
                    tmp.replace(final)
                    out = imagemodels.add_file(final, move=True)
                except Exception as e:
                    tmp.unlink(missing_ok=True)
                    return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
                return self._send(200, json.dumps(out).encode(), "application/json")
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 1_000_000)) or b"{}")
            except Exception:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            if self.path in ("/api/image/models/add", "/api/image/paint"):  # long: stream progress
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    with lock:
                        if self.path == "/api/image/models/add":
                            out = imagemodels.add_from_url(str(body.get("url", "")), progress=lambda m: self._event("status", m))
                            self._event("done", out)
                        else:
                            st = dict(body.get("settings") or {})
                            init = st.get("init_image")
                            if init:  # only pictures ORACLE painted or the user attached
                                from . import attachments as att
                                if re.fullmatch(r"[0-9a-f]{12}", str(init)):
                                    init = att.find(str(init)) or ""
                                p = Path(str(init)).resolve()
                                ok = any(str(p).startswith(str(d.resolve())) for d in (imagegen.images_dir(), att.uploads_dir()))
                                st["init_image"] = str(p) if ok and p.is_file() else None
                            st["prompt"] = str(st.get("prompt", ""))[:4000]
                            st["negative"] = str(st.get("negative", ""))[:2000]
                            a = ImageSolver(oracle.llm).paint(st, on_status=lambda m: self._event("status", m))
                            self._event("answer", result(str(body.get("question") or st.get("question") or st["prompt"])[:2000], a))
                except jobs.Cancelled:
                    self._stopped()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as e:
                    try:
                        self._event("error", str(e))
                    except Exception:
                        pass
                return
            try:
                if self.path == "/api/image/plan":
                    with lock:
                        st = ImageSolver(oracle.llm).plan(str(body.get("question", ""))[:4000],
                                                          model_id=body.get("model_id") or None,
                                                          base=body.get("base") if isinstance(body.get("base"), dict) else None)
                    out = st
                elif self.path == "/api/image/models/default":
                    imagemodels.set_default(str(body.get("id"))); out = {"ok": True}
                elif self.path == "/api/image/models/remove":
                    imagemodels.remove(str(body.get("id")), str(body.get("kind", "model"))); out = {"ok": True}
                elif self.path == "/api/image/models/preset":
                    imagemodels.set_preset(str(body.get("id")), str(body.get("preset"))); out = {"ok": True}
                elif self.path == "/api/image/models/rescan":
                    out = {"added": imagemodels.rescan()}
                elif self.path == "/api/image/models/token":
                    imagemodels.set_civitai_token(str(body.get("civitai", ""))[:200]); out = {"ok": True}
                elif self.path == "/api/image/models/open":
                    webbrowser.open(imagemodels.models_dir().as_uri()); out = {"ok": True}
                else:
                    return self._send(404, b"not found", "text/plain")
            except imagemodels.ModelError as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            self._send(200, json.dumps(out).encode(), "application/json")

        def _image_api(self):
            from . import imagegen
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 100_000)))
            except Exception:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            if self.path == "/api/image/generate":  # variations: same prompt, new seed (streamed progress)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    with lock:  # painted and finished like the first picture: face references, fix faces, upscale
                        from .solvers.image import ImageSolver
                        st = vary_settings(body)
                        sent = []  # each picture goes to the page as soon as it's done (batches are shared)
                        a = ImageSolver(oracle.llm).paint(st, on_status=lambda m: self._event("status", m),
                                                          on_image=lambda im: (sent.append(1), self._event("image", im)))
                    imgs = a.meta.get("images") or []
                    if not imgs:
                        raise RuntimeError(a.answer.replace("I couldn't paint that: ", "") or "nothing was painted")
                    if not sent:
                        self._event("image", imgs[-1])
                except jobs.Cancelled:
                    self._stopped()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as e:
                    self._event("error", str(e))
                return
            name = str(body.get("file", ""))
            src = imagegen.images_dir() / name
            if not re.fullmatch(r"[\w.-]+\.png", name) or not src.is_file():
                return self._send(404, b'{"error":"no such image"}', "application/json")
            if self.path == "/api/image/enhance":  # fix faces / upscale one picture (streamed progress)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    from . import enhance
                    say = lambda m: self._event("status", m)
                    st = body.get("settings") if isinstance(body.get("settings"), dict) else {}
                    with lock:
                        if body.get("op") == "upscale":
                            out = enhance.upscale(src, int(body.get("scale") or 2), say)
                            info = {"upscaled": int(body.get("scale") or 2), "width": out["width"], "height": out["height"]}
                        elif body.get("edited"):  # edited photos: repair each face with the instruction editor
                            out = enhance.repair_faces(src, say, instruction=str(body.get("hint") or "")[:300])
                            if not out["faces"]:
                                self._event("error", "I couldn't find a face in this picture")
                                return
                            info = {"faces": out["faces"]}
                        else:
                            out = enhance.fix_faces(src, str(body.get("prompt") or "")[:4000],
                                                    str(body.get("negative") or "")[:2000], st, say)
                            if not out["faces"]:
                                self._event("error", "I couldn't find a face in this picture")
                                return
                            info = {"faces": out["faces"]}
                    self._event("image", dict({"file": Path(out["path"]).name, "seed": body.get("seed")}, **info))
                except jobs.Cancelled:
                    self._stopped()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as e:
                    self._event("error", str(e))
                return
            if self.path == "/api/image/save":
                home = Path.home()
                dest_dir = next((d for d in (home / "Pictures", home / "OneDrive" / "Pictures") if d.is_dir()), home) / "ORACLE"
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest = dest_dir / name
                shutil.copy2(src, dest)
                if name.startswith("oracle-graphic-"):  # thumbnails: also a JPG under YouTube's 2 MB limit
                    from PIL import Image
                    im = Image.open(src).convert("RGB")
                    jpg = dest.with_suffix(".jpg")
                    for q in (95, 90, 85, 80, 70):
                        im.save(jpg, quality=q, optimize=True, progressive=True)
                        if jpg.stat().st_size < 2 * 2**20:
                            break
                    dest = jpg
                return self._send(200, json.dumps({"path": str(dest)}).encode(), "application/json")
            if self.path == "/api/image/open":
                webbrowser.open(src.as_uri())
                return self._send(200, json.dumps({"path": str(src)}).encode(), "application/json")
            self._send(404, b"not found", "text/plain")

        def _same_origin(self) -> bool:
            """Only ORACLE's own window may publish or connect accounts: a web page in your browser could otherwise
            POST here. JSON requests from other sites need a CORS preflight this server never grants, and the
            Origin header (when sent) must be this server."""
            ctype = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
            origin = self.headers.get("Origin")
            host = self.headers.get("Host", "")
            return ctype == "application/json" and (not origin or origin in (f"http://{host}", "null"))

        def _connections_api(self):
            from . import connections as cn
            if not self._same_origin():
                return self._send(403, b'{"error":"refused: not from the ORACLE window"}', "application/json")
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 4_000_000)) or b"{}")
            except Exception:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            try:
                p = self.path
                if p == "/api/connections/github":
                    out = cn.github_connect(str(body.get("token", "")))
                elif p == "/api/connections/github/disconnect":
                    cn.github_disconnect(); out = {"ok": True}
                elif p == "/api/connections/google/setup":
                    cn.google_setup(str(body.get("client_id", "")), str(body.get("client_secret", ""))); out = {"ok": True}
                elif p == "/api/connections/google/connect":
                    host = self.headers.get("Host", "127.0.0.1")
                    url = cn.google_auth_url(f"http://{host}/api/google/callback", read=bool(body.get("read")))
                    webbrowser.open(url)
                    out = {"url": url}
                elif p == "/api/connections/google/search":
                    q, n = str(body.get("q", ""))[:300], int(body.get("n") or 25)
                    out = {"items": cn.gmail_search(q, n) if body.get("source") == "gmail" else cn.drive_search(q, n)}
                elif p == "/api/connections/google/import":
                    import io
                    from . import attachments
                    got = []
                    for it in (body.get("items") or [])[:40]:
                        src, iid = str(it.get("source", "")), str(it.get("id", ""))
                        files = cn.gmail_fetch(iid, bool(body.get("attachments", True))) if src == "gmail" else [cn.drive_fetch(iid)]
                        for name, data in files:
                            got.append(attachments.save(name, io.BytesIO(data), len(data)))
                    out = {"uploads": got}
                elif p == "/api/connections/google/disconnect":
                    cn.google_disconnect(); out = {"ok": True}
                elif p == "/api/share/github":
                    out = self._share_github(body)
                elif p == "/api/share/drive":
                    out = self._share_drive(body)
                else:
                    return self._send(404, b"not found", "text/plain")
            except cn.ConnectionError_ as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            except Exception as e:
                return self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), "application/json")
            out = out if isinstance(out, dict) else {"ok": True}
            out["status"] = cn.status()
            self._send(200, json.dumps(out).encode(), "application/json")

        def _share_github(self, body):
            from . import connections as cn, projects
            kind, name = body.get("kind"), str(body.get("name") or "oracle")[:100]
            private, pages = bool(body.get("private", True)), bool(body.get("pages", False))
            desc = str(body.get("description") or "Made with ORACLE")[:300]
            if kind == "project":
                pid = str(body.get("id", ""))
                files = dict(projects.load(pid))
                for lib in projects.summary(pid)["libs"]:
                    for rel in projects.LIBS[lib]["files"]:
                        files[f"vendor/{rel}"] = (projects.vendor_dir() / rel).read_bytes()
                files.setdefault("README.md", f"# {name}\n\n{desc}\n\nOpen `index.html` in a browser.\n")
                return cn.publish_repo(files, name, desc, private, pages)
            if kind == "design":
                html = str(body.get("html", ""))[:3_000_000]
                return cn.publish_repo({"index.html": html, "README.md": f"# {name}\n\n{desc}\n"}, name, desc,
                                       private, pages)
            if kind == "code":
                ext = {"python": "py", "javascript": "js", "typescript": "ts", "html": "html", "css": "css",
                       "rust": "rs", "go": "go", "java": "java", "c": "c", "cpp": "cpp", "csharp": "cs", "ruby": "rb",
                       "php": "php", "bash": "sh", "sql": "sql"}.get(str(body.get("lang", "")).lower(), "txt")
                return cn.publish_gist({f"{re.sub(r'[^A-Za-z0-9_-]+', '_', name)[:40] or 'main'}.{ext}":
                                        str(body.get("text", ""))[:900_000]}, desc, public=not private)
            raise cn.ConnectionError_("nothing to publish")

        def _share_drive(self, body):
            from . import connections as cn, imagegen, music, projects, videogen
            kind, title = body.get("kind"), (str(body.get("title") or "ORACLE").strip() or "ORACLE")[:120]
            if kind in ("image", "video"):
                name = Path(str(body.get("file", ""))).name
                d = imagegen.images_dir() if kind == "image" else videogen.videos_dir()
                f = d / name
                if not re.fullmatch(r"[\w.-]+\.(png|mp4)", name) or not f.is_file():
                    raise cn.ConnectionError_("that file is no longer available")
                return cn.drive_upload(f.read_bytes(), name, "image/png" if kind == "image" else "video/mp4")
            if kind == "audio":
                base, ext = str(body.get("base", "")), str(body.get("ext", "mp3"))
                f = music.music_dir() / f"{base}.{ext}"
                if not re.fullmatch(r"[\w.-]+", base) or ext not in ("mp3", "wav", "mid") or not f.is_file():
                    raise cn.ConnectionError_("that file is no longer available")
                return cn.drive_upload(f.read_bytes(), f.name, {"mp3": "audio/mpeg", "wav": "audio/wav",
                                                               "mid": "audio/midi"}[ext])
            if kind == "design":
                return cn.drive_upload(str(body.get("html", "")).encode(), f"{title}.html", "text/html")
            if kind == "project":
                z = projects.export_zip(str(body.get("id", "")))
                return cn.drive_upload(z.read_bytes(), z.name, "application/zip")
            if kind == "answer":
                return cn.drive_upload(str(body.get("text", "")).encode(), title, "text/markdown", as_doc=True)
            raise cn.ConnectionError_("nothing to save")

        def _spaces_api(self):
            from . import spaces
            if not self._same_origin():
                return self._send(403, b'{"error":"refused"}', "application/json")
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 200_000)) or b"{}")
                act = body.get("action")
                if act == "save":
                    out = {"space": spaces.save(body.get("id"), body.get("name"), body.get("instructions"))}
                elif act == "delete":
                    out = {"ok": spaces.delete(body.get("id"))}
                else:
                    return self._send(400, b'{"error":"unknown action"}', "application/json")
                out["spaces"] = spaces.listing()
            except ValueError as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            except Exception:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            return self._send(200, json.dumps(out).encode(), "application/json")

        def _projects_api(self):
            from . import projects
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 200_000)) or b"{}")
                pid = str(body.get("id", ""))
                projects.project_dir(pid)
            except Exception:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            try:
                if self.path == "/api/projects/fix":
                    issues = [str(i)[:500] for i in body.get("issues", [])][:40]
                    model = oracle.coding_model(None)
                    if not model:
                        return self._send(400, b'{"error":"no coding model"}', "application/json")
                    with lock:
                        out = projects.ProjectSolver(oracle.llm, model).change(
                            pid, "Automated tests of the running project (at 375px, 768px and 1280px, including "
                            "clicking every control, submitting forms and driving the canvas with keys and the "
                            "mouse) found these problems:\n" + "\n".join(f"- {i}" for i in issues)
                            + "\n\nFix every problem while keeping the design and gameplay intent.",
                            str(body.get("question", ""))[:5000])
                elif self.path == "/api/projects/files":
                    out = {"files": projects.load(pid), "project": projects.summary(pid)}
                elif self.path == "/api/projects/save":
                    p = projects.export_folder(pid)
                    out = {"path": str(p)}
                elif self.path == "/api/projects/zip":
                    out = {"path": str(projects.export_zip(pid))}
                elif self.path == "/api/projects/open":
                    host = self.headers.get("Host", "127.0.0.1")
                    webbrowser.open(f"http://{host}/api/project/{pid}/index.html")
                    out = {"ok": True}
                else:
                    return self._send(404, b"not found", "text/plain")
            except Exception as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            self._send(200, json.dumps(out).encode(), "application/json")

        def _design_api(self):
            from .solvers.design import save_design
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 4_000_000)))
                html = str(body.get("html", ""))[:2_000_000]
            except Exception:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            if self.path == "/api/design/fix":
                issues = [str(i)[:500] for i in body.get("issues", [])][:40]
                with lock:
                    out = oracle.fix_design(str(body.get("question", ""))[:5000], html, issues)
            elif self.path in ("/api/design/save", "/api/design/open"):
                path = save_design(html, str(body.get("question", "design")))
                if self.path == "/api/design/open":
                    webbrowser.open(path.as_uri())
                out = {"path": str(path), "folder": str(path.parent)}
            else:
                return self._send(404, b"not found", "text/plain")
            self._send(200, json.dumps(out).encode(), "application/json")

        def _speed_api(self):
            """The speed test, loading the language model ahead of a question, and the small helper model."""
            from . import devices
            if not self._same_origin():
                return self._send(403, b'{"error":"refused"}', "application/json")
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 10_000)) or b"{}")
            except Exception:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            if self.path == "/api/warm":  # typing has started: load the model now, unless something is working
                if lock.locked() or jobs.any_active() or not oracle.llm:
                    return self._send(200, b'{"warmed":false}', "application/json")
                import threading as _th

                def _go():
                    try:
                        from .solvers import llm as _llm
                        if not lock.locked() and not jobs.any_active():
                            _llm.warm(oracle.llm.model, oracle.llm.host)
                    except Exception:
                        pass
                _th.Thread(target=_go, daemon=True).start()
                return self._send(200, b'{"warmed":true}', "application/json")
            if self.path == "/api/helper" and "setting" in body:
                try:
                    devices.set_helper(str(body["setting"]))
                except ValueError as e:
                    return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
                return self._send(200, json.dumps(devices.info()).encode(), "application/json")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                if lock.locked():
                    return self._event("error", "ORACLE is busy; try again when it has finished")
                with lock:
                    if self.path == "/api/comfy/editor":  # ComfyUI's own node editor, in the browser
                        from . import comfy
                        url = comfy.start(lambda m: self._event("status", m))
                        webbrowser.open(url)
                        self._event("done", {"url": url})
                    elif self.path == "/api/comfy/setup":  # build the ComfyUI picture engine
                        from . import comfy
                        comfy.install(lambda m: self._event("status", m))
                        self._event("done", devices.info())
                    elif self.path == "/api/adult/writer":  # download the uncensored writing model
                        from . import adult
                        adult.ensure_writer(lambda m: self._event("status", m))
                        devices._tags_cache["t"] = 0.0
                        self._event("done", devices.info())
                    elif self.path == "/api/helper":  # download the helper model
                        setup.pull_model(devices.HELPER_MODEL, lambda m: self._event("status", m))
                        devices._tags_cache["t"] = 0.0
                        self._event("done", devices.info())
                    else:
                        from . import benchmark
                        self._event("done", benchmark.run(oracle.llm, picture=bool(body.get("picture")), video=bool(body.get("video")),
                                                          progress=lambda m: self._event("status", m)))
            except jobs.Cancelled:
                self._stopped()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                try:
                    self._event("error", str(e)[:500])
                except Exception:
                    pass

        def _stopped(self):
            try:
                self._event("stopped", {"message": "Stopped."})
            except Exception:
                pass

        def _event(self, kind, data):
            if kind == "status":
                from . import activity
                activity.status(data)
            try:
                self.wfile.write(f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                job = jobs.current()
                if job:  # nobody is listening any more: stop this request's work
                    job.event.set()
                raise jobs.Cancelled("the window disconnected")

        def _taste_api(self):
            from . import taste, attachments as att
            if not self._same_origin():
                return self._send(403, b'{"error":"refused"}', "application/json")
            try:
                n = int(self.headers.get("Content-Length", 0))
                b = json.loads(self.rfile.read(min(n, 100_000)) or b"{}")
                act = b.get("action")
                if act == "tier":
                    taste.set_tier(str(b.get("tier")))
                    for pr in taste.profiles():  # a higher tier: the vision model reads the examples too
                        taste.analyse_soon(pr["id"], oracle.llm)
                elif act == "create":
                    taste.create(str(b.get("name") or ""), str(b.get("use") or "graphics"))
                elif act == "use":
                    taste.set_use(b.get("id"), str(b.get("use") or ""))
                elif act == "site":
                    if not taste.enabled():
                        raise ValueError("turn the taste engine on first")
                    taste.add_site(b.get("id"), str(b.get("url") or ""))
                    taste.analyse_soon(b.get("id"), oracle.llm)
                elif act == "rename":
                    taste.rename(b.get("id"), str(b.get("name") or ""))
                elif act == "notes":
                    taste.set_notes(b.get("id"), str(b.get("notes") or ""))
                elif act == "delete":
                    taste.delete(b.get("id"))
                elif act == "active":
                    taste.set_active(b.get("id") or "", b.get("use"))
                elif act == "add":
                    if not taste.enabled():
                        raise ValueError("turn the taste engine on first")
                    errs = []
                    for aid in (b.get("uploads") or [])[:MAX_ADD]:
                        f = att.find(str(aid))
                        if not f:
                            continue
                        try:
                            taste.add_example(b.get("id"), f)
                        except ValueError as e:
                            errs.append(str(e))
                    taste.analyse_soon(b.get("id"), oracle.llm)
                    if errs:
                        out = taste.status()
                        out["errors"] = errs
                        return self._send(200, json.dumps(out).encode(), "application/json")
                elif act == "remove":
                    taste.remove_example(b.get("id"), str(b.get("example") or ""))
                elif act in ("rate", "pick", "download"):
                    from . import imagegen
                    pid = b.get("id") or taste.settings()["active"]
                    if not pid or not taste.load(pid):
                        raise ValueError("no style to learn into")

                    def pic(name):
                        f = imagegen.images_dir() / Path(str(name or "")).name
                        if not f.is_file():
                            raise ValueError("that picture is gone")
                        return f
                    if act == "rate":
                        taste.feedback(pid, pic(b.get("file")), int(b.get("vote") or 0), "rate")
                    elif act == "download":
                        taste.feedback(pid, pic(b.get("file")), 1, "download")
                    else:
                        taste.feedback(pid, pic(b.get("file")), 1, "pick")
                        for o in (b.get("others") or [])[:6]:
                            try:
                                taste.feedback(pid, pic(o), -1, "pass")
                            except ValueError:
                                pass
                elif act in ("train", "resume", "pause", "cancel_train", "forget_train", "lora_weight"):
                    from . import taste_train as tt
                    pid = b.get("id")
                    {"train": lambda: tt.start(pid), "resume": lambda: tt.start(pid, resume=True),
                     "pause": lambda: tt.pause(pid), "cancel_train": lambda: tt.cancel(pid),
                     "forget_train": lambda: tt.forget(pid),
                     "lora_weight": lambda: tt.set_weight(pid, float(b.get("weight") or 0.8))}[act]()
                elif act == "undo":
                    taste.undo(b.get("id"))
                elif act == "auto":
                    taste.set_auto(b.get("id"), bool(b.get("on")))
                elif act == "options":
                    taste.set_options(b.get("variants"), b.get("critic"), b.get("fix_faces"), b.get("upscale"))
                elif act == "reanalyse":
                    pr = taste.load(b.get("id"))
                    if pr:
                        for e in pr["examples"]:
                            e.update(status="waiting", pixels=None, vision=None, error="")
                        taste._write(pr)
                        taste.analyse_soon(pr["id"], oracle.llm)
                else:
                    raise ValueError("unknown action")
            except ValueError as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            return self._send(200, json.dumps(taste.status()).encode(), "application/json")

        def _library_api(self):
            from . import library
            if not self._same_origin():
                return self._send(403, b'{"error":"refused"}', "application/json")
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 8_000_000)) or b"{}")
                if self.path == "/api/convs/save":
                    turns = body.get("turns") if isinstance(body.get("turns"), list) else []
                    library.save_conversation(str(body.get("id")), str(body.get("title") or "")[:300], turns[:500],
                                              bool(body.get("private")), body.get("updated"),
                                              str(body.get("device") or ""), body.get("created"),
                                              str(body.get("space") or "") or None)
                    out = {"ok": True}
                elif self.path == "/api/convs/delete":
                    library.delete_conversation(body.get("id"), everything=bool(body.get("all")))
                    out = {"ok": True}
                elif self.path == "/api/convs/handoff":
                    turns = body.get("turns") if isinstance(body.get("turns"), list) else []
                    llm = oracle.llm
                    with lock:
                        if llm is not None and oracle.auto_setup and not llm.available():
                            from . import setup as _s
                            _s.ensure_llm(llm.model)
                        out = {"brief": library.handoff(str(body.get("title") or ""), turns[:500], llm)}
                elif self.path == "/api/library/settings":
                    library.set_memory(bool(body.get("memory")))
                    out = library.status()
                elif self.path == "/api/library/rescan":
                    library.index_soon()
                    out = library.status()
                elif self.path == "/api/library/open":
                    webbrowser.open(library.lib_dir().as_uri())
                    out = {"ok": True}
                else:
                    return self._send(404, b"not found", "text/plain")
            except ValueError as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            return self._send(200, json.dumps(out).encode(), "application/json")

        def _code_get(self):
            from urllib.parse import parse_qs, unquote, urlsplit
            from . import codespace as cs
            u = urlsplit(self.path)
            if u.path.startswith("/api/code/raw/"):  # the Preview tab: the project's own files, sandboxed
                parts = u.path.split("/", 5)  # '', api, code, raw, <ws>, <path>
                try:
                    data, ctype = cs.raw(unquote(parts[4]), unquote(parts[5]) if len(parts) > 5 else "")
                except (cs.CodeError, IndexError) as e:
                    return self._send(404, str(e).encode(), "text/plain")
                self.send_response(200)
                self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text/") else ""))
                self.send_header("Content-Security-Policy", "sandbox allow-scripts allow-forms allow-modals allow-popups")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            qs = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/api/code/workspaces":
                    out = {"workspaces": cs.workspaces(), "git": bool(cs.git())}
                elif u.path == "/api/code/repos":
                    out = {"repos": cs.github_repos()}
                elif u.path == "/api/code/tree":
                    out = cs.tree(qs.get("ws", ""))
                elif u.path == "/api/code/file":
                    out = cs.read(qs.get("ws", ""), qs.get("path", ""))
                elif u.path == "/api/code/preview":
                    out = {"entry": cs.preview_entry(qs.get("ws", ""))}
                elif u.path == "/api/code/changes":
                    from . import codeagent
                    out = {"changes": codeagent.changes(qs.get("ws", ""))}
                elif u.path == "/api/code/git":
                    from . import codegit
                    out = codegit.status(qs.get("ws", ""))
                elif u.path == "/api/code/issues":
                    from . import codegit
                    out = {"issues": codegit.issues(qs.get("ws", ""))}
                elif u.path == "/api/code/runs":
                    from . import codeagent
                    out = {"runs": codeagent.runs(qs.get("ws", "")), "settings": codeagent.settings(qs.get("ws", ""))}
                else:
                    return self._send(404, b"not found", "text/plain")
            except cs.CodeError as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            except Exception as e:
                return self._send(502, json.dumps({"error": str(e)[:300]}).encode(), "application/json")
            return self._send(200, json.dumps(out).encode(), "application/json")

        def _code_post(self):
            from . import codeagent, codespace as cs
            if not self._same_origin():
                return self._send(403, b'{"error":"refused"}', "application/json")
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 4_000_000)) or b"{}")
                if self.path == "/api/code/agent":
                    return self._code_agent(body)
                if self.path == "/api/agent/run":
                    return self._agent(body)
                if self.path == "/api/agent/input":
                    from . import agent
                    return self._send(200, json.dumps(agent.live_input(body)).encode(), "application/json")
                if self.path == "/api/agent/answer":
                    from . import agent
                    return self._send(200, json.dumps({"ok": agent.answer_approval(
                        str(body.get("id", "")), bool(body.get("allow")), str(body.get("text", "")))}).encode(),
                        "application/json")
                if self.path == "/api/code/approve":
                    ok = codeagent.answer_approval(str(body.get("id", "")), bool(body.get("allow")), bool(body.get("always")))
                    out = {"ok": ok}
                elif self.path == "/api/code/keep":
                    codeagent.keep(str(body.get("ws", "")), body.get("path") or None)
                    out = {"changes": codeagent.changes(str(body.get("ws", "")))}
                elif self.path == "/api/code/undo":
                    codeagent.undo(str(body.get("ws", "")), body.get("path") or None)
                    out = {"changes": codeagent.changes(str(body.get("ws", "")))}
                elif self.path == "/api/code/settings":
                    cs.get(str(body.get("ws", "")))
                    out = codeagent.set_settings(str(body.get("ws", "")), auto_run=bool(body.get("auto_run")))
                elif self.path == "/api/code/draft":
                    from . import codegit
                    issue = body.get("issue") if isinstance(body.get("issue"), dict) else None
                    with lock:
                        llm = oracle.llm if oracle.llm is not None and oracle.llm.available() else None
                        model = oracle.coding_model() if llm else None
                        out = codegit.draft(str(body.get("ws", "")), llm, model, issue)
                elif self.path == "/api/code/publish":
                    from . import codegit
                    with lock:
                        out = codegit.publish(str(body.get("ws", "")), str(body.get("branch", "")),
                                              str(body.get("message", "")), bool(body.get("pr", True)),
                                              str(body.get("title", "")), str(body.get("body", "")))
                elif self.path == "/api/code/open":
                    with lock:
                        out = cs.open_github(str(body.get("repo", "")), body.get("branch") or None)
                elif self.path == "/api/code/open-local":
                    out = cs.open_local(str(body.get("path", "")))
                elif self.path == "/api/code/new":
                    out = cs.new_project(str(body.get("name") or cs.name_for(str(body.get("task", "")))))
                elif self.path == "/api/code/delete":
                    with lock:
                        out = cs.delete_project(str(body.get("id", "")))
                elif self.path == "/api/code/close":
                    cs.close(str(body.get("id", "")), bool(body.get("delete")))
                    out = {"ok": True}
                else:
                    return self._send(404, b"not found", "text/plain")
            except cs.CodeError as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            except Exception as e:
                return self._send(502, json.dumps({"error": str(e)[:300]}).encode(), "application/json")
            return self._send(200, json.dumps(out).encode(), "application/json")

        def _agent(self, body):
            """/agent: ORACLE does a task on its own (browser, search, Python, files), a reconnectable job."""
            from urllib.parse import quote
            from . import agent, streams
            task = str(body.get("task", "")).strip()[:20000]
            effort = str(body.get("effort") or "think")
            history = clean_history(body.get("history"))
            if not task:
                return self._send(400, b'{"error":"say what to do"}', "application/json")

            def work(emit):
                if oracle.llm is None:
                    raise RuntimeError("the agent needs the local language model, which is turned off")
                emit("status", "loading the language model")
                from . import setup
                model = oracle.llm.model
                if oracle.auto_setup:
                    setup.ensure_llm(model, lambda m: emit("status", m))
                if not oracle.llm.available():
                    raise RuntimeError("no language model is available")
                emit("status", f"working with {model}")
                lvl = {"instant": "instant", "deep": "deep"}.get(effort, "think")
                if body.get("mode") == "desktop":
                    from . import desktop
                    from .solvers.vision import VisionSolver
                    vm = VisionSolver(oracle.llm, oracle.auto_setup).model(lambda m: emit("status", m))
                    res = desktop.run(task, oracle.llm, vm, emit, history, lvl)
                else:
                    res = agent.run(task, oracle.llm, model, emit, history, lvl)
                body_md = res["summary"]
                if res["files"]:
                    body_md += "\n\n**Saved:** " + ", ".join(
                        f"[{f}](/api/agent/file/{quote(f)})" for f in res["files"])
                a = Answer(body_md, f"agent:{model}", 0.75, [f"{res['steps']} steps"], format="markdown",
                           meta={"kind": "likely", "agent": {"files": res["files"], "steps": res["steps"]}})
                emit("answer", result(task, a))
            job = streams.start(work, lock)
            return self._pipe(job, 0, announce=True)

        def _code_agent(self, body):
            """The coding agent works on a task in a project: a reconnectable job (like questions)."""
            from . import codeagent, codespace as cs, streams
            ws, task = str(body.get("ws", "")), str(body.get("task", "")).strip()[:20000]
            effort = str(body.get("effort") or "think")
            history = clean_history(body.get("history"))
            try:
                w = cs.get(ws)
            except cs.CodeError as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            if not task:
                return self._send(400, b'{"error":"say what to do"}', "application/json")

            def work(emit):
                if oracle.llm is None:
                    raise RuntimeError("the coding agent needs the local language model, which is turned off")
                emit("status", "loading the coding model")
                model = oracle.coding_model(lambda m: emit("status", m))
                if not model:
                    raise RuntimeError("no language model is available to code with")
                emit("status", f"working in {w['name']} with {model}")
                res = codeagent.run(ws, task, oracle.llm, model, emit, history,
                                    {"instant": "instant", "deep": "deep"}.get(effort, "think"))
                changed = res["changed"]
                entry = cs.preview_entry(ws) if changed else None
                if changed:
                    emit("status", "writing up what I did")
                msg = codeagent.compose(oracle.llm, model, task, res, entry)
                checks = res.get("checks") or {}
                a = Answer(msg["text"], f"code-agent:{model}", 0.8, [f"{res['steps']} steps in {w['name']}"],
                           format="markdown", meta={"kind": "likely", "code": {
                               "ws": ws, "changed": changed, "steps": res["steps"], "entry": entry,
                               "suggestions": msg["suggestions"], "reply": bool(res.get("reply")),
                               "checked": bool(checks.get("ok")), "issues": checks.get("issues", [])[:12]}})
                emit("answer", result(task, a))
            job = streams.start(work, lock)
            return self._pipe(job, 0, announce=True)

        def _detached(self):
            """Run this POST's normal handling on its own thread (as a stoppable job), catching what it writes.
            A progress stream becomes a reconnectable job (/api/stream/<id>?from=N), like questions; a plain
            reply (an error, a quick answer) is passed through as it is."""
            import io
            from . import streams
            real = self.wfile
            n = int(self.headers.get("Content-Length", 0) or 0)
            self.rfile = io.BytesIO(self.rfile.read(min(n, 50_000_000)))
            meta = {"code": 200, "headers": [], "ready": threading.Event()}

            class Capture:
                closed = False

                def __init__(self):
                    self.buf, self.raw, self.emit = b"", [], None

                def close(self):
                    pass

                def write(self, b):
                    if "event-stream" not in dict(meta["headers"]).get("Content-Type", ""):
                        self.raw.append(bytes(b))
                        return len(b)
                    self.buf += bytes(b)
                    while b"\n\n" in self.buf:
                        blk, self.buf = self.buf.split(b"\n\n", 1)
                        lines = blk.decode("utf-8", "replace").splitlines()
                        ev = next((l[7:] for l in lines if l.startswith("event: ")), None)
                        data = next((l[6:] for l in lines if l.startswith("data: ")), "null")
                        if ev:
                            try:
                                self.emit(ev, json.loads(data))
                            except ValueError:
                                self.emit(ev, data)
                    return len(b)

                def flush(self):
                    pass
            cap = Capture()

            def work(emit):
                cap.emit = emit
                self.wfile = cap
                self.send_response = lambda code, message=None: meta.update(code=code)
                self.send_header = lambda k, v: meta["headers"].append((k, str(v)))
                self.end_headers = lambda: meta["ready"].set()
                try:
                    self._post()
                finally:
                    meta["ready"].set()
            job = streams.start(work)
            meta["ready"].wait()
            for name in ("send_response", "send_header", "end_headers"):
                self.__dict__.pop(name, None)  # this thread answers the browser with the real methods
            self.close_connection = True
            heads = dict(meta["headers"])
            if "event-stream" in heads.get("Content-Type", ""):
                return self._pipe(job, 0, announce=True, out=real)
            while not job.done:  # a plain reply: wait for all of it
                job.read(len(job.events), 1.0)
            try:
                body = b"".join(cap.raw)
                real.write(f"HTTP/1.1 {meta['code']} OK\r\n".encode())
                for k, v in meta["headers"]:
                    if k.lower() not in ("content-length", "connection"):
                        real.write(f"{k}: {v}\r\n".encode())
                real.write(f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
                real.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _stream(self, q, web=None, attach=None, history=None, reply_to=None, image_mode=None, effort=None,
                    direction=None, force=None):
            """The question runs as its own job (streams.py): a dropped connection doesn't stop it, and the page
            can reconnect to /api/stream/<id>?from=N. Only Stop (/api/cancel) stops it."""
            from . import streams
            conv = dict(getattr(oracle, "_conv", None) or {})

            def work(emit):
                oracle._conv = conv
                from . import taste, activity
                activity.set_task(("Answering: " if not str(q).startswith("/") else "Running ") + str(q)[:90],
                                  "phone or other device" if remote else "this PC")
                taste.REQUEST["off"] = bool(conv.get("style_off"))
                a = oracle.ask(q, on_token=lambda t: emit("token", t), on_status=lambda m: emit("status", m), web=web,
                               attachments=attach, history=history, reply_to=reply_to, image_mode=image_mode,
                               effort=effort, direction=direction, force=force)
                emit("answer", result(q, a))
            job = streams.start(work, lock)
            return self._pipe(job, 0, announce=True)

        def _pipe(self, job, start=0, announce=False, out=None):
            """Send a job's events from `start` on, live, until it finishes or the browser goes away.
            out: the browser's connection, when this handler's own wfile belongs to a detached job."""
            w = out or self.wfile
            n = start
            try:
                if out is None:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.end_headers()
                else:
                    w.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                            b"X-Accel-Buffering: no\r\nConnection: close\r\n\r\n")
                if announce:
                    w.write(f"event: job\ndata: {json.dumps(job.id)}\n\n".encode())
                    w.flush()
                while True:
                    evs, done = job.read(n)
                    for kind, data in evs:
                        w.write(f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode())
                    n += len(evs)
                    if not evs and not done:
                        w.write(b": keep-alive\n\n")  # keeps phones' and proxies' connections open
                    w.flush()
                    if done and n >= len(job.events):
                        return
            except (BrokenPipeError, ConnectionResetError, OSError):
                return  # the page went away; the question keeps running and the page can reconnect

    H.lock = lock
    return H


def clean_history(raw) -> list:
    """Earlier turns sent by the window, trimmed to what follow-ups need (and to sane sizes)."""
    out = []
    for t in (raw if isinstance(raw, list) else [])[-60:]:
        if not isinstance(t, dict):
            continue
        meta = t.get("meta") if isinstance(t.get("meta"), dict) else {}
        keep = {k: meta[k] for k in ("kind", "prompt", "negative", "images", "video", "audio", "title", "tags",
                                     "lyrics", "mode", "attachments", "width", "height", "shape", "settings", "graphic", "edit",
                                     "effort", "final", "creative", "project", "research", "knowledge", "sketch") if k in meta}
        if isinstance(meta.get("html"), str):
            keep["html"] = meta["html"][:400_000]
        out.append({"question": str(t.get("question", ""))[:4000], "answer": str(t.get("raw") or t.get("answer") or "")[:20_000],
                    "format": str(t.get("format", "text")), "solver": str(t.get("solver", "")), "meta": keep})
    return out


def result(q, a):
    code = a.format in ("markdown", "design", "image", "video", "audio", "image_plan", "video_plan")
    fmt = (lambda t: t) if code else pretty
    return {"question": q, "answer": fmt(a.answer), "raw": a.answer, "solver": a.solver,
            "confidence": a.confidence, "kind": kind(a), "format": a.format, "meta": a.meta,
            "reasoning": [str(r) if code else pretty(str(r)) for r in a.reasoning]}


def main(argv=None):
    p = argparse.ArgumentParser(prog="oracle serve")
    p.add_argument("--port", type=int, default=7777)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("-m", "--model")
    a = p.parse_args(argv)
    oracle = Oracle(use_llm=not a.no_llm, llm_model=a.model)
    handler = make_handler(oracle)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler)
    setup.install_exit_handlers()
    start_setup(oracle)
    url = f"http://127.0.0.1:{a.port}"
    print(f"✧ ORACLE is listening at {url}  (Ctrl-C to stop)")
    from . import remote
    if remote.start(oracle, handler.lock):  # turned on in Settings -> Remote access
        ad = remote.addresses()
        print("✧ Remote access is on: " + "  ".join(x for x in (ad.get("lan"), ad.get("tailscale")) if x))
    from . import peers
    if peers.start(handler.lock):  # turned on in Settings -> Other computers
        print(f"✧ Sharing this computer with others on the network (port {peers.PORT})")
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        setup.stop_started()
    return 0
