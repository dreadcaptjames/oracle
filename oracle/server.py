"""Local browser interface. Standard library only; binds to 127.0.0.1."""
import argparse
import json
import re
import shutil
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path

from . import setup
from .core import Oracle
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


def make_handler(oracle):
    page = resources.files("oracle.web").joinpath("index.html").read_bytes()
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self._send(200, page, "text/html; charset=utf-8")
            if self.path == "/api/status":
                llm = oracle.llm
                ready = bool(llm and llm.available() and setup.has_model(llm.model))
                st = {"llm": ready, "model": llm.model if llm else None, "web": oracle.web,
                      "solvers": [s.name for s in oracle.solvers]}
                return self._send(200, json.dumps(st).encode(), "application/json")
            if self.path.startswith("/api/image/file/"):
                return self._image_file(self.path.rsplit("/", 1)[-1])
            if self.path == "/api/image/status":
                from . import imagegen
                return self._send(200, json.dumps(imagegen.status()).encode(), "application/json")
            if self.path == "/api/setup":
                st = setup.status(oracle.llm.model) if oracle.llm else {"enabled": False}
                st.update(SETUP)
                return self._send(200, json.dumps(st).encode(), "application/json")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path == "/api/setup":
                start_setup(oracle)
                return self._send(202, b"{}", "application/json")
            if self.path.startswith("/api/design/"):
                return self._design_api()
            if self.path.startswith("/api/image/"):
                return self._image_api()
            if self.path not in ("/api/ask", "/api/stream"):
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 100_000)))
                q = body["question"].strip()[:5000]
                web = body.get("web")
                web = None if web is None else bool(web)
            except Exception:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            if self.path == "/api/stream":
                return self._stream(q, web)
            with lock:
                a = oracle.ask(q, web=web)
            self._send(200, json.dumps(result(q, a)).encode(), "application/json")

        def _image_file(self, name):
            from . import imagegen
            if not re.fullmatch(r"[\w.-]+\.png", name):
                return self._send(404, b"not found", "text/plain")
            f = imagegen.images_dir() / name
            if not f.is_file():
                return self._send(404, b"not found", "text/plain")
            self._send(200, f.read_bytes(), "image/png")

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
                    with lock:
                        img = imagegen.generate(str(body["prompt"])[:2000],
                                                str(body.get("negative") or imagegen.DEFAULT_NEGATIVE)[:1000],
                                                int(body.get("width", 1024)), int(body.get("height", 1024)),
                                                progress=lambda m: self._event("status", m))
                    self._event("image", {"file": img["path"].replace("\\", "/").rsplit("/", 1)[-1],
                                          "seed": img["seed"], "seconds": img["seconds"]})
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as e:
                    self._event("error", str(e))
                return
            name = str(body.get("file", ""))
            src = imagegen.images_dir() / name
            if not re.fullmatch(r"[\w.-]+\.png", name) or not src.is_file():
                return self._send(404, b'{"error":"no such image"}', "application/json")
            if self.path == "/api/image/save":
                home = Path.home()
                dest_dir = next((d for d in (home / "Pictures", home / "OneDrive" / "Pictures") if d.is_dir()), home) / "ORACLE"
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest = dest_dir / name
                shutil.copy2(src, dest)
                return self._send(200, json.dumps({"path": str(dest)}).encode(), "application/json")
            if self.path == "/api/image/open":
                webbrowser.open(src.as_uri())
                return self._send(200, json.dumps({"path": str(src)}).encode(), "application/json")
            self._send(404, b"not found", "text/plain")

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

        def _event(self, kind, data):
            self.wfile.write(f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode())
            self.wfile.flush()

        def _stream(self, q, web=None):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                with lock:
                    a = oracle.ask(q, on_token=lambda t: self._event("token", t),
                                   on_status=lambda m: self._event("status", m), web=web)
                self._event("answer", result(q, a))
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser went away

    return H


def result(q, a):
    code = a.format in ("markdown", "design", "image")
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
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(oracle))
    setup.install_exit_handlers()
    start_setup(oracle)
    url = f"http://127.0.0.1:{a.port}"
    print(f"✧ ORACLE is listening at {url}  (Ctrl-C to stop)")
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        setup.stop_started()
    return 0
