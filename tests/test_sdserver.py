import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from oracle import sdserver


def test_split_and_body():
    cmd = ["sd-cli", "-m", "m.safetensors", "-p", "a fox", "-n", "blurry", "-W", "832", "-H", "1216",
           "--steps", "30", "--cfg-scale", "5", "-s", "7", "-o", "out.png", "--sampling-method", "euler_a",
           "--clip-skip", "2", "--vae", "v.safetensors", "--diffusion-fa"]
    start, pic = sdserver.split(cmd)
    assert start == ["-m", "m.safetensors", "--vae", "v.safetensors", "--diffusion-fa"]
    b = sdserver.request_body(pic)
    assert b == {"prompt": "a fox", "negative_prompt": "blurry", "width": 832, "height": 1216, "steps": 30,
                 "cfg_scale": 5.0, "seed": 7, "batch_size": 1, "sampler_name": "euler_a", "clip_skip": 2}


def test_usable(tmp_path):
    cli = tmp_path / "runtime" / "sd-cli"; cli.parent.mkdir(); cli.write_text("")
    assert not sdserver.usable(cli, 24000)          # no server beside it
    (cli.parent / "sd-server").write_text("")
    assert sdserver.usable(cli, 24000)
    assert not sdserver.usable(cli, 8000)           # small card: keep the memory free


def test_paint_reuses_loaded_model(tmp_path, monkeypatch):
    png = base64.b64encode(b"PNG").decode()
    starts, asks = [], []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(200); self.end_headers()
            self.wfile.write(json.dumps({"state": {}}).encode())
        def do_POST(self):
            asks.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200); self.end_headers()
            self.wfile.write(json.dumps({"images": [png]}).encode())
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    class P:
        def poll(self): return None
        def terminate(self): pass
        def wait(self, timeout=None): pass
        def kill(self): pass

    def fake_start(cli, startup, say, cwd):
        starts.append(startup)
        return P(), srv.server_address[1]
    monkeypatch.setattr(sdserver, "_start", fake_start)
    cmd = lambda p, o: ["sd-cli", "-m", "a.gguf", "-p", p, "-o", str(o)]
    try:
        sdserver.paint(cmd("one", tmp_path / "1.png"), tmp_path / "1.png")
        sdserver.paint(cmd("two", tmp_path / "2.png"), tmp_path / "2.png")
        assert len(starts) == 1 and [a["prompt"] for a in asks] == ["one", "two"]
        assert (tmp_path / "2.png").read_bytes() == b"PNG"
        sdserver.paint(["sd-cli", "-m", "b.gguf", "-p", "x"], tmp_path / "3.png")
        assert len(starts) == 2  # another model: restarted
    finally:
        sdserver.stop()
        srv.shutdown()
