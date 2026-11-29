"""Auto-setup: from nothing installed to a ready model, against local stand-ins."""
import io
import json
import os
import socket
import sys
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from oracle import setup

FAKE_OLLAMA = r'''#!%s
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
h, p = os.environ["OLLAMA_HOST"].replace("http://", "").rsplit(":", 1)
models = []
class H(BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def do_GET(s):
        s.send_response(200); s.end_headers(); s.wfile.write(json.dumps({"models": [{"name": m} for m in models]}).encode())
    def do_POST(s):
        b = json.loads(s.rfile.read(int(s.headers["Content-Length"]))); s.send_response(200); s.end_headers()
        s.wfile.write(b'{"status":"pulling","total":100,"completed":100}\n'); models.append(b["model"])
        s.wfile.write(b'{"status":"success"}\n')
ThreadingHTTPServer((h, int(p)), H).serve_forever()
'''


def _free():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


@pytest.mark.skipif(sys.platform != "linux", reason="portable-archive layout tested on Linux")
def test_fetches_runtime_and_model_from_nothing(tmp_path, monkeypatch):
    # a release archive laid out like Ollama's: bin/ollama
    src = (FAKE_OLLAMA % sys.executable).encode()
    rel = tmp_path / "rel"; rel.mkdir()
    with tarfile.open(rel / "ollama.tgz", "w:gz") as t:
        info = tarfile.TarInfo("bin/ollama"); info.size = len(src); info.mode = 0o755
        t.addfile(info, io.BytesIO(src))
    handler = lambda *a, **k: SimpleHTTPRequestHandler(*a, directory=str(rel), **k)
    handler.log_message = lambda *a: None
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ORACLE_OLLAMA_URL", f"http://127.0.0.1:{srv.server_port}/ollama.tgz")
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{_free()}")
    monkeypatch.delenv("ORACLE_NO_AUTO_SETUP", raising=False)
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)  # pretend Ollama isn't installed

    notes = []
    try:
        assert setup.ensure_llm("tiny", notes.append)
        assert setup.running() and setup.has_model("tiny")
        assert any("downloading the reasoning runtime" in n for n in notes)
        assert any("waking" in n for n in notes) and notes[-1] == "tiny is ready"
        notes.clear()
        assert setup.ensure_llm("tiny", notes.append) and notes == ["tiny is ready"]  # nothing refetched
    finally:
        setup.stop_started(); srv.shutdown()


def test_disabled_never_downloads(monkeypatch, tmp_path):
    monkeypatch.setenv("ORACLE_NO_AUTO_SETUP", "1")
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{_free()}")
    monkeypatch.setattr(setup, "find_ollama", lambda: None)
    monkeypatch.setattr(setup, "install_ollama", lambda *a: pytest.fail("downloaded while disabled"))
    assert setup.ensure_llm("tiny") is False


def test_recommended_model_scales_with_memory(monkeypatch):
    for ram, want in ((8, "llama3.2:3b"), (16, "llama3.1:8b"), (64, "qwen2.5:14b")):
        monkeypatch.setattr(setup, "total_ram_gb", lambda r=ram: r)
        assert setup.recommended_model() == want


@pytest.mark.skipif(sys.platform != "linux", reason="Linux AMD add-on")
def test_amd_linux_also_fetches_rocm_support(tmp_path, monkeypatch):
    rel = tmp_path / "rel"; rel.mkdir()
    src = (FAKE_OLLAMA % sys.executable).encode()
    for name, member, data in (("ollama.tgz", "bin/ollama", src), ("ollama-linux-amd64-rocm.tgz", "lib/ollama/rocm/README", b"rocm")):
        with tarfile.open(rel / name, "w:gz") as t:
            info = tarfile.TarInfo(member); info.size = len(data); info.mode = 0o755
            t.addfile(info, io.BytesIO(data))
    handler = lambda *a, **k: SimpleHTTPRequestHandler(*a, directory=str(rel), **k)
    handler.log_message = lambda *a: None
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ORACLE_OLLAMA_URL", f"http://127.0.0.1:{srv.server_port}/ollama.tgz")
    import oracle.imagegen
    monkeypatch.setattr(oracle.imagegen, "amd_gpu", lambda: {"vendor": "amd", "vram_mb": 24576})
    try:
        binary = setup.install_ollama()
        root = setup._portable_root()
        assert binary.endswith("bin/ollama") and (root / "lib/ollama/rocm/README").read_text() == "rocm"
    finally:
        srv.shutdown()
