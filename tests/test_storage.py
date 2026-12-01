"""Disk space: clear errors before big downloads, seeing what uses space, moving big files."""
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from oracle import imagegen, setup, storage


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path / "data")
    (tmp_path / "data").mkdir()
    return tmp_path


@pytest.fixture
def big_file_server():
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(50 * 2**30))  # a 50 GB "model"
            self.end_headers()
            self.wfile.write(b"x" * 1000)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/model"
    srv.shutdown()


def test_download_refuses_clearly_when_it_wont_fit(home, big_file_server, monkeypatch):
    monkeypatch.setattr(storage, "free_bytes", lambda p: 8 * 2**30)
    with pytest.raises(imagegen.ImageError) as e:
        imagegen.download(big_file_server, home / "big.safetensors")
    msg = str(e.value)
    assert "needs 50.0 GB" in msg and "8.0 GB free" in msg and "Settings → Storage" in msg
    assert not (home / "big.safetensors").exists()


def test_full_disk_midway_is_explained(home, monkeypatch):
    class R:
        status, headers = 200, {"Content-Length": "10"}
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self, n): return b"0123456789"
    monkeypatch.setattr(imagegen.urllib.request, "urlopen", lambda *a, **k: R())
    import builtins
    real_open = builtins.open

    class Full:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def write(self, b): raise OSError(28, "No space left on device")
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: Full() if str(f).endswith(".part") else real_open(f, *a, **k))
    with pytest.raises(imagegen.ImageError, match="disk filled up"):
        imagegen.download("http://x/y", home / "m.bin")


def test_usage_remove_and_move(home):
    md = imagegen.root() / "models"
    md.mkdir(parents=True, exist_ok=True)
    (md / "editor.gguf").write_bytes(b"x" * 2048)
    (md / "half.gguf.part").write_bytes(b"x" * 1024)
    u = storage.usage()
    assert [f["name"] for f in u["model_files"]] == ["editor.gguf"] and u["unfinished"][0]["name"] == "half.gguf.part"
    storage.remove("unfinished", "half.gguf.part")
    assert not (md / "half.gguf.part").exists()
    with pytest.raises(storage.StorageError):
        storage.remove("unfinished", "half.gguf.part")
    target = home / "bigdrive" / "oracle"
    storage.move_big_files(str(target))
    assert imagegen.root() == target / "image" and (target / "image" / "models" / "editor.gguf").is_file()
    assert not (home / "data" / "image" / "models" / "editor.gguf").exists()
    with pytest.raises(storage.StorageError):
        storage.move_big_files("relative/path")


def test_photo_editor_picks_the_smaller_model_when_space_is_short(home, monkeypatch):
    from oracle import imageedit
    monkeypatch.setattr(imageedit, "large_card", lambda: True)
    monkeypatch.setattr(storage, "free_bytes", lambda p: 12 * 2**30)
    got = []
    monkeypatch.setattr(imageedit, "_download_any", lambda name, urls, progress, label: got.append(name) or home / name)
    imageedit.ensure_kontext()
    assert any("Q4_K_S" in n for n in got) and not any("Q8_0" in n for n in got)
