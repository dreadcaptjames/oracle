"""Sharing a graphics card with another computer on the network (oracle/peers.py)."""
import json
import os
import socket
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from oracle import jobs, peers, setup


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def here(tmp_path, monkeypatch):
    """This process as a fresh computer with its own settings."""
    d = tmp_path / "here"
    d.mkdir()
    monkeypatch.setattr(setup, "data_dir", lambda: d)
    monkeypatch.setattr(peers, "local_gpu", lambda: {"vendor": None, "name": "CPU only"})
    monkeypatch.setattr(peers, "_found_cache", {"at": time.time(), "list": []})  # never broadcast in tests
    peers._forwarding[0] = 0
    yield d
    peers.stop()
    peers._forwarding[0] = 0


SERVE = textwrap.dedent('''
    import sys, time, pathlib
    from oracle import peers, adult, imagegen
    peers.local_gpu = lambda: {"vendor": "nvidia", "name": "Big Card", "vram_mb": 24000}
    real = peers.status_here
    def status():
        s = real()
        s["images"] = [{"id": "sdxl-lightning", "file": "sdxl.safetensors", "installed": True, "catalogue": True},
                       {"id": "m1", "file": "mine.safetensors", "installed": True, "catalogue": False}]
        s["loras"] = [{"id": "l9", "file": "ink.safetensors"}]
        s["videos"] = {"wan": True}
        return s
    peers.status_here = status
    def do(kind, args, say):
        adult.check(args["prompt"])
        if "refuse-me" in args["prompt"]:
            raise adult.Refused("ORACLE won't paint this")
        if "break" in args["prompt"]:
            raise RuntimeError("out of memory")
        say("step 1/2 \\u27e6preview:p.png\\u27e7")
        init = pathlib.Path(args["init_image"]).read_bytes() if args.get("init_image") else b""
        d = imagegen.images_dir(); d.mkdir(parents=True, exist_ok=True)
        out = d / "oracle-test.png"
        out.write_bytes(b"PNG" + init + repr(sorted(args.items())).encode())
        return {"path": str(out), "seed": 7, "seconds": 1.0, "settings": {"model": args.get("model_id"), "steps": 2}}
    peers._do = do
    peers.set_sharing(True)
    print(peers.settings()["code"], flush=True)
    while True:
        time.sleep(1)
''')


@pytest.fixture
def there(tmp_path):
    """Another computer (a second ORACLE process) sharing its card on a free port."""
    port = _free_port()
    env = dict(os.environ, XDG_DATA_HOME=str(tmp_path / "there"), ORACLE_PEER_PORT=str(port), HOME=str(tmp_path))
    p = subprocess.Popen([sys.executable, "-c", SERVE], env=env, stdout=subprocess.PIPE, text=True,
                         cwd=str(Path(__file__).parent.parent))
    code = p.stdout.readline().strip()
    for _ in range(50):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/peer/hello", timeout=1).read()
            break
        except Exception:
            time.sleep(0.1)
    yield {"port": port, "code": code, "dir": tmp_path / "there"}
    p.kill()
    p.wait()


BUILTIN = {"id": "sdxl-lightning", "name": "SDXL", "file": "sdxl.safetensors", "sdxl-lightning": True}


def test_pair_and_send_a_picture(here, there, monkeypatch):
    from oracle import imagegen
    monkeypatch.setattr(imagegen, "images_dir", lambda: here / "images")
    with pytest.raises(peers.PeerError):
        peers.pair(f"127.0.0.1:{there['port']}", "000000" if there["code"] != "000000" else "111111")
    r = peers.pair(f"127.0.0.1:{there['port']}", there["code"])
    assert peers.settings()["paired"][0]["id"] == r["id"]
    assert "token" not in json.dumps(peers.settings())
    seen = []
    init = here / "start.png"
    init.write_bytes(b"START")
    out = peers.maybe_send("image", {"prompt": "a lighthouse at dusk", "model_id": "sdxl-lightning", "seed": None},
                           {"init_image": str(init), "mask": None}, BUILTIN, seen.append)
    assert out and Path(out["path"]).parent == here / "images"
    data = Path(out["path"]).read_bytes()
    assert data.startswith(b"PNGSTART") and b"a lighthouse" in data
    assert out["settings"]["computer"] and out["seed"] == 7
    assert any(m.startswith("on ") and "step 1/2" in m for m in seen)
    assert not any("preview" in m for m in seen)  # its preview files are on the other computer
    assert not list((there["dir"] / "oracle" / "images").glob("*.png"))  # nothing left behind there
    assert peers._forwarding[0] == 0


def test_code_is_single_use_and_tokens_are_stored_hashed(here, there):
    peers.pair(f"127.0.0.1:{there['port']}", there["code"])
    with pytest.raises(peers.PeerError):
        peers.pair(f"127.0.0.1:{there['port']}", there["code"])
    saved = json.loads((there["dir"] / "oracle" / "peers.json").read_text())
    tok = json.loads((here / "peers.json").read_text())["paired"]
    (entry,) = saved["allowed"].values()
    assert "hash" in entry and list(tok.values())[0]["token"] not in json.dumps(saved)


def test_models_and_loras_are_matched_by_file(here, there, monkeypatch):
    from oracle import imagegen, imagemodels
    monkeypatch.setattr(imagegen, "images_dir", lambda: here / "images")
    monkeypatch.setattr(imagemodels, "_load", lambda: {"models": {}, "loras": {
        "mylora": {"name": "Ink", "file": "ink.safetensors"}, "other": {"name": "Gone", "file": "gone.safetensors"}}})
    peers.pair(f"127.0.0.1:{there['port']}", there["code"])
    mine = {"id": "abc", "name": "Mine", "file": "mine.safetensors"}
    out = peers.maybe_send("image", {"prompt": "x", "model_id": "abc", "loras": [{"id": "mylora", "weight": 0.5}]},
                           {}, mine, None)
    body = Path(out["path"]).read_bytes()
    assert b"'m1'" in body and b"'l9'" in body  # their ids, not ours
    assert peers.maybe_send("image", {"prompt": "x", "loras": [{"id": "other"}]}, {}, mine, None) is None
    assert peers.maybe_send("image", {"prompt": "x"}, {}, {"id": "z", "file": "nothere.gguf"}, None) is None


def test_routes(here, there, monkeypatch):
    from oracle import imagegen
    monkeypatch.setattr(imagegen, "images_dir", lambda: here / "images")
    r = peers.pair(f"127.0.0.1:{there['port']}", there["code"])
    peers.set_route("local")
    assert peers.maybe_send("image", {"prompt": "x"}, {}, BUILTIN, None) is None
    peers.set_route(r["id"])
    assert peers.maybe_send("image", {"prompt": "x"}, {}, BUILTIN, None)
    with pytest.raises(ValueError):
        peers.set_route("nobody")
    peers.set_route("auto")
    monkeypatch.setattr(peers, "local_gpu", lambda: {"vendor": "nvidia", "vram_mb": 24000})  # as strong here
    assert peers.maybe_send("image", {"prompt": "x"}, {}, BUILTIN, None) is None
    with peers.local_only():
        peers.set_route(r["id"])
        assert peers.maybe_send("image", {"prompt": "x"}, {}, BUILTIN, None) is None


def test_failures_fall_back_and_refusals_dont(here, there, monkeypatch):
    from oracle import adult, imagegen
    monkeypatch.setattr(imagegen, "images_dir", lambda: here / "images")
    peers.pair(f"127.0.0.1:{there['port']}", there["code"])
    said = []
    assert peers.maybe_send("image", {"prompt": "break it"}, {}, BUILTIN, said.append) is None
    assert any("making it here" in m for m in said)
    with pytest.raises(adult.Refused):  # the other computer's own check: never retried here as if it failed
        peers.maybe_send("image", {"prompt": "refuse-me"}, {}, BUILTIN, None)


def test_offline_computer_falls_back(here, monkeypatch):
    d = peers._load()
    d["paired"]["f" * 32] = {"name": "Gone", "url": f"http://127.0.0.1:{_free_port()}", "token": "t"}
    d["route"] = "f" * 32
    peers._save(d)
    said = []
    assert peers.maybe_send("image", {"prompt": "x"}, {}, BUILTIN, said.append) is None
    assert any("Gone isn't available" in m for m in said)
    peers.remove("f" * 32)
    assert peers.settings()["route"] == "auto" and not peers.settings()["paired"]


def _serve_here(port, monkeypatch):
    monkeypatch.setattr(peers, "PORT", port)
    peers.set_sharing(True)
    return f"http://127.0.0.1:{port}"


def test_listener_guards(here, monkeypatch):
    url = _serve_here(_free_port(), monkeypatch)
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(url + "/peer/status")
    assert e.value.code == 401
    d = peers._load()
    d["allowed"]["a" * 32] = {"name": "Laptop", "hash": peers._hash("secret-token")}
    peers._save(d)

    def post(path, body, tok="secret-token"):
        req = urllib.request.Request(url + path, json.dumps(body).encode(),
                                     {"Authorization": "Bearer " + tok, "X-Oracle-Peer": "a" * 32})
        return urllib.request.urlopen(req, timeout=5)

    with pytest.raises(urllib.error.HTTPError) as e:
        post("/peer/run", {"kind": "image", "args": {"prompt": "x"}}, tok="wrong")
    assert e.value.code == 401
    with pytest.raises(urllib.error.HTTPError) as e:
        post("/peer/run", {"kind": "shell", "args": {"prompt": "x"}})
    assert e.value.code == 400
    peers._forwarding[0] = 1  # busy sending its own work out: refuse rather than wait on each other
    with pytest.raises(urllib.error.HTTPError) as e:
        post("/peer/run", {"kind": "image", "args": {"prompt": "x"}})
    assert e.value.code == 409
    peers._forwarding[0] = 0
    # unknown arguments never reach the painter
    got = {}
    monkeypatch.setattr(peers, "_do", lambda kind, args, say: got.update(args) or (_ for _ in ()).throw(
        RuntimeError("no")))
    lines = post("/peer/run", {"kind": "image", "args": {"prompt": "x", "output": "/etc/passwd"}}).read()
    assert b"error" in lines and "output" not in got and got["prompt"] == "x"
    # wrong codes are limited
    for _ in range(5):
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(urllib.request.Request(url + "/peer/pair", json.dumps(
                {"code": "xxxxxx", "id": "b" * 32}).encode()), timeout=5)
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(urllib.request.Request(url + "/peer/pair", json.dumps(
            {"code": peers.settings()["code"], "id": "b" * 32}).encode()), timeout=5)
    assert e.value.code == 429
    peers.set_sharing(False)
    time.sleep(0.3)
    with pytest.raises(Exception):
        urllib.request.urlopen(url + "/peer/hello", timeout=2)


def test_cancel_reaches_the_job(here, monkeypatch):
    url = _serve_here(_free_port(), monkeypatch)
    d = peers._load()
    d["allowed"]["a" * 32] = {"name": "Laptop", "hash": peers._hash("tok")}
    peers._save(d)
    started = []

    def slow(kind, args, say):
        started.append(1)
        for _ in range(100):
            say("working")
            time.sleep(0.05)
        return {}

    monkeypatch.setattr(peers, "_do", slow)
    import threading
    out = {}
    hdr = {"Authorization": "Bearer tok", "X-Oracle-Peer": "a" * 32}

    def run():
        req = urllib.request.Request(url + "/peer/run", json.dumps({"kind": "image", "args": {"prompt": "x"}}).encode(),
                                     hdr)
        out["body"] = urllib.request.urlopen(req, timeout=10).read()

    t = threading.Thread(target=run)
    t.start()
    for _ in range(50):
        if started:
            break
        time.sleep(0.05)
    urllib.request.urlopen(urllib.request.Request(url + "/peer/cancel", b"{}", hdr), timeout=5).read()
    t.join(10)
    assert b'"stopped": true' in out["body"]


def test_generate_hands_over_before_painting(here, monkeypatch):
    from oracle import imagegen
    monkeypatch.setattr(peers, "maybe_send", lambda kind, args, files, m, progress: {"path": "x", "from": kind,
                                                                                      "args": args})
    r = imagegen.generate("a cat", model_id="sdxl-lightning")
    assert r["from"] == "image" and r["args"]["model_id"] == "sdxl-lightning" and r["args"]["prompt"] == "a cat"
    from oracle import adult
    monkeypatch.setattr(adult, "enabled", lambda: True)
    r = imagegen.generate("a woman", model_id="sdxl-lightning")
    assert adult.ALWAYS_AVOID in r["args"]["negative"]
    assert adult.negative(r["args"]["negative"]).count(adult.ALWAYS_AVOID) == 1  # not added twice over there
    with pytest.raises(adult.Refused):  # this computer's own check runs before anything is sent
        imagegen.generate("a 12-year-old girl", model_id="sdxl-lightning")
