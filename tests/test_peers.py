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
        fin = args.pop("finish", None)
        if "slow" in args["prompt"]:
            time.sleep(0.4)
        if "refuse-me" in args["prompt"]:
            raise adult.Refused("ORACLE won't paint this")
        if "break" in args["prompt"]:
            raise RuntimeError("out of memory")
        say("step 1/2 \\u27e6preview:p.png\\u27e7")
        init = pathlib.Path(args["init_image"]).read_bytes() if args.get("init_image") else b""
        d = imagegen.images_dir(); d.mkdir(parents=True, exist_ok=True)
        out = d / "oracle-test.png"
        out.write_bytes(b"PNG" + init + repr(sorted(args.items())).encode())
        r = {"path": str(out), "seed": 7, "seconds": 1.0, "settings": {"model": args.get("model_id"), "steps": 2,
             "loras": [], "width": 512, "height": 512}}
        if fin:
            r.update(finished=True, extra={"faces": 1} if fin.get("fix_faces") else {}, notes=["Fixed 1 face(s)"])
        return r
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


# ---------------------------------------------------------------- Stage 2: sharing a batch

def _local_maker(here, made, delay=0.5):
    import threading
    def work(i, prompt="slow lighthouse"):
        sent = peers.maybe_send("image", {"prompt": prompt, "model_id": "sdxl-lightning", "seed": i}, {}, BUILTIN)
        if sent:
            return sent
        made.append(threading.current_thread().name)
        time.sleep(delay)
        return {"path": str(here / f"local-{i}.png"), "seed": i, "seconds": delay,
                "settings": {"model": "x", "loras": [], "width": 512, "height": 512}}
    return work


def test_a_batch_is_shared_and_arrives_in_order(here, there, monkeypatch):
    import threading
    from oracle import imagegen
    monkeypatch.setattr(imagegen, "images_dir", lambda: here / "images")
    peers.pair(f"127.0.0.1:{there['port']}", there["code"])
    made, seen, said = [], [], []

    def done(i, r):
        seen.append((i, threading.current_thread() is threading.main_thread()))
        return dict(r, i=i)

    out = peers.spread(4, _local_maker(here, made), done, "image", {"model_id": "sdxl-lightning"}, BUILTIN,
                       said.append)
    assert [r["i"] for r in out] == [0, 1, 2, 3]
    there_n = sum(1 for r in out if r["settings"].get("computer"))
    assert there_n >= 1 and len(made) >= 1 and there_n + len(made) == 4  # both computers painted
    assert all(main for _, main in seen)  # fix faces / saving happens on this computer's one thread
    assert made and all(n == threading.current_thread().name for n in made)
    assert any("sharing 4 pictures" in m for m in said)
    assert peers._forwarding[0] == 0


def test_named_computer_takes_the_whole_batch(here, there, monkeypatch):
    from oracle import imagegen
    monkeypatch.setattr(imagegen, "images_dir", lambda: here / "images")
    r = peers.pair(f"127.0.0.1:{there['port']}", there["code"])
    peers.set_route(r["id"])
    made = []
    out = peers.spread(3, _local_maker(here, made), None, "image", {"model_id": "sdxl-lightning"}, BUILTIN)
    assert not made and all(x["settings"].get("computer") for x in out)  # this one stays free for chat


def test_a_failing_helper_hands_its_pictures_back(here, there, monkeypatch):
    from oracle import imagegen
    monkeypatch.setattr(imagegen, "images_dir", lambda: here / "images")
    peers.pair(f"127.0.0.1:{there['port']}", there["code"])
    made = []
    work = _local_maker(here, made, delay=0.05)
    out = peers.spread(3, lambda i: work(i, "break it"), None, "image", {"model_id": "sdxl-lightning"}, BUILTIN)
    assert len(made) == 3 and not any(isinstance(x, BaseException) for x in out)


def test_no_helpers_means_one_after_another(here, monkeypatch):
    calls = []

    def work(i):
        calls.append(i)
        if i == 1:
            raise RuntimeError("out of memory")
        return i

    out = peers.spread(3, work)
    assert calls == [0, 1] and out[0] == 0 and isinstance(out[1], RuntimeError) and isinstance(out[2], Exception)


def test_the_other_computer_finishes_the_picture(here, there, monkeypatch):
    from oracle import imagegen
    monkeypatch.setattr(imagegen, "images_dir", lambda: here / "images")
    peers.pair(f"127.0.0.1:{there['port']}", there["code"])
    with peers.finishing({"fix_faces": True, "upscale": 0}):
        out = peers.maybe_send("image", {"prompt": "a face", "model_id": "sdxl-lightning"}, {}, BUILTIN)
    assert out["finished"] and out["extra"] == {"faces": 1} and out["notes"][0].startswith("On ")
    plain = peers.maybe_send("image", {"prompt": "a face", "model_id": "sdxl-lightning"}, {}, BUILTIN)
    assert not plain.get("finished") and "extra" not in plain


def test_paint_shares_a_batch(here, there, monkeypatch):
    from oracle import imagegen, imagemodels
    from oracle.solvers import image as solver
    monkeypatch.setattr(imagegen, "images_dir", lambda: here / "images")
    monkeypatch.setattr(imagegen, "gpu", lambda: {"name": "CPU only"})
    monkeypatch.setattr(imagemodels, "get", lambda mid: dict(BUILTIN, builtin=True, preset="sdxl"))
    peers.pair(f"127.0.0.1:{there['port']}", there["code"])
    made = []
    work = _local_maker(here, made)

    def generate(prompt, negative, w, h, seed=None, progress=None, **kw):
        return work(seed)

    monkeypatch.setattr(imagegen, "generate", generate)
    finished_here = []
    monkeypatch.setattr(solver.ImageSolver, "finish",
                        staticmethod(lambda path, st, settings, say, trace: (finished_here.append(path) or path, {})))
    st = {"model": "SDXL", "model_id": "sdxl-lightning", "preset": "sdxl", "prompt": "slow lighthouse",
          "negative": "blurry", "width": 512, "height": 512, "steps": 4, "cfg": 1, "sampler": "euler",
          "seed": 10, "batch": 3, "loras": [], "fix_faces": True, "upscale": 0}
    arrived = []
    a = solver.ImageSolver(None).paint(st, on_image=arrived.append)
    imgs = a.meta["images"]
    assert len(imgs) == 3 and [x["seed"] for x in imgs if not x.get("computer")] == sorted(
        x["seed"] for x in imgs if not x.get("computer"))
    assert len(arrived) == 3
    on_there = [x for x in imgs if x.get("computer")]
    assert on_there and all(x.get("faces") == 1 for x in on_there)  # fixed over there, not again here
    assert len(finished_here) == len(made)
    assert any("Shared the work" in t for t in a.reasoning)


def test_stop_ends_a_shared_batch_everywhere(here, there, monkeypatch):
    from oracle import imagegen
    monkeypatch.setattr(imagegen, "images_dir", lambda: here / "images")
    peers.pair(f"127.0.0.1:{there['port']}", there["code"])
    made = []
    work = _local_maker(here, made, delay=0.05)

    def stop_here(i):
        if getattr(peers._local, "serving", False):  # this computer's share: press Stop
            jobs.cancel()
            jobs.check()
        return work(i)

    jobs.begin()
    try:
        with pytest.raises(jobs.Cancelled):
            peers.spread(4, stop_here, None, "image", {"model_id": "sdxl-lightning"}, BUILTIN)
    finally:
        jobs.end()
    for _ in range(50):
        if peers._forwarding[0] == 0:
            break
        time.sleep(0.1)
    assert peers._forwarding[0] == 0 and not jobs.any_active()


def test_variations_ask_for_a_batch():
    from oracle.server import vary_settings
    assert vary_settings({"prompt": "x", "batch": 3})["batch"] == 3
    assert vary_settings({"prompt": "x", "batch": 99})["batch"] == 4
    assert vary_settings({"prompt": "x"})["batch"] == 1
