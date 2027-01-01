"""One chat model across two computers (oracle/pool.py, oracle/llamacpp.py)."""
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

from oracle import llamacpp, peers, pool, setup

ECHO = textwrap.dedent('''\
    #!{py}
    import socket, sys, threading
    port = int(sys.argv[sys.argv.index("-p") + 1])
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port)); s.listen(4)
    def one(c):
        while True:
            d = c.recv(65536)
            if not d:
                break
            c.sendall(b"ECHO:" + d)
        c.close()
    while True:
        c, _ = s.accept()
        threading.Thread(target=one, args=(c,), daemon=True).start()
''')

SERVE = textwrap.dedent('''
    import sys, time, pathlib
    from oracle import peers, pool, llamacpp, imagegen
    peers.local_gpu = lambda: {"vendor": "nvidia", "name": "Big Card", "vram_mb": 24000}
    rpc = pathlib.Path(sys.argv[1])
    llamacpp.ensure = lambda progress=None: (rpc, rpc)
    imagegen.free_gpu_memory = lambda *a, **k: None
    peers.set_sharing(True)
    print(peers.settings()["code"], flush=True)
    while True:
        time.sleep(1)
''')


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def here(tmp_path, monkeypatch):
    d = tmp_path / "here"
    d.mkdir()
    monkeypatch.setattr(setup, "data_dir", lambda: d)
    monkeypatch.setattr(peers, "local_gpu", lambda: {"vendor": "nvidia", "name": "Small Card", "vram_mb": 12000})
    monkeypatch.setattr(peers, "_found_cache", {"at": time.time(), "list": []})
    monkeypatch.setattr(pool, "_peer_cache", {"at": 0.0, "peer": None})
    monkeypatch.setattr(pool, "_bad", {})
    yield d
    pool.stop()
    peers.stop()


@pytest.fixture
def there(tmp_path):
    rpc = tmp_path / "fake-rpc-server"
    rpc.write_text(ECHO.format(py=sys.executable))
    rpc.chmod(0o755)
    port = _free_port()
    env = dict(os.environ, XDG_DATA_HOME=str(tmp_path / "there"), ORACLE_PEER_PORT=str(port), HOME=str(tmp_path))
    p = subprocess.Popen([sys.executable, "-c", SERVE, str(rpc)], env=env, stdout=subprocess.PIPE, text=True,
                         cwd=str(Path(__file__).parent.parent))
    code = p.stdout.readline().strip()
    for _ in range(50):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/peer/hello", timeout=1).read()
            break
        except Exception:
            time.sleep(0.1)
    yield {"port": port, "code": code}
    p.kill()
    p.wait()
    subprocess.run(["pkill", "-f", str(rpc)], check=False)


def _peer():
    pid, p = next(iter(peers._load()["paired"].items()))
    return dict(p, id=pid)


def _talk(s, msg: bytes, first: bytes = b"") -> bytes:
    s.sendall(msg)
    want = len(b"ECHO:" + msg)
    got = first
    s.settimeout(5)
    while len(got) < want:
        chunk = s.recv(4096)
        if not chunk:
            break
        got += chunk
    return got


def test_the_tunnel_is_authenticated_and_reaches_the_lent_card(here, there):
    url = f"http://127.0.0.1:{there['port']}"
    # not paired: refused before anything reaches the card
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(urllib.request.Request(url + "/peer/pool/connect", b"", method="POST"), timeout=5)
    assert e.value.code == 401
    peers.pair(f"127.0.0.1:{there['port']}", there["code"])
    peer = _peer()
    with pytest.raises(pool.Unavailable):  # paired, but not lending yet
        pool.tunnel(peer)
    peers._http(url + "/peer/pool/start", {}, peer=peer, timeout=30).read()
    st = peers._status(peer["id"], peer)
    assert st["pool"] is True and st["pooling"]
    t, rest = pool.tunnel(peer)
    assert _talk(t, b"tensor bytes", rest) == b"ECHO:tensor bytes"
    t.close()
    with pytest.raises(pool.Unavailable):  # a wrong token is refused
        pool.tunnel(dict(peer, token="nope"))
    # the relay llama-server would use: a plain local port, tunnelled through
    ls, rport = pool._relay(peer)
    c = socket.create_connection(("127.0.0.1", rport), timeout=5)
    assert _talk(c, b"layer 12") == b"ECHO:layer 12"
    c.close()
    ls.close()
    peers._http(url + "/peer/pool/stop", {}, peer=peer, timeout=10).read()
    assert not peers._status(peer["id"], peer)["pooling"]


def test_sse_reply_with_thinking():
    lines = [b'data: {"choices":[{"delta":{"reasoning_content":"hmm"}}]}\n', b"\n",
             b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n',
             b'data: {"choices":[{"delta":{"content":" there"}}],"timings":{"predicted_n":2,'
             b'"predicted_per_second":9.5}}\n', b"data: [DONE]\n"]
    seen = []
    text, timings = pool.parse_sse(lines, seen.append)
    assert text == "<think>hmm</think>\nHello there" and "".join(seen) == text
    assert timings["predicted_n"] == 2


def test_only_pools_models_too_big_for_one_card():
    assert pool.worth_it(20000, 12000, 24000)      # 20 GB model, 12 + 24 GB cards
    assert not pool.worth_it(6000, 12000, 24000)   # fits here: Ollama on one card is faster
    assert not pool.worth_it(40000, 12000, 24000)  # doesn't fit both either


def test_use_is_off_unless_turned_on(here, monkeypatch):
    monkeypatch.setattr(pool, "blob", lambda m: Path(__file__))
    monkeypatch.setattr(pool, "helper", lambda: {"vram_mb": 24000, "busy": False})
    assert not pool.use("big")
    peers.set_pool(True)
    assert peers.settings()["pool"] is True
    monkeypatch.setattr(pool, "worth_it", lambda *a: True)
    assert pool.use("big")
    pool._bad["big"] = time.time()
    assert not pool.use("big")  # it failed recently: Ollama instead


def test_chat_falls_back_to_ollama_before_any_word(monkeypatch):
    from oracle.solvers import llm
    s = llm.LocalLLMSolver.__new__(llm.LocalLLMSolver)
    s.model, s.host = "big", "http://127.0.0.1:1"
    monkeypatch.setattr(llm.LocalLLMSolver, "max_context", lambda self, m=None: 8192)
    monkeypatch.setattr(pool, "use", lambda m: True)
    monkeypatch.setattr(pool, "chat", lambda *a, **k: "from both computers")
    assert s.chat([{"role": "user", "content": "hi"}]) == "from both computers"

    def nope(*a, **k):
        raise pool.Unavailable("no")
    monkeypatch.setattr(pool, "chat", nope)
    with pytest.raises(Exception) as e:  # went on to Ollama (not running here)
        s.chat([{"role": "user", "content": "hi"}])
    assert not isinstance(e.value, pool.Unavailable)


A = lambda *n: [{"name": x, "browser_download_url": "u/" + x} for x in n]
ASSETS = A("llama-b7000-bin-ubuntu-x64.tar.gz", "llama-b7000-bin-ubuntu-vulkan-x64.tar.gz",
           "llama-b7000-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-llama-b7000-bin-ubuntu-cuda-12.8-x64.tar.gz",
           "llama-b7000-bin-ubuntu-rocm-7.0-x64.tar.gz", "llama-b7000-bin-macos-arm64.tar.gz",
           "llama-b7000-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip",
           "llama-b7000-bin-win-vulkan-x64.zip", "llama-b7000-bin-win-cpu-x64.zip")


def test_picks_the_right_llama_cpp_build(monkeypatch):
    names = lambda g: [a["name"] for a in llamacpp.pick(ASSETS, g)]
    monkeypatch.setattr(setup, "_arch", lambda: "amd64")
    monkeypatch.setattr(sys, "platform", "linux")
    assert names({"vendor": "nvidia"}) == ["llama-b7000-bin-ubuntu-cuda-12.8-x64.tar.gz",
                                           "cudart-llama-b7000-bin-ubuntu-cuda-12.8-x64.tar.gz"]
    assert names({"vendor": "amd"}) == ["llama-b7000-bin-ubuntu-vulkan-x64.tar.gz"]
    assert names({"vendor": None}) == ["llama-b7000-bin-ubuntu-x64.tar.gz"]
    monkeypatch.setattr(sys, "platform", "win32")
    assert names({"vendor": "nvidia"}) == ["llama-b7000-bin-win-cuda-12.4-x64.zip",
                                           "cudart-llama-bin-win-cuda-12.4-x64.zip"]
    assert names({"vendor": "intel"}) == ["llama-b7000-bin-win-vulkan-x64.zip"]
    assert names({}) == ["llama-b7000-bin-win-cpu-x64.zip"]
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(setup, "_arch", lambda: "arm64")
    assert names({"vendor": "apple"}) == ["llama-b7000-bin-macos-arm64.tar.gz"]
