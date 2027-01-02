"""One chat model across two computers' graphics cards (Settings → Other computers → "Run big chat models
across both computers").

Ollama can't split a model between computers, but llama.cpp can: its rpc-server lends one computer's graphics
card to a llama-server running on another, and the model's layers are shared out by how much memory each card
has free. ORACLE uses the same model file Ollama already downloaded, so nothing is downloaded twice.

How the pieces connect, and why it's safe:
  * On the lending computer, rpc-server listens only on 127.0.0.1 (llama.cpp warns never to expose it: it has
    no password). The only way in from the network is ORACLE's own peer listener, which checks the pairing
    token on every connection (POST /peer/pool/connect) and then passes the bytes through.
  * On the asking computer, a small relay on 127.0.0.1 makes that authenticated connection for llama-server.
  * The lending computer only does arithmetic on numbers it's sent. Everything ORACLE checks before answering
    (the content rules, Collections, the under-18 guard) runs on the asking computer exactly as before,
    because pooling only changes where the model's layers sit, not what ORACLE asks it.
Anything that fails before the first word is produced falls back to Ollama on this computer.
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from . import jobs, setup

IDLE_SECONDS = 600
LOAD_TIMEOUT = 45 * 60  # the first load sends the model's share across the network
MAX_CTX = 16384
RETRY_AFTER = 1800  # a model that wouldn't start here isn't tried again for half an hour


class Unavailable(RuntimeError):
    """Pooling can't be used for this reply; the caller runs it on Ollama instead."""


def _nowin() -> dict:
    return {"creationflags": 0x08000000} if sys.platform == "win32" else {}


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def pipe(a: socket.socket, b: socket.socket, first: bytes = b"", read_a=None):
    """Pass bytes both ways until either side closes. read_a reads from a (for a buffered HTTP reader)."""
    for s in (a, b):
        try:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # RPC is many small round trips
        except OSError:
            pass
    if first:
        b.sendall(first)

    def one(src, dst, reader):
        try:
            while True:
                data = reader(1 << 16) if reader else src.recv(1 << 16)
                if not data:
                    break
                dst.sendall(data)
        except OSError:
            pass
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
    t = threading.Thread(target=one, args=(b, a, None), daemon=True)
    t.start()
    one(a, b, read_a)
    t.join()


# ================================================================ the lending computer

_serve = {"proc": None, "port": None, "open": 0, "timer": None, "who": "", "mu": threading.Lock()}


def serving() -> str:
    p = _serve["proc"]
    return _serve["who"] if p and p.poll() is None else ""


def serve_start(who: str, progress=None) -> dict:
    """Start lending this computer's graphics card (rpc-server on 127.0.0.1)."""
    from . import llamacpp, imagegen
    with _serve["mu"]:
        p = _serve["proc"]
        if p and p.poll() is None:
            _serve["who"] = who
            _arm_serve_idle()
            return {"ok": True}
        _, rpc = llamacpp.ensure(progress)
        imagegen.free_gpu_memory()  # the other computer needs this card's memory
        port = _free_port()
        env = dict(os.environ, LLAMA_CACHE=str(llamacpp.root() / "cache"))  # -c: tensors are kept for next time
        p = subprocess.Popen([str(rpc), "-H", "127.0.0.1", "-p", str(port), "-c"], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, cwd=str(rpc.parent), env=env, **_nowin())
        t0 = time.time()
        while time.time() - t0 < 30:
            if p.poll() is not None:
                raise Unavailable("llama.cpp's rpc-server stopped at once on the lending computer")
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.3)
        else:
            p.kill()
            raise Unavailable("llama.cpp's rpc-server didn't start on the lending computer")
        _serve.update(proc=p, port=port, who=who)
        _arm_serve_idle()
        return {"ok": True}


def serve_stop():
    with _serve["mu"]:
        p = _serve["proc"]
        _serve.update(proc=None, port=None, who="")
        if _serve["timer"]:
            _serve["timer"].cancel()
            _serve["timer"] = None
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=10)
        except Exception:
            p.kill()


def _arm_serve_idle():
    if _serve["timer"]:
        _serve["timer"].cancel()

    def idle():
        if _serve["open"] <= 0:
            serve_stop()
        else:
            _arm_serve_idle()
    t = threading.Timer(IDLE_SECONDS, idle)
    t.daemon = True
    t.start()
    _serve["timer"] = t


def serve_connect(conn: socket.socket, read) -> bool:
    """An authenticated tunnel from the asking computer to the local rpc-server. False if it isn't running."""
    port = _serve["port"]
    if not port or not serving():
        return False
    try:
        back = socket.create_connection(("127.0.0.1", port), timeout=10)
    except OSError:
        return False
    back.settimeout(None)
    _serve["open"] += 1
    try:
        pipe(conn, back, read_a=read)
    finally:
        _serve["open"] -= 1
        back.close()
        _arm_serve_idle()
    return True


# ================================================================ the asking computer

_st = {"proc": None, "port": None, "model": None, "peer": None, "relay": None, "last": 0.0, "timer": None,
       "ctx": MAX_CTX}
_mu = threading.Lock()
_bad: dict = {}  # model -> when it failed
_blob_cache: dict = {}
_peer_cache = {"at": 0.0, "peer": None}


def enabled() -> bool:
    from . import peers
    return bool(peers._load().get("pool"))


def blob(model: str) -> Path | None:
    """The GGUF file Ollama keeps for a model (its FROM line)."""
    if model in _blob_cache:
        return _blob_cache[model]
    path = None
    try:
        req = urllib.request.Request(setup.host() + "/api/show", json.dumps({"model": model}).encode(),
                                     {"Content-Type": "application/json"})
        info = json.loads(urllib.request.urlopen(req, timeout=10).read())
        for line in (info.get("modelfile") or "").splitlines():
            m = re.match(r"\s*FROM\s+(.+?)\s*$", line)
            if m and Path(m.group(1)).is_file():
                path = Path(m.group(1))
                break
    except Exception:
        path = None
    _blob_cache[model] = path
    return path


def helper() -> dict | None:
    """The paired computer with the most graphics memory that lends it: {id, url, token, name, vram_mb}."""
    if time.time() - _peer_cache["at"] < 60:
        return _peer_cache["peer"]
    from . import peers
    best = None
    try:
        rows = peers.statuses()
    except Exception:
        rows = []
    paired = peers._load()["paired"]
    for r in rows:
        s = r.get("_s") or {}
        vram = int((s.get("gpu") or {}).get("vram_mb") or 0)
        if r["online"] and s.get("pool") and vram > 0 and r["id"] in paired:
            if not best or vram > best["vram_mb"]:
                best = dict(paired[r["id"]], id=r["id"], vram_mb=vram, busy=bool(r.get("busy")))
    _peer_cache.update(at=time.time(), peer=best)
    return best


def worth_it(size_mb: float, here_mb: float, there_mb: float) -> bool:
    """Pool only when the model is too big for this card alone but fits both (with room for its memory)."""
    return size_mb > 0.85 * here_mb and here_mb + there_mb >= 1.15 * size_mb


def use(model: str) -> bool:
    """Should this reply run across both computers?"""
    try:
        if not enabled():
            return False
        from .solvers.llm import _on_cpu
        if _on_cpu():
            return False
        if time.time() - _bad.get(model, 0) < RETRY_AFTER:
            return False
        p = _st["proc"]
        if p and p.poll() is None and _st["model"] == model:
            return True
        f = blob(model)
        if not f:
            return False
        from . import peers
        here = int(peers.local_gpu().get("vram_mb") or 0)
        h = helper()
        return bool(h) and not h.get("busy") and worth_it(f.stat().st_size / 2**20, here, h["vram_mb"])
    except Exception:
        return False


def stop():
    """Stop llama-server and the relay here, and tell the other computer it can stop lending."""
    with _mu:
        p, relay, peer = _st["proc"], _st["relay"], _st["peer"]
        _st.update(proc=None, port=None, model=None, peer=None, relay=None)
        if _st["timer"]:
            _st["timer"].cancel()
            _st["timer"] = None
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=15)
        except Exception:
            p.kill()
    if relay:
        try:
            relay.close()
        except OSError:
            pass
    if peer:
        from . import peers
        try:
            peers._http(peer["url"] + "/peer/pool/stop", {}, peer=peer, timeout=5).read()
        except Exception:
            pass


def running() -> bool:
    p = _st["proc"]
    return bool(p and p.poll() is None)


def _arm_idle():
    if _st["timer"]:
        _st["timer"].cancel()

    def idle():
        if time.time() - _st["last"] >= IDLE_SECONDS - 1:
            stop()
    t = threading.Timer(IDLE_SECONDS, idle)
    t.daemon = True
    t.start()
    _st["timer"] = t


def tunnel(peer: dict) -> tuple:
    """(socket, bytes already read) of an authenticated connection to the other computer's rpc-server, through its ORACLE peer listener."""
    from . import peers
    u = urllib.request.urlparse(peer["url"])
    s = socket.create_connection((u.hostname, u.port or peers.PORT), timeout=15)
    req = (f"POST /peer/pool/connect HTTP/1.1\r\nHost: {u.hostname}\r\nX-Oracle-Peer: {peers._load()['id']}\r\n"
           f"Authorization: Bearer {peer['token']}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
    s.sendall(req.encode())
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = s.recv(4096)
        if not chunk:
            s.close()
            raise Unavailable("the other computer closed the pooling connection")
        buf += chunk
        if len(buf) > 65536:
            s.close()
            raise Unavailable("the other computer sent a strange reply")
    head, rest = buf.split(b"\r\n\r\n", 1)
    if not head.startswith(b"HTTP/1.") or head.split(b" ", 2)[1] != b"200":
        s.close()
        raise Unavailable("the other computer refused the pooling connection: " + head.split(b"\r\n")[0].decode(
            "latin-1", "replace"))
    s.settimeout(None)
    return s, rest  # rest: bytes of the RPC stream that came with the reply


def _relay(peer: dict) -> tuple:
    """A listener on 127.0.0.1 that llama-server treats as the rpc-server; each connection is tunnelled."""
    ls = socket.socket()
    ls.bind(("127.0.0.1", 0))
    ls.listen(8)
    port = ls.getsockname()[1]

    def serve():
        while True:
            try:
                c, _ = ls.accept()
            except OSError:
                return

            def one(c=c):
                try:
                    t, rest = tunnel(peer)
                except Exception:
                    c.close()
                    return
                if rest:
                    c.sendall(rest)
                try:
                    pipe(c, t)
                finally:
                    c.close(); t.close()
            threading.Thread(target=one, daemon=True).start()
    threading.Thread(target=serve, daemon=True, name="oracle-pool-relay").start()
    return ls, port


def _health(port: int, timeout: float = 3) -> bool:
    try:
        r = urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout)
        return r.status == 200
    except Exception:
        return False


def start(model: str, ctx: int, say=None):
    """Load the model across this computer and the helper. Raises Unavailable (and remembers the failure)."""
    say = say or (lambda m: None)
    from . import llamacpp, imagegen, peers
    try:
        with _mu:
            p = _st["proc"]
            if p and p.poll() is None and _st["model"] == model:
                return
        stop()
        f = blob(model)
        h = helper()
        if not f or not h:
            raise Unavailable("no model file or no computer to pool with")
        srv, _ = llamacpp.ensure(say)
        say(f"asking {h.get('name') or 'the other computer'} to lend its graphics card")
        try:
            peers._http(h["url"] + "/peer/pool/start", {}, peer=h, timeout=900).read()
        except Exception as e:
            raise Unavailable(f"the other computer couldn't start lending its card ({e})")
        imagegen.free_gpu_memory()  # Ollama's copy and any picture model leave this card
        relay, rport = _relay(h)
        port = _free_port()
        ctx = max(4096, min(int(ctx), MAX_CTX))
        cmd = [str(srv), "-m", str(f), "--rpc", f"127.0.0.1:{rport}", "-ngl", "999", "-c", str(ctx),
               "-np", "1",
               "--host", "127.0.0.1", "--port", str(port), "--jinja"]
        log = []
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             cwd=str(srv.parent), **_nowin())
        threading.Thread(target=lambda: [log.append(l.rstrip()) or log.__delitem__(slice(0, -20)) for l in p.stdout],
                         daemon=True).start()
        with _mu:
            _st.update(proc=p, port=port, model=model, peer=h, relay=relay, ctx=ctx, last=time.time())
        say(f"loading {model} across both computers (the first time, its share is sent over the network; "
            "a wired connection is much faster than Wi-Fi)")
        t0 = time.time()
        while time.time() - t0 < LOAD_TIMEOUT:
            if jobs.cancelled():
                stop()
                jobs.check()
            if p.poll() is not None:
                raise Unavailable("llama.cpp stopped while loading: " + " ".join(log[-4:])[:400])
            if _health(port):
                _arm_idle()
                return
            time.sleep(1)
        raise Unavailable("the model took too long to load across both computers")
    except Unavailable:
        _bad[model] = time.time()
        stop()
        raise
    except Exception as e:
        _bad[model] = time.time()
        stop()
        raise Unavailable(str(e))


def parse_sse(lines, on_token=None):
    """Read llama-server's streamed reply: yields nothing, returns (text, timings). Thinking goes in <think>."""
    parts, thinking, timings = [], None, {}

    def emit(s):
        parts.append(s)
        if on_token:
            on_token(s)
    for raw in lines:
        line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except ValueError:
            continue
        jobs.check()
        if chunk.get("timings"):
            timings = chunk["timings"]
        for ch in chunk.get("choices") or []:
            d = ch.get("delta") or {}
            th, tok = d.get("reasoning_content") or "", d.get("content") or ""
            if th:
                if thinking is None:
                    thinking = True
                    emit("<think>")
                emit(th)
            if tok:
                if thinking:
                    thinking = False
                    emit("</think>\n")
                emit(tok)
    if thinking:
        emit("</think>\n")
    return "".join(parts), timings


def chat(model: str, messages: list, temperature: float, on_token=None, max_tokens=None, ctx: int = MAX_CTX,
         think: bool = False, say=None) -> str:
    """One reply from the pooled model. Raises Unavailable if nothing has been produced yet."""
    from . import perf, activity
    say = say or activity.status
    start(model, ctx, say)
    _st["last"] = time.time()
    body = {"messages": [{"role": x.get("role", "user"), "content": x.get("content", "")} for x in messages],
            "stream": True, "temperature": temperature, "timings_per_token": False,
            "chat_template_kwargs": {"enable_thinking": bool(think)}}
    if max_tokens:
        body["max_tokens"] = int(max_tokens)
    req = urllib.request.Request(f"http://127.0.0.1:{_st['port']}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    got = [False]

    def tok(s):
        got[0] = True
        if on_token:
            on_token(s)
    try:
        with urllib.request.urlopen(req, timeout=900) as r, jobs.abortable(r):
            text, timings = parse_sse(r, tok)
    except jobs.Cancelled:
        raise
    except Exception as e:
        if not got[0]:
            _bad[model] = time.time()
            stop()
            raise Unavailable(str(e))
        raise
    finally:
        _st["last"] = time.time()
        _arm_idle()
    n = int(timings.get("predicted_n") or 0)
    perf.add("language model (both computers)", time.time() - t0, model=model,
             prompt_tokens=int(timings.get("prompt_n") or 0),
             prompt_seconds=round((timings.get("prompt_ms") or 0) / 1000, 2), tokens=n,
             tps=round(timings["predicted_per_second"], 1) if timings.get("predicted_per_second") else None)
    return text
