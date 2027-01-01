"""Remote access: use ORACLE from your phone, tablet or another computer.

Off until you turn it on (Settings → Remote access) and set a password. Then a second
listener opens on port 47778 for other devices, while the desktop window keeps its own
private address on this computer:

  * every request from another device must be signed in (a password, then a session
    cookie that lasts 30 days on that device; Sign out everywhere ends them all)
  * repeated wrong passwords lock that device out for a while
  * a few things only work on the computer itself: remote-access settings, connecting
    accounts, installing updates, and opening folders or files on the computer's screen
  * jobs from every device share one queue, so the GPU never runs two at once

At home it works over your Wi-Fi. Away from home, install Tailscale (free) on this computer
and on your phone: it connects them privately and encrypts everything, without opening
anything to the internet. ORACLE shows its Tailscale address when Tailscale is running.
(Plain Wi-Fi traffic isn't encrypted, so on networks you don't trust, use Tailscale.)
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time

from . import setup

PORT = int(os.environ.get("ORACLE_REMOTE_PORT", "47778"))
SESSION_DAYS = 30
COOKIE = "oracle_session"
LOCAL_ONLY = re.compile(
    r"^/api/(remote/(?!login|logout|whoami)|peers|connections/|updates/(restart|settings|rollback)|"
    r"image/models/(token|open)|storage/|library/open|metasearch|code/open-local|fonts/open|design/open|projects/open|video/open|audio/open|image/open)")

_server = {"srv": None, "thread": None}
_fails: dict = {}
_lock = threading.Lock()


def _path():
    return setup.data_dir() / "remote.json"


def _load() -> dict:
    try:
        return json.loads(_path().read_text())
    except Exception:
        return {}


def _save(d: dict):
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    tmp.replace(p)
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass


def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000).hex()


def set_password(password: str):
    if len(password) < 8:
        raise ValueError("use a password of at least 8 characters")
    salt = secrets.token_bytes(16)
    d = _load()
    d.update(salt=salt.hex(), hash=_hash(password, salt), sessions={})  # a new password signs everyone out
    _save(d)


def has_password() -> bool:
    return bool(_load().get("hash"))


def check_password(password: str, client: str = "") -> bool:
    now = time.time()
    with _lock:
        f = _fails.get(client, [])
        f = [t for t in f if now - t < 600]
        _fails[client] = f
        if len(f) >= 5:
            raise PermissionError("too many wrong passwords; try again in 10 minutes")
    d = _load()
    if not d.get("hash"):
        return False
    ok = hmac.compare_digest(_hash(password, bytes.fromhex(d["salt"])), d["hash"])
    if not ok:
        with _lock:
            _fails.setdefault(client, []).append(now)
    return ok


def new_session(device: str = "") -> str:
    tok = secrets.token_urlsafe(32)
    d = _load()
    sessions = {k: v for k, v in (d.get("sessions") or {}).items() if v.get("expires", 0) > time.time()}
    sessions[hashlib.sha256(tok.encode()).hexdigest()] = {"expires": time.time() + SESSION_DAYS * 86400,
                                                          "device": device[:120], "created": time.time()}
    d["sessions"] = sessions
    _save(d)
    return tok


def valid(token: str | None) -> bool:
    if not token:
        return False
    s = (_load().get("sessions") or {}).get(hashlib.sha256(token.encode()).hexdigest())
    return bool(s and s.get("expires", 0) > time.time())


def end_session(token: str | None):
    if not token:
        return
    d = _load()
    (d.get("sessions") or {}).pop(hashlib.sha256(token.encode()).hexdigest(), None)
    _save(d)


def sign_out_everywhere():
    d = _load()
    d["sessions"] = {}
    _save(d)


def token_from(headers) -> str | None:
    for part in (headers.get("Cookie") or "").split(";"):
        k, _, v = part.strip().partition("=")
        if k == COOKIE:
            return v
    return None


# ---------------------------------------------------------------- addresses

def _tailscale_ip() -> str | None:
    exe = shutil.which("tailscale") or next((p for p in (r"C:\Program Files\Tailscale\tailscale.exe",
                                                          "/Applications/Tailscale.app/Contents/MacOS/Tailscale")
                                             if os.path.exists(p)), None)
    if exe:
        try:
            kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
            out = subprocess.run([exe, "ip", "-4"], capture_output=True, text=True, timeout=5, **kw).stdout.split()
            if out and re.fullmatch(r"\d+\.\d+\.\d+\.\d+", out[0]):
                return out[0]
        except Exception:
            pass
    for ip in _all_ips():  # Tailscale addresses are in 100.64.0.0/10
        a, b = (int(x) for x in ip.split(".")[:2])
        if a == 100 and 64 <= b <= 127:
            return ip
    return None


def _all_ips() -> list:
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except Exception:
        pass
    return sorted(i for i in ips if not i.startswith("127."))


def lan_ip() -> str | None:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.0.1", 9))  # no packet is sent; this just picks the outgoing interface
        ip = s.getsockname()[0]
        s.close()
        return None if ip.startswith("127.") else ip
    except Exception:
        ips = [i for i in _all_ips() if i.startswith(("192.168.", "10.", "172."))]
        return ips[0] if ips else None


def addresses() -> dict:
    lan, ts = lan_ip(), _tailscale_ip()
    return {"lan": f"http://{lan}:{PORT}" if lan else None, "tailscale": f"http://{ts}:{PORT}" if ts else None,
            "hostname": socket.gethostname()}


# ---------------------------------------------------------------- the listener

def settings() -> dict:
    d = _load()
    sessions = [v for v in (d.get("sessions") or {}).values() if v.get("expires", 0) > time.time()]
    return {"enabled": bool(d.get("enabled")), "password": bool(d.get("hash")), "port": PORT,
            "running": _server["srv"] is not None, "devices": len(sessions),
            "addresses": addresses() if d.get("enabled") else {}}


def enable(on: bool, oracle=None, lock=None) -> dict:
    d = _load()
    if on and not d.get("hash"):
        raise ValueError("set a password first")
    d["enabled"] = bool(on)
    _save(d)
    if on and oracle is not None:
        start(oracle, lock)
    elif not on:
        stop()
    return settings()


def start(oracle, lock=None) -> bool:
    if _server["srv"] is not None or not _load().get("enabled") or not _load().get("hash"):
        return False
    from http.server import ThreadingHTTPServer
    from .server import make_handler
    try:
        srv = ThreadingHTTPServer(("0.0.0.0", PORT), make_handler(oracle, remote=True, lock=lock))
    except OSError as e:
        setup._say(None, f"remote access couldn't start on port {PORT}: {e}")
        return False
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, daemon=True, name="oracle-remote")
    t.start()
    _server.update(srv=srv, thread=t)
    return True


def stop():
    srv = _server["srv"]
    if srv is not None:
        _server.update(srv=None, thread=None)
        threading.Thread(target=srv.shutdown, daemon=True).start()


LOGIN_PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>ORACLE · sign in</title>
<meta name="theme-color" content="#07060d"><link rel="manifest" href="/manifest.webmanifest">
<link rel="icon" href="/icon.png"><link rel="apple-touch-icon" href="/icon.png">
<style>body{margin:0;min-height:100vh;display:grid;place-items:center;background:radial-gradient(900px 500px at 50% -10%,#1d1638,#07060d);
color:#e9e4ff;font:16px system-ui,sans-serif}form{width:min(22rem,90vw);display:grid;gap:.9rem;text-align:center}
h1{font:300 1.8rem Georgia,serif;letter-spacing:.4em;margin:.2rem 0 1rem}img{width:72px;margin:auto}
input{font:inherit;padding:.75rem .9rem;border-radius:.7rem;border:1px solid #3a3260;background:#120f22;color:inherit}
button{font:inherit;padding:.75rem;border-radius:.7rem;border:1px solid #f2c46d;background:#2a2140;color:#fff;cursor:pointer}
p{color:#a99fc9;font-size:.85rem;margin:0}.err{color:#ff8a8a}</style></head><body>
<form method="post" action="/api/remote/login"><img src="/icon.png" alt=""><h1>ORACLE</h1>
<label for="p" style="position:absolute;left:-9999px">Password</label>
<input id="p" name="password" type="password" placeholder="Password" autocomplete="current-password" autofocus required>
<button type="submit">Sign in</button>{msg}<p>This device stays signed in for 30 days.</p></form></body></html>"""


def login_page(msg: str = "") -> bytes:
    import html
    return LOGIN_PAGE.replace("{msg}", f'<p class="err" role="alert">{html.escape(msg)}</p>' if msg else "").encode()


MANIFEST = json.dumps({"name": "ORACLE", "short_name": "ORACLE", "start_url": "/", "display": "standalone",
                       "background_color": "#07060d", "theme_color": "#07060d",
                       "icons": [{"src": "/icon.png", "sizes": "512x512", "type": "image/png"}]}).encode()
