"""Remote access: other devices must sign in, and some things only the computer itself may do."""
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from oracle import remote, server, setup
from oracle.core import Oracle


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


@pytest.fixture
def remote_srv(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    remote._fails.clear()
    remote.set_password("correct horse battery")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(Oracle(use_llm=False, web=False), remote=True))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def req(url, data=None, cookie=None, method=None, ctype="application/x-www-form-urlencoded"):
    h = {"Content-Type": ctype}
    if cookie:
        h["Cookie"] = cookie
    opener = urllib.request.build_opener(NoRedirect)
    try:
        r = opener.open(urllib.request.Request(url, data, h, method=method), timeout=10)
        return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def login(base, pw):
    return req(base + "/api/remote/login", urllib.parse.urlencode({"password": pw}).encode())


def test_everything_needs_sign_in(remote_srv):
    code, body, _ = req(remote_srv + "/")
    assert code == 200 and b"Sign in" in body and b"What do you seek" not in body
    assert req(remote_srv + "/api/status")[0] == 401
    assert req(remote_srv + "/api/stream", b'{"question":"2+2"}', ctype="application/json")[0] == 401
    assert req(remote_srv + "/icon.png")[0] == 200  # needed for the sign-in page and home-screen icon


def test_sign_in_then_use_then_sign_out(remote_srv):
    code, body, _ = login(remote_srv, "wrong")
    assert code == 401 and b"Wrong password" in body
    code, _, h = login(remote_srv, "correct horse battery")
    assert code == 303 and "HttpOnly" in h["Set-Cookie"] and "SameSite=Strict" in h["Set-Cookie"]
    cookie = h["Set-Cookie"].split(";")[0]
    code, body, _ = req(remote_srv + "/", cookie=cookie)
    assert code == 200 and b"What do you seek" in body
    assert req(remote_srv + "/api/status", cookie=cookie)[0] == 200
    for local_only in ("/api/remote/settings", "/api/connections/github", "/api/updates/restart"):
        assert req(remote_srv + local_only, b"{}", cookie, ctype="application/json")[0] == 403, local_only
    assert req(remote_srv + "/api/remote/logout", cookie=cookie)[0] == 303
    assert req(remote_srv + "/api/status", cookie=cookie)[0] == 401


def test_guessing_is_locked_out(remote_srv):
    for _ in range(5):
        login(remote_srv, "nope")
    assert login(remote_srv, "correct horse battery")[0] == 429


def test_password_rules_and_sign_out_everywhere(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    with pytest.raises(ValueError):
        remote.set_password("short")
    with pytest.raises(ValueError):
        remote.enable(True)  # no password yet
    remote.set_password("a long password")
    t = remote.new_session("phone")
    assert remote.valid(t) and remote.settings()["devices"] == 1
    remote.sign_out_everywhere()
    assert not remote.valid(t)
    t2 = remote.new_session()
    remote.set_password("another long password")  # changing the password signs everyone out
    assert not remote.valid(t2)
    assert "a long password" not in (tmp_path / "remote.json").read_text()


def test_local_window_needs_no_sign_in(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(Oracle(use_llm=False, web=False)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        code, body, _ = req(f"http://127.0.0.1:{srv.server_port}/api/remote")
        assert code == 200 and b'"remote": false' in body
    finally:
        srv.shutdown()
