"""Connecting to GitHub and Google, and publishing/saving through them (all with stand-in servers)."""
import base64
import json
import urllib.error
import urllib.parse

import pytest

from oracle import connections as cn, setup


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    monkeypatch.delenv("ORACLE_GITHUB_TOKEN", raising=False)
    return tmp_path


def test_github_connect_checks_the_token(home, monkeypatch):
    monkeypatch.setattr(cn, "_http", lambda url, data=None, headers=None, method=None, timeout=60:
                        (200, {"login": "dread", "name": "D"}, {}) if "Bearer good" in str(headers) else (401, {}, {}))
    with pytest.raises(cn.ConnectionError_):
        cn.github_connect("bad")
    assert cn.github_connect("good")["user"] == "dread"
    assert cn.status()["github"] == {"connected": True, "user": "dread"}
    assert "good" not in json.dumps(cn.status())
    cn.github_disconnect()
    assert cn.status()["github"]["connected"] is False


def test_publish_repo_makes_one_commit_with_every_file(home, monkeypatch):
    calls = []

    def gh(method, path, payload=None):
        calls.append((method, path, payload))
        if path == "/user/repos":
            if payload["name"] == "my-game":
                raise cn.ConnectionError_("GitHub: name already exists on this account (HTTP 422)")
            return {"full_name": "dread/" + payload["name"], "html_url": "https://github.com/dread/" + payload["name"],
                    "default_branch": "main"}
        if "/git/ref/" in path:
            return {"object": {"sha": "c0"}}
        if "/git/commits/c0" in path:
            return {"tree": {"sha": "t0"}}
        if path.endswith("/git/blobs"):
            return {"sha": "b" + str(len(calls))}
        if path.endswith("/git/trees"):
            return {"sha": "t1"}
        if path.endswith("/git/commits"):
            return {"sha": "c1"}
        if path.endswith("/pages"):
            return {"html_url": "https://dread.github.io/my-game-2/"}
        return {}
    monkeypatch.setattr(cn, "_gh", gh)
    cn._store(github_user="dread")
    out = cn.publish_repo({"index.html": "<h1>x</h1>", "vendor/lib.js": b"\x00\x01"}, "My Game", pages=True, private=False)
    assert out["repo"] == "dread/my-game-2" and out["pages_url"].endswith("my-game-2/")
    blobs = [p for m, path, p in calls if path.endswith("/git/blobs")]
    assert base64.b64decode(blobs[1]["content"]) == b"\x00\x01"
    tree = next(p for m, path, p in calls if path.endswith("/git/trees"))
    assert {t["path"] for t in tree["tree"]} == {"index.html", "vendor/lib.js"} and tree["base_tree"] == "t0"
    assert ("PATCH", "/repos/dread/my-game-2/git/refs/heads/main", {"sha": "c1"}) in calls


def test_google_sign_in_uses_pkce_and_stores_refresh_token(home, monkeypatch):
    with pytest.raises(cn.ConnectionError_):
        cn.google_setup("not-a-client", "x")
    cn.google_setup("123-abc.apps.googleusercontent.com", "sec")
    url = cn.google_auth_url("http://127.0.0.1:47777/api/google/callback")
    q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert q["code_challenge_method"] == ["S256"] and "drive.file" in q["scope"][0] and q["access_type"] == ["offline"]
    idt = "x." + base64.urlsafe_b64encode(json.dumps({"email": "me@example.com"}).encode()).decode().rstrip("=") + ".y"
    sent = {}

    def http(url, data=None, headers=None, method=None, timeout=60):
        sent.update(urllib.parse.parse_qs(data.decode()))
        return 200, {"access_token": "a1", "refresh_token": "r1", "expires_in": 3600, "id_token": idt}, {}
    monkeypatch.setattr(cn, "_http", http)
    with pytest.raises(cn.ConnectionError_):
        cn.google_callback("code", "wrong-state")
    cn.google_auth_url("http://127.0.0.1:47777/api/google/callback")
    state = next(iter(cn._pending))
    assert cn.google_callback("code", state)["email"] == "me@example.com"
    assert sent["code_verifier"] and sent["grant_type"] == ["authorization_code"]
    assert cn.status()["google"] == {"configured": True, "connected": True, "email": "me@example.com",
                                       "drive_read": False, "gmail_read": False}


def test_drive_upload_is_resumable_into_the_oracle_folder(home, monkeypatch):
    cn._store(google_client={"id": "x.apps.googleusercontent.com", "secret": "s"},
              google={"access": "a", "refresh": "r", "expires": 9e12})
    log = []

    def http(url, data=None, headers=None, method=None, timeout=60):
        log.append((method, url.split("?")[0], headers, data))
        if "folder" in (data or b"").decode(errors="ignore"):
            return 200, {"id": "F1"}, {}
        if "uploadType=resumable" in url:
            return 200, {}, {"Location": "https://upload.example/session1"}
        if url.startswith("https://upload.example"):
            return 200, {"id": "D1", "webViewLink": "https://drive.google.com/d/D1"}, {}
        return 404, {"error": {"message": "nope"}}, {}
    monkeypatch.setattr(cn, "_http", http)
    out = cn.drive_upload(b"# hi", "Notes", "text/markdown", as_doc=True)
    assert out["url"].endswith("D1")
    start = next(x for x in log if "uploadType" in str(x) or x[1].endswith("/files") and x[0] == "POST" and b"Notes" in (x[3] or b""))
    meta = json.loads(start[3])
    assert meta["parents"] == ["F1"] and meta["mimeType"] == "application/vnd.google-apps.document"
    assert log[-1][3] == b"# hi" and log[-1][2]["Authorization"] == "Bearer a"


def test_publishing_refuses_other_websites(home):
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from oracle import server
    from oracle.core import Oracle
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(Oracle(use_llm=False, web=False)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/api/share/github"
    try:
        for headers in ({"Content-Type": "text/plain"}, {"Content-Type": "application/json", "Origin": "https://evil.example"}):
            req = urllib.request.Request(url, b'{"kind":"design","html":"x"}', headers, method="POST")
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(req, timeout=5)
            assert e.value.code == 403
    finally:
        srv.shutdown()
