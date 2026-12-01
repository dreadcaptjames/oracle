"""Choosing a search engine: Google, Brave, SearXNG or DuckDuckGo, with fallbacks."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from oracle import search, setup


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    for k in ("ORACLE_GOOGLE_API_KEY", "ORACLE_GOOGLE_CX", "ORACLE_BRAVE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


@pytest.fixture
def fake_api(monkeypatch):
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            seen.append((self.path, dict(self.headers)))
            if self.path.startswith("/google"):
                if "key=good" not in self.path:
                    self.send_response(403); self.end_headers()
                    self.wfile.write(json.dumps({"error": {"message": "API key not valid"}}).encode()); return
                body = {"items": [{"title": "Paris - Wikipedia", "link": "https://en.wikipedia.org/wiki/Paris",
                                   "snippet": "Capital of France"}]}
            elif self.path.startswith("/brave"):
                body = {"web": {"results": [{"title": "<b>Paris</b>", "url": "https://paris.fr", "description": "City"}]}}
            elif self.path.startswith("/sx/search"):
                body = {"results": [{"title": "Paris", "url": "https://example.org/paris", "content": "via Google"}]}
            else:
                self.send_response(404); self.end_headers(); return
            raw = json.dumps(body).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(raw)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    monkeypatch.setattr(search, "GOOGLE_URL", base + "/google")
    monkeypatch.setattr(search, "BRAVE_URL", base + "/brave")
    monkeypatch.setattr(search, "search_ddg", lambda q, n: [{"title": "DDG", "url": "https://ddg.example", "snippet": ""}])
    yield base, seen
    srv.shutdown()


def test_google_with_your_key(home, fake_api):
    search.set_settings({"provider": "google", "google_key": "good", "google_cx": "abc123"})
    res, prov = search.search("capital of France", 5)
    assert prov == "Google" and res[0]["url"].endswith("/wiki/Paris")
    assert "cx=abc123" in fake_api[1][-1][0] and search.fallback_note(prov) is None
    st = search.settings()
    assert st["google_ready"] and "good" not in json.dumps(st)  # the key is never sent back to the window


def test_bad_key_falls_back_and_says_so(home, fake_api):
    search.set_settings({"provider": "google", "google_key": "bad", "google_cx": "abc"})
    res, prov = search.search("x", 5)
    assert prov == "DuckDuckGo" and "Google didn't answer" in search.fallback_note(prov)
    search.set_settings({"fallback": False})
    with pytest.raises(search.SearchError, match="API key was refused"):
        search.search("x", 5)


def test_brave_and_searxng(home, fake_api):
    base, seen = fake_api
    search.set_settings({"provider": "brave", "brave_key": "bk"})
    res, prov = search.search("paris", 5)
    assert prov == "Brave Search" and res[0]["title"] == "Paris" and seen[-1][1].get("X-Subscription-Token") == "bk"
    search.set_settings({"provider": "searxng", "searxng_url": base + "/sx"})
    res, prov = search.search("paris", 5)
    assert prov == "SearXNG" and "format=json" in seen[-1][0]
    with pytest.raises(search.SearchError):
        search.set_settings({"searxng_url": "javascript:alert(1)"})


def test_missing_key_explains_where_to_add_it(home, fake_api):
    search.set_settings({"provider": "google", "fallback": False})
    with pytest.raises(search.SearchError, match="Settings"):
        search.search("x", 3)
