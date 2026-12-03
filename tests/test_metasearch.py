import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from oracle import metasearch, search, setup

yaml = pytest.importorskip("yaml")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    metasearch._state.update(status="off", error=None, proc=None, busy=False)
    return tmp_path


def test_settings_yml_is_valid_and_local_only():
    cfg = yaml.safe_load(metasearch.settings_yml("abc"))
    assert cfg["server"]["bind_address"] == "127.0.0.1" and "json" in cfg["search"]["formats"]
    assert cfg["server"]["limiter"] is False and cfg["valkey"]["url"] is False
    names = {e["name"] for e in cfg["engines"]}
    assert {"google", "bing", "brave", "duckduckgo"} <= names and "mojeek" not in names
    assert all(e["disabled"] is False for e in cfg["engines"])


def test_settings_and_validation(home):
    assert metasearch.settings() == {"enabled": True, "url": ""}
    with pytest.raises(ValueError):
        metasearch.set_settings(url="192.168.1.5:8888")
    st = metasearch.set_settings(url="http://192.168.1.5:8888/")
    assert st["url"] == "http://192.168.1.5:8888" and st["status"] == "external"
    assert metasearch.base_url() == "http://192.168.1.5:8888"
    metasearch.set_settings(enabled=False)
    assert metasearch.base_url() is None


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        assert "format=json" in self.path
        body = {"results": [
            {"url": "https://ramen.example/a", "title": "Best ramen", "content": "Ten bowls", "engines": ["google", "bing"]},
            {"url": "https://ramen.example/a", "title": "dup", "content": "", "engines": ["brave"]},
            {"url": "ftp://nope", "title": "bad"},
            {"url": "https://food.example/b", "title": "Noodle guide", "content": "Where to slurp", "engines": ["brave"]}]}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())


def test_search_uses_searxng_first(home):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        metasearch.set_settings(url=f"http://127.0.0.1:{srv.server_port}")
        res, who = search.search("best ramen in seattle")
        assert who == "SearXNG" and [r["url"] for r in res] == ["https://ramen.example/a", "https://food.example/b"]
        assert res[0]["engines"] == ["google", "bing"] and res[0]["snippet"] == "Ten bowls"
    finally:
        srv.shutdown()


def test_not_ready_falls_back(home, monkeypatch):
    monkeypatch.setattr(search, "_get", lambda url, *a, **k: ('{"query":{"search":[{"title":"Ramen","snippet":"x"}]}}',
                                                              "application/json") if "wikipedia" in url else ("", "text/html"))
    res, who = search.search("ramen")  # SearXNG not installed, DuckDuckGo empty -> Wikipedia
    assert who == "Wikipedia"


def test_install_from_zip(home, monkeypatch, tmp_path):
    import io
    import sys
    import zipfile
    from oracle import songgen
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("searxng-master/requirements.txt", "")
        z.writestr("searxng-master/searx/__init__.py", "")
        z.writestr("searxng-master/searx/webapp.py", "print('hi')\n")
    data = buf.getvalue()

    class Zip(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(data)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Zip)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(metasearch, "SOURCE", f"http://127.0.0.1:{srv.server_port}/master.zip")
    monkeypatch.setattr(songgen, "ensure_python", lambda progress=None: sys.executable)
    try:
        metasearch.install()
    finally:
        srv.shutdown()
    assert metasearch.installed() and (home / "searxng" / "src" / "searx" / "webapp.py").is_file()
    assert not metasearch._stale()
