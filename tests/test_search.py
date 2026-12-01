"""Web search: parsing, fallbacks, page reading, and how answers use sources (all offline)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from oracle import Oracle, search
from oracle.core import Answer

DDG_PAGE = """<div class="result"><a rel="nofollow" class="result__a"
 href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fa%3Fx%3D1&amp;rut=z">Example <b>A</b></a>
 <a class="result__snippet" href="#">Snippet <b>one</b> &amp; more</a></div>
<div class="result"><a class="result__a" href="https://duckduckgo.com/y.js?ad=1">An ad</a></div>
<div class="result"><a class="result__a" href="https://example.com/b">Example B</a>
 <div class="result__snippet">Second snippet</div></div>"""


def test_parse_duckduckgo():
    r = search.parse_ddg(DDG_PAGE)
    assert [x["url"] for x in r] == ["https://example.org/a?x=1", "https://example.com/b"]  # ad dropped, link decoded
    assert r[0]["title"] == "Example A" and r[0]["snippet"] == "Snippet one & more"


def test_readable_text_keeps_the_article_and_drops_clutter():
    page = ("<html><head><title>T</title><script>var x=1</script></head><body><nav>Home | About | Contact us now</nav>"
            "<div>We use cookies to improve your experience on this site.</div>"
            "<article><p>The first paragraph of the actual article explains the main finding clearly.</p>"
            "<p>A second paragraph adds supporting detail about the finding.</p></article>"
            "<footer>Copyright 2026. All rights reserved. Privacy policy.</footer></body></html>")
    t = search.readable_text(page)
    assert "main finding" in t and "supporting detail" in t
    assert "var x" not in t and "cookies" not in t and "All rights reserved" not in t and "Home | About" not in t


def test_needs_search():
    assert search.needs_search("Who won the 2026 World Cup?")
    assert search.needs_search("What's the weather like in Lisbon this week?")
    for q in ["write a poem about the sea", "translate hello into French", "hello", "brainstorm names for a cat"]:
        assert not search.needs_search(q)


def _serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def test_falls_back_to_wikipedia_when_duckduckgo_refuses(monkeypatch):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):  # DuckDuckGo's "are you a bot" page
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200); self.end_headers(); self.wfile.write(b'<div class="anomaly-modal">check</div>')
        def do_GET(self):  # Wikipedia API
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps({"query": {"search": [{"title": "Ada Lovelace",
                                                               "snippet": "English <span>mathematician</span>"}]}}).encode())
    srv, base = _serve(H)
    monkeypatch.setattr(search, "DDG_URL", base + "/html/")
    monkeypatch.setattr(search, "WIKI_URL", base + "/w/api.php")
    try:
        results, provider = search.search("Ada Lovelace")
        assert provider == "Wikipedia" and results[0]["url"] == base + "/wiki/Ada_Lovelace"
        assert results[0]["snippet"] == "English mathematician"
    finally:
        srv.shutdown()


def test_every_provider_down_raises(monkeypatch):
    monkeypatch.setattr(search, "DDG_URL", "http://127.0.0.1:9/html/")
    monkeypatch.setattr(search, "WIKI_URL", "http://127.0.0.1:9/w/api.php")
    with pytest.raises(search.SearchError):
        search.search("anything")


def test_refuses_non_web_urls():
    with pytest.raises(search.SearchError):
        search.read("file:///etc/passwd")


class RecordingLLM:
    model = "m"

    def __init__(self):
        self.calls = []

    def available(self):
        return True

    def solve(self, q, hint=None, on_token=None, on_status=None, sources=None, **kw):
        self.calls.append(sources)
        return Answer("Paris [1]", "local-llm:m+web" if sources else "local-llm:m", 0.8, [], format="markdown",
                      meta={"kind": "sourced", "sources": sources, "cited": [1]} if sources else {})


FAKE_SOURCES = {"provider": "DuckDuckGo", "sources": [{"n": 1, "title": "Paris", "url": "https://x/p", "snippet": "s", "text": "t"}]}


def test_open_questions_get_sources(monkeypatch):
    monkeypatch.setattr(search, "research", lambda q, on_status=None, **kw: FAKE_SOURCES)
    o = Oracle(use_llm=False, web=True); o.llm = RecordingLLM()
    a = o.ask("What is the capital of France?")
    assert o.llm.calls[0] == FAKE_SOURCES["sources"] and a.meta["kind"] == "sourced"
    assert a.reasoning[0].startswith("Searched DuckDuckGo")


def test_web_off_never_searches(monkeypatch):
    monkeypatch.setattr(search, "research", lambda *a, **k: pytest.fail("searched while web search was off"))
    o = Oracle(use_llm=False, web=True); o.llm = RecordingLLM()
    o.ask("What is the capital of France?", web=False)
    o2 = Oracle(use_llm=False, web=False); o2.llm = RecordingLLM()
    o2.ask("What is the capital of France?")
    assert o.llm.calls == [None] and o2.llm.calls == [None]


def test_exact_engines_never_search(monkeypatch):
    monkeypatch.setattr(search, "research", lambda *a, **k: pytest.fail("searched for a math question"))
    o = Oracle(use_llm=False, web=True); o.llm = RecordingLLM()
    o.ask("What is 2^10 + 3*4?")
    assert o.llm.calls == [None]  # the model answers, without web sources
    assert o.ask("What is 2^10 + 3*4?", force="exact").answer == "1036"


def test_offline_falls_back_to_the_model(monkeypatch):
    def down(q, on_status=None):
        raise search.SearchError("DuckDuckGo: no network; Wikipedia: no network")
    monkeypatch.setattr(search, "research", down)
    o = Oracle(use_llm=False, web=True); o.llm = RecordingLLM()
    notes = []
    a = o.ask("Who is the president of Iceland?", on_status=notes.append)
    assert o.llm.calls == [None] and "Web search failed" in a.reasoning[0]
    assert any("web search unavailable" in n for n in notes)
