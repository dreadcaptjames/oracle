import pytest

from oracle import search

WIKI = '{"query": {"search": [{"title": "Ramen", "snippet": "Japanese noodle soup"}]}}'


def test_order_cooldown_and_memory(monkeypatch):
    calls = []
    pages = {"ddg": '<div id="anomaly-modal">are you human</div>', "wiki": WIKI}

    def fake_get(url, data=None, timeout=10, limit=0):
        kind = "ddg" if "duckduckgo" in url else "wiki"
        calls.append(kind)
        return pages[kind], "text/html"
    monkeypatch.setattr(search, "_get", fake_get)
    res, who = search.search("best ramen in seattle")
    assert who == "Wikipedia" and calls == ["ddg", "wiki"]  # DuckDuckGo's bot check -> next provider
    res, who = search.search("Best  ramen in Seattle")  # same question: remembered, nothing fetched
    assert who == "Wikipedia" and calls == ["ddg", "wiki"]
    search.search("another question")  # DuckDuckGo is resting: not even asked
    assert calls == ["ddg", "wiki", "wiki"]


def test_ddg_is_paced(monkeypatch):
    times = []
    monkeypatch.setattr(search, "_get", lambda *a, **k: (times.append(search._time.time()) or "", "text/html"))
    monkeypatch.setattr(search, "DDG_GAP", 0.3)
    search.search_ddg("a", 3)
    search.search_ddg("b", 3)
    assert times[1] - times[0] >= 0.29


def test_pages_are_remembered(monkeypatch):
    n = []
    monkeypatch.setattr(search, "_get", lambda *a, **k: (n.append(1) or "<html><p>" + "Useful text. " * 40 + "</p></html>",
                                                         "text/html"))
    assert search.read("https://x.example/a") == search.read("https://x.example/a") and len(n) == 1


def test_all_fail_explains(monkeypatch):
    def boom(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(search, "_get", boom)
    with pytest.raises(search.SearchError) as e:
        search.search("anything")
    assert "DuckDuckGo" in str(e.value) and "SearXNG" in str(e.value) and "Wikipedia" in str(e.value)
