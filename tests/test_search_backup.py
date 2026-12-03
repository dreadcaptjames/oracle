import pytest

from oracle import search

MOJEEK = """<html><body><ul class="results-standard">
<li class="r1"><a class="ob" href="https://ramen.example/best"><p class="i">ramen.example</p></a>
<h2><a class="title" href="https://ramen.example/best">Best Ramen in Seattle &amp; More</a></h2>
<p class="s">Ten bowls worth the wait, ranked by locals.</p></li>
<li class="r2"><h2><a class="title" href="https://www.mojeek.com/about">internal</a></h2></li>
<li class="r3"><h2><a href="https://food.example/guide">Seattle noodle guide</a></h2><p class="s">Where to slurp.</p></li>
</ul></body></html>"""


def test_parse_mojeek():
    r = search.parse_mojeek(MOJEEK)
    assert [x["url"] for x in r] == ["https://ramen.example/best", "https://food.example/guide"]
    assert r[0]["title"] == "Best Ramen in Seattle & More" and "Ten bowls" in r[0]["snippet"]


def test_order_cooldown_and_memory(monkeypatch):
    calls = []
    pages = {"ddg": '<div id="anomaly-modal">are you human</div>', "mojeek": MOJEEK}

    def fake_get(url, data=None, timeout=10, limit=0):
        kind = "ddg" if "duckduckgo" in url else "mojeek" if "mojeek" in url else "wiki"
        calls.append(kind)
        if kind == "wiki":
            raise OSError("down")
        return pages[kind], "text/html"
    monkeypatch.setattr(search, "_get", fake_get)
    res, who = search.search("best ramen in seattle")
    assert who == "Mojeek" and calls == ["ddg", "mojeek"]  # DuckDuckGo's bot check -> Mojeek
    res, who = search.search("Best  ramen in Seattle")  # same question: remembered, nothing fetched
    assert who == "Mojeek" and calls == ["ddg", "mojeek"]
    search.search("another question")  # DuckDuckGo is resting: not even asked
    assert calls == ["ddg", "mojeek", "mojeek"]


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
    assert "DuckDuckGo" in str(e.value) and "Mojeek" in str(e.value) and "Wikipedia" in str(e.value)
