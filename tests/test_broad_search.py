import datetime
from oracle import search


Q = "I'm asking about HBO's series Lanterns. Speculate about season 2 and who is in the cast"


def test_plan_queries_focus_on_subject():
    qs = search.plan_queries(Q, today=datetime.date(2026, 12, 17))
    assert all("Lanterns" in q for q in qs)
    assert any("cast" in q for q in qs) and any("season 2" in q for q in qs)
    assert not any("speculate" in q.lower() for q in qs)


def test_plan_queries_uses_llm():
    qs = search.plan_queries(Q, llm=lambda p: "1. Lanterns HBO season 2 renewal 2026\n2. Lanterns cast Kyle Chandler")
    assert "Lanterns HBO season 2 renewal 2026" in qs


def test_recent_and_rss():
    assert search.recent(Q) and not search.recent("what is the boiling point of water")
    rss = ("<rss><item><title>Lanterns renewed - Variety</title><link>https://variety.com/x</link>"
           "<description>&lt;b&gt;HBO&lt;/b&gt; renews</description><pubDate>Mon</pubDate></item></rss>")
    r = search.parse_rss(rss)
    assert r[0]["url"] == "https://variety.com/x" and r[0]["snippet"] == "HBO renews"


def test_broad_search_merges_and_survives_failures(monkeypatch):
    def a(q, n):
        return [{"title": "A", "url": "https://en.wikipedia.org/wiki/Lanterns_(TV_series)", "snippet": "s"},
                {"title": "B", "url": "https://b.com/1", "snippet": ""}]

    def b(q, n):
        raise search.SearchError("blocked")

    def c(q, n):
        return [{"title": "B", "url": "https://www.b.com/1/", "snippet": "longer snippet"}]
    monkeypatch.setattr(search, "_cached", lambda *a: None)
    out = search.broad_search(["lanterns cast", "lanterns season 2"], providers=[("A", a), ("B", b), ("C", c)])
    urls = [r["url"] for r in out["results"]]
    assert len(urls) == 2 and "wikipedia" in urls[0]
    assert any("failed" in l for l in out["log"]) and out["provider"] == "A + C"


def test_research_reads_more_pages(monkeypatch):
    monkeypatch.setattr(search, "broad_search", lambda qs, n, news=False, subject="", context="": {
        "results": [{"title": str(i), "url": f"https://x{i}.com", "snippet": ""} for i in range(8)],
        "provider": "A", "log": []})
    monkeypatch.setattr(search, "read", lambda u, q="": "text " + u)
    from oracle import directsources
    monkeypatch.setattr(directsources, "lookup", lambda q, s: [])
    out = search.research(Q, n_read=2)
    assert sum(bool(s["text"]) for s in out["sources"]) >= 4 and out["queries"]


def test_ambiguous_title_prefers_the_show(monkeypatch):
    def a(q, n):
        return [{"title": "Amazon.com: Decorative Lanterns", "url": "https://amazon.com/s?k=lanterns", "snippet": "buy"},
                {"title": "Lanterns (TV series) - Wikipedia", "url": "https://en.m.wikipedia.org/wiki/Lanterns_(TV_series)",
                 "snippet": "HBO series"},
                {"title": "Lanterns (TV series)", "url": "https://en.wikipedia.org/wiki/Lanterns_%28TV_series%29", "snippet": ""}]
    monkeypatch.setattr(search, "_cached", lambda *a: None)
    out = search.broad_search(["lanterns hbo"], providers=[("A", a)], subject="Lanterns", context="hbo series tv")
    assert "wikipedia" in out["results"][0]["url"] and ".m." not in out["results"][0]["url"]
    assert len(out["results"]) == 2 and "amazon" in out["results"][-1]["url"]
