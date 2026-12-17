import json
from oracle import directsources, search

SHOW = {"id": 1, "name": "Lanterns", "url": "https://www.tvmaze.com/shows/1/lanterns", "status": "Running",
        "premiered": "2026-08-16", "genres": ["Drama"], "network": {"name": "HBO"}, "summary": "<p>Two cops.</p>",
        "_embedded": {"cast": [{"person": {"name": "Kyle Chandler"}, "character": {"name": "Hal Jordan"}},
                               {"person": {"name": "Aaron Pierre"}, "character": {"name": "John Stewart"}}],
                      "seasons": [{"number": 1, "episodeOrder": 8, "premiereDate": "2026-08-16", "endDate": "2026-10-04"},
                                  {"number": 2, "episodeOrder": None, "premiereDate": None, "endDate": None}]}}
RSS = ("<rss><item><title>HBO renews Lanterns for season 2</title><link>https://variety.com/l2</link>"
       "<description>More Green Lantern.</description><pubDate>Tue, 15 Dec 2026</pubDate></item>"
       "<item><title>Other news</title><link>https://variety.com/o</link></item></rss>")


def fake_get(url, data=None, timeout=10, limit=0):
    if "tvmaze" in url:
        return json.dumps(SHOW), "application/json"
    return RSS, "application/rss+xml"


def test_tvmaze_cast_and_seasons(monkeypatch):
    monkeypatch.setattr(search, "_get", fake_get)
    s = directsources.tvmaze("Lanterns")
    assert "Kyle Chandler as Hal Jordan" in s["text"] and "Season 2: ? episodes, date not announced" in s["text"]
    assert "on HBO" in s["text"]


def test_tvmaze_rejects_other_show(monkeypatch):
    monkeypatch.setattr(search, "_get", fake_get)
    assert directsources.tvmaze("Severance") is None


def test_lookup_tv_question(monkeypatch):
    monkeypatch.setattr(search, "_get", fake_get)
    got = directsources.lookup("Who is in the cast of HBO's Lanterns season 2?", "Lanterns")
    vias = [g["via"] for g in got]
    assert "TVmaze" in vias and "Variety" in vias
    assert all("Other news" not in g["title"] for g in got)


def test_research_survives_blocked_engines(monkeypatch):
    def blocked(*a, **k):
        raise search.SearchError("all blocked")
    monkeypatch.setattr(search, "broad_search", blocked)
    monkeypatch.setattr(search, "_get", fake_get)
    out = search.research("Who is in the cast of HBO's Lanterns?")
    assert out["sources"][0]["via"] == "TVmaze" and "Aaron Pierre" in out["sources"][0]["text"]
