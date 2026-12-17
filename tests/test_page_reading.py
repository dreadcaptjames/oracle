from oracle import search, webanswer


PAGE = ("<html><body><p>Lanterns is an American superhero television series for HBO, based on DC Comics.</p>"
        + "<p>" + "Development history and production notes that go on and on. " * 300 + "</p>"
        + "<h2>Cast</h2><ul><li>Kyle Chandler as Hal Jordan</li><li>Aaron Pierre as John Stewart</li></ul>"
        + "<table><tr><td>Season</td><td>Episodes</td></tr><tr><td>1</td><td>8</td></tr></table>"
        + "<nav>Home</nav></body></html>")


def test_short_cast_lines_survive():
    t = search.readable_text(PAGE, search.FULL_CHARS)
    assert "Kyle Chandler as Hal Jordan" in t and "Aaron Pierre as John Stewart" in t
    assert "1 | 8" in t and "Home" not in t


def test_relevant_finds_the_cast_deep_in_a_long_page():
    t = search.readable_text(PAGE, 3000, "who are the actors in Lanterns season 2")
    assert "Kyle Chandler as Hal Jordan" in t and t.startswith("Lanterns is an American")


def test_pasted_link_is_read(monkeypatch):
    from oracle.core import Oracle
    monkeypatch.setattr(search, "_get", lambda url, **k: (PAGE, "text/html"))
    monkeypatch.setattr(search, "research", lambda *a, **k: {"provider": "x", "sources": []})
    o = Oracle.__new__(Oracle)
    srcs, note = o._research("who is in the cast? https://en.wikipedia.org/wiki/Lanterns_(TV_series)", None)
    assert "Kyle Chandler as Hal Jordan" in srcs[0]["text"] and "page you gave" in srcs[0]["title"]


def test_model_is_told_newer_things_exist():
    assert "doesn't exist" in webanswer.system_prompt("fact")
