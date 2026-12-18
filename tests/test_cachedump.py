from oracle import cachedump, search


def test_clear_empties_search_cache(monkeypatch):
    from oracle import imagegen
    monkeypatch.setattr(imagegen, "free_gpu_memory", lambda **k: None)
    search._remember("search", "x", ([], "A"))
    search._pace["cool_until"] = 9e18
    out = cachedump.clear()
    assert out["ok"] and search._cached("search", "x", 3600) is None and search._pace["cool_until"] == 0
    assert "Cache cleared" in out["note"]
