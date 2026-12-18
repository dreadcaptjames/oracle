from oracle import reprompt


def test_parse_both():
    r = reprompt.parse("PROMPT: a red fox, snow,\n 85mm\nNEGATIVE: blurry, text")
    assert r == {"prompt": "a red fox, snow, 85mm", "negative": "blurry, text"}


def test_parse_plain():
    assert reprompt.parse("just a cat")["prompt"] == "just a cat"


def test_from_photo(tmp_path, monkeypatch):
    from oracle import attachments
    monkeypatch.setattr(attachments, "vision_image", lambda p: p)

    class L:
        auto_setup = False
        def generate(self, q, **k):
            assert k["images"]
            return "PROMPT: a lighthouse\nNEGATIVE: people"
    p = tmp_path / "a.png"; p.write_bytes(b"x")
    assert reprompt.from_photo(p, L())["negative"] == "people"


def _llm(reply, seen):
    class L:
        auto_setup = False
        def generate(self, q, **k):
            seen.append(k["system"])
            return reply
    return L()


def test_adult_on_is_explicit(tmp_path, monkeypatch):
    from oracle import attachments, adult
    monkeypatch.setattr(attachments, "vision_image", lambda p: p)
    monkeypatch.setattr(adult, "enabled", lambda: True)
    seen = []
    p = tmp_path / "a.png"; p.write_bytes(b"x")
    r = reprompt.from_photo(p, _llm("PROMPT: nsfw, nude adult woman on a bed\nNEGATIVE: blurry", seen))
    assert "nude adult woman" in r["prompt"] and "underage" in r["negative"]
    assert "Adult content is ON" in seen[0]


def test_adult_off_is_sfw(tmp_path, monkeypatch):
    from oracle import attachments, adult
    monkeypatch.setattr(attachments, "vision_image", lambda p: p)
    monkeypatch.setattr(adult, "enabled", lambda: False)
    seen = []
    p = tmp_path / "a.png"; p.write_bytes(b"x")
    reprompt.from_photo(p, _llm("PROMPT: a woman\nNEGATIVE: x", seen))
    assert "Adult content is OFF" in seen[0]


def test_adult_minor_refused(tmp_path, monkeypatch):
    import pytest
    from oracle import attachments, adult
    monkeypatch.setattr(attachments, "vision_image", lambda p: p)
    monkeypatch.setattr(adult, "enabled", lambda: True)
    p = tmp_path / "a.png"; p.write_bytes(b"x")
    with pytest.raises(adult.Refused):
        reprompt.from_photo(p, _llm("PROMPT: REFUSED", []))
