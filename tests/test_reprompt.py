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
