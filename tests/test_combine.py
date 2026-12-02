import json
from pathlib import Path

import pytest

from oracle import imageedit, imagegen
from oracle.solvers import image as I

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402


def pics(tmp_path, sizes):
    out = []
    for i, (w, h) in enumerate(sizes):
        p = tmp_path / f"p{i}.png"
        Image.new("RGB", (w, h), (40 * i + 30, 90, 160)).save(p)
        out.append(str(p))
    return out


def test_routing():
    assert I.wants_combine("put him on the beach from the second photo")
    assert I.wants_combine("combine these into one picture")
    assert I.wants_combine("make a collage of these")
    assert not I.wants_combine("what is in this photo?")


def test_stitch_keeps_order_and_height(tmp_path):
    p, spans = imageedit.stitch([Path(x) for x in pics(tmp_path, [(800, 1200), (1600, 900)])], tmp_path / "s.png")
    im = Image.open(p)
    assert im.width % 64 == 0 and im.height % 64 == 0 and im.width * im.height <= 1.7e6
    assert spans[0][0] == 0 and spans[1][0] == spans[0][1]
    assert im.getpixel((5, im.height // 2))[0] == 30 and im.getpixel((im.width - 5, im.height // 2))[0] == 70


def test_collage(tmp_path):
    out = imageedit.collage(pics(tmp_path, [(800, 600), (600, 800), (1000, 1000)]), tmp_path / "c.png", "Summer")
    im = Image.open(out)
    assert im.width == 2400 and im.getpixel((5, 5)) == (246, 244, 240)


class LLM:
    model = "m"

    def available(self):
        return True

    def generate(self, prompt, system="", **k):
        if "art director" in system:
            return json.dumps({"aspect": "portrait", "instruction": "Place the woman from the first image on the beach "
                               "from the second image at golden hour, matching light and shadows.",
                               "must_include": ["the woman", "the beach"], "plan": "Warm grade."})
        return ""


def test_combine_plans_paints_and_retries(tmp_path, monkeypatch):
    monkeypatch.setattr(imagegen, "images_dir", lambda: tmp_path)
    monkeypatch.setattr(I.CombineSolver, "_see", lambda self, images, say: ["A woman in red.", "A sunny beach."])
    checks = iter([{"missing": ["the beach"]}, {"missing": [], "problems": []}])
    monkeypatch.setattr(I.CombineSolver, "_check", lambda self, path, must, say: next(checks))
    calls = []

    def fake_compose(images, text, aspect, **k):
        calls.append((len(images), text, aspect))
        out = tmp_path / f"out{len(calls)}.png"
        Image.new("RGB", (64, 64)).save(out)
        return {"path": str(out), "seed": 5, "seconds": 1, "settings": {"width": 832, "height": 1216, "model": "K"}}
    monkeypatch.setattr(imageedit, "compose", fake_compose)
    a = I.CombineSolver(LLM()).solve("put her on that beach", pics(tmp_path, [(100, 100), (100, 100)]))
    assert len(calls) == 2 and calls[0][2] == "portrait" and "first image" in calls[0][1]
    assert "clearly includes the woman, the beach" in calls[1][1]
    assert a.meta["images"][0]["file"] == "out2.png" and a.meta["edit"]["mode"] == "combine"
    assert any("Creative plan" in t for t in a.reasoning)


def test_collage_request_skips_painting(tmp_path, monkeypatch):
    monkeypatch.setattr(imagegen, "images_dir", lambda: tmp_path)
    monkeypatch.setattr(imageedit, "compose", lambda *a, **k: pytest.fail("should not repaint"))
    a = I.CombineSolver(None).solve('make a collage titled "Trip"', pics(tmp_path, [(300, 200), (200, 300)]))
    assert a.meta["edit"]["mode"] == "collage" and a.confidence > 0.5
