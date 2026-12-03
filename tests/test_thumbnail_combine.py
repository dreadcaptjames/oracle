from pathlib import Path

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from oracle import imageedit, imagegen  # noqa: E402
from oracle.core import Oracle  # noqa: E402
from oracle.solvers import image as I  # noqa: E402


def shots(tmp_path, n=3):
    out = []
    for i in range(n):
        p = tmp_path / f"shot{i}.png"
        Image.new("RGB", (1280, 720), (30 + 60 * i, 40, 90)).save(p)
        out.append(str(p))
    return out


def test_screenshots_become_a_lettered_thumbnail(tmp_path, monkeypatch):
    monkeypatch.setattr(imagegen, "images_dir", lambda: tmp_path)
    seen = {}

    def fake_compose(images, text, aspect, **k):
        seen.update(n=len(images), aspect=aspect, text=text)
        out = tmp_path / "combined.png"
        Image.new("RGB", (1344, 768), (200, 60, 40)).save(out)
        return {"path": str(out), "seed": 1, "seconds": 1, "settings": {"width": 1344, "height": 768, "model": "K"}}
    monkeypatch.setattr(imageedit, "compose", fake_compose)
    monkeypatch.setattr(I.CombineSolver, "_check", lambda *a, **k: {})
    o = Oracle(use_llm=False, web=False)
    a = o._forced("thumbnail", 'Helldivers 2 boss fight "LIBERTY CALLS"', None, None, None, None, [])  # no images
    assert a is not None
    a = o._graphic_from('Helldivers 2 boss fight thumbnail "LIBERTY CALLS"', shots(tmp_path), None)
    assert seen["n"] == 3 and seen["aspect"] == "wide" and "No text" in seen["text"]
    g = a.meta["graphic"]
    out = Image.open(tmp_path / a.meta["images"][0]["file"])
    assert out.size == (1280, 720) and g["format"] == "youtube" and "LIBERTY" in g["headline"].upper()
    assert a.meta["combined"] == "combined.png" and a.reasoning[0].startswith("Step 1")


def test_attachments_route_to_combined_thumbnail(tmp_path, monkeypatch):
    o = Oracle(use_llm=False, web=False)
    got = {}
    monkeypatch.setattr(Oracle, "_graphic_from", lambda self, q, imgs, st, fmt=None: got.update(n=len(imgs)) or
                        __import__("oracle.core", fromlist=["Answer"]).Answer("x", "graphic", .9, [], meta={}))
    items = [{"kind": "image", "path": Path(p), "name": Path(p).name, "id": str(i), "url": "u", "size": 1}
             for i, p in enumerate(shots(tmp_path, 2))]
    o.llm = object()  # pretend a model is there (the route is chosen before it's used)
    o._ask_with("make a youtube thumbnail from these screenshots", items, None, None)
    assert got["n"] == 2
