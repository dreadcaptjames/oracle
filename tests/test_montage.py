import json

from PIL import Image

from oracle import montage, attachments


def test_wants_montage():
    assert montage.wants_montage("make a star wars movie poster from these three")
    assert montage.wants_montage("splice these into one poster")
    assert not montage.wants_montage("what is in this photo?")


def test_plan_fallback_and_cleanup():
    seen = [{"kind": "landscape", "framing": "wide"}, {"kind": "person", "framing": "close-up"},
            {"kind": "vehicle", "framing": "wide"}]
    p = montage.clean_plan({"roles": ["hero", "hero", "x"]}, seen)
    assert p["roles"] == ["backdrop", "hero", "scene"]
    p = montage.clean_plan({"roles": ["scene", "hero", "side"], "sides": ["right"], "grade": "cold"}, seen)
    assert p["roles"] == ["scene", "hero", "side"] and p["sides"] == ["right"] and p["grade"] == "cold"


def test_solve_builds_poster(monkeypatch, tmp_path):
    paths = []
    for i, c in enumerate([(200, 50, 50), (50, 200, 50), (50, 50, 200)]):
        p = tmp_path / f"p{i}.jpg"
        Image.new("RGB", (900 + 300 * i, 700), c).save(p)
        paths.append(str(p))
    from oracle import imagegen
    monkeypatch.setattr(imagegen, "images_dir", lambda: tmp_path)
    seen = [{"kind": "person", "framing": "close-up"}, {"kind": "landscape"}, {"kind": "action", "framing": "wide"}]
    cut = tmp_path / "cut.png"
    Image.new("RGBA", (300, 500), (255, 255, 255, 255)).save(cut)
    s = montage.MontageSolver(None, cut=lambda p: cut, look=lambda p, a: json.dumps(seen[paths.index(p)]))
    a = s.solve("movie poster from these", paths)
    out = Image.open(tmp_path / a.meta["images"][0]["file"])
    assert out.size == (montage.W, montage.H) and a.meta["montage"]["roles"] == ["hero", "backdrop", "scene"]


def test_thumbnail_montage_is_wide_and_me_leads(monkeypatch, tmp_path):
    paths = []
    for i, c in enumerate([(200, 50, 50), (50, 200, 50), (50, 50, 200)]):
        p = tmp_path / f"t{i}.jpg"
        Image.new("RGB", (800, 600), c).save(p)
        paths.append(str(p))
    from oracle import imagegen
    monkeypatch.setattr(imagegen, "images_dir", lambda: tmp_path)
    seen = [{"kind": "person", "framing": "close-up"}, {"kind": "landscape"}, {"kind": "person"}]
    cut = tmp_path / "cut.png"
    Image.new("RGBA", (300, 500), (255, 255, 255, 255)).save(cut)
    s = montage.MontageSolver(None, cut=lambda p: cut, look=lambda p, a: json.dumps(seen[paths.index(p)]))
    assert montage.wants_wide("make a youtube thumbnail from these")
    a = s.solve("make a youtube thumbnail from these, put me in front", paths, hero=2)
    out = Image.open(tmp_path / a.meta["images"][0]["file"])
    assert out.size == (montage.TW, montage.TH) and a.meta["montage"]["roles"][2] == "hero"
    assert a.meta["montage"]["roles"].count("hero") == 1


def test_vision_image_shrinks_and_rotates(tmp_path):
    p = tmp_path / "big.jpg"
    Image.new("RGB", (4000, 3000)).save(p)
    v = attachments.vision_image(p)
    assert max(Image.open(v).size) == attachments.VISION_SIDE
    assert attachments.vision_tokens(v) < 2200
