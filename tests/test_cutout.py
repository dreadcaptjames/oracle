from pathlib import Path

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from oracle import cutout, imagegen  # noqa: E402


def test_reading_the_request():
    assert cutout.gear_of("Helldivers 2 thumbnail with me in Helldiver armour") == "Helldiver armour"
    assert cutout.gear_of("me wearing a space marine suit, title BOSS DOWN") == "space marine suit"
    assert cutout.gear_of("a thumbnail of me") is None
    assert cutout.wants_me("put me in the middle") and cutout.wants_me("use my photo")
    assert not cutout.wants_me("a thumbnail about dragons")


def test_place_puts_the_subject_in_the_middle():
    bg = Image.new("RGB", (1280, 720), (200, 50, 20))
    for x in range(640, 1280):
        for y in range(0, 720, 8):
            bg.putpixel((x, y), (90, 40, 220))
    sub = Image.new("RGBA", (400, 800), (0, 0, 0, 0))
    for x in range(100, 300):
        for y in range(50, 800):
            sub.putpixel((x, y), (240, 240, 240, 255))
    p = Path(__file__).parent / "_tmp_cut.png"
    sub.save(p)
    try:
        out = cutout.place(bg, p).convert("RGB")
    finally:
        p.unlink()
    assert out.size == (1280, 720)
    c = out.getpixel((640, 500))
    assert c[0] > 150 and c[1] > 120  # the (light) subject, centred
    assert out.getpixel((60, 360)) != c  # the background still shows at the sides


def test_me_photo_becomes_the_subject(tmp_path, monkeypatch):
    from oracle.core import Oracle
    from oracle.solvers import graphic
    shots = []
    for i in range(3):
        p = tmp_path / f"p{i}.png"
        Image.new("RGB", (640, 360), (40 * i, 40, 90)).save(p)
        shots.append(str(p))
    monkeypatch.setattr(cutout, "pick_subject", lambda paths, progress=None: 1 if len(paths) > 1 else 0)
    seen = {}

    def fake_montage(self, q, imgs, st, fmt=None, hero=None):
        seen.update(photos=imgs, hero=hero)
        return "combined"
    monkeypatch.setattr(Oracle, "_montage", fake_montage)
    o = Oracle(use_llm=False, web=False)
    assert o._thumb("live thumbnail of me fighting bugs", shots, None) == "combined"
    assert seen["hero"] == 1 and seen["photos"] == shots  # the real photos are composited, "me" leads
    got = {}
    monkeypatch.setattr(graphic.GraphicSolver, "solve", lambda self, q, **k: got.update(k) or "one")
    assert o._thumb("thumbnail of me", shots[:1], None) == "one"
    assert got["subject"] == shots[0] and got["background"] is None  # the background gets painted
