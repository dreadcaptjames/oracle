from pathlib import Path

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image, ImageDraw  # noqa: E402

from oracle import graphics, logos, setup, thumbdesign  # noqa: E402


@pytest.fixture
def bg(tmp_path):
    p = tmp_path / "bg.png"
    im = Image.new("RGB", (1344, 768), (90, 40, 140))
    ImageDraw.Draw(im).rectangle([500, 100, 840, 700], fill=(200, 120, 60))
    im.save(p)
    return p


def test_pro_layout_layers(bg, tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    logo = tmp_path / "l.png"
    Image.new("RGBA", (400, 120), (255, 255, 255, 255)).save(logo)
    assert logos.save(logo, "Helldivers 2") == "helldivers-2.png"
    assert logos.match("helldivers 2 live thumbnail") == "helldivers-2.png" and logos.match("minecraft") is None
    out = tmp_path / "t.png"
    used = graphics.render(bg, {"format": "youtube", "headline": "The Final Push", "emphasis": "final push",
                                "subtext": "Alairt III", "badges": [{"text": "LIVE"}, {"text": "Major Order"}],
                                "logo": "helldivers-2.png"}, out)
    im = Image.open(out).convert("RGB")
    assert im.size == (1280, 720) and used["layout"] == "pro" and used["position"] == "bottom"
    assert im.getpixel((60, 40))[0] > 200  # the white logo, top left
    reds = sum(1 for x in range(0, 500, 4) for y in range(60, 280, 4) if im.getpixel((x, y))[0] > 180 and im.getpixel((x, y))[1] < 80)
    assert reds > 20  # the red LIVE pill
    yel = sum(1 for x in range(700, 1280, 4) for y in range(0, 150, 4)
              if im.getpixel((x, y))[0] > 200 and im.getpixel((x, y))[1] > 170 and im.getpixel((x, y))[2] < 90)
    assert yel > 40  # the yellow MAJOR ORDER banner, top right
    bottom = im.crop((0, 380, 1280, 720))
    assert len(set(bottom.getdata())) > 200  # the title, stripe and subtitle pill


def test_requests_become_layers():
    got = graphics.labelled('Helldivers 2 live thumbnail, title "THE FINAL PUSH", subtitle "ALAIRT III", tag "MAJOR ORDER"')
    assert got["headline"] == "THE FINAL PUSH" and got["subtext"] == "ALAIRT III"
    assert [b["text"] for b in got["badges"]] == ["LIVE", "MAJOR ORDER"]
    spec = graphics.plan('Helldivers 2 live thumbnail, title "THE FINAL PUSH", subtitle "ALAIRT III", tag "MAJOR ORDER"')
    assert spec["layout"] == "pro" and spec["headline"] == "THE FINAL PUSH" and spec["badges"][0]["text"] == "LIVE"


def test_icons_and_badges():
    for name in thumbdesign.ICONS:
        assert thumbdesign.icon(name, 48).size == (48, 48)
    assert thumbdesign.icon_for("ALAIRT III") == "planet" and thumbdesign.icon_for("MAJOR ORDER") == "globe"
    b = thumbdesign.badges_of({"badge": "new"})
    assert b == [{"text": "NEW", "kind": "banner"}]
    assert thumbdesign.badges_of({"badges": ["live", {"text": "boss fight"}]})[0]["kind"] == "live"


def test_attach_a_logo_to_save_it(tmp_path, monkeypatch):
    from oracle.core import Oracle
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    p = tmp_path / "hd2.png"
    Image.new("RGBA", (300, 100), (255, 210, 0, 255)).save(p)
    o = Oracle(use_llm=False, web=False)
    o.llm = object()
    a = o._ask_with("save this as the Helldivers 2 logo", [{"kind": "image", "path": p, "name": "hd2.png", "id": "1",
                                                            "url": "u", "size": 1}], None, None)
    assert "helldivers 2" in a.answer and logos.listing() == ["helldivers-2.png"]
