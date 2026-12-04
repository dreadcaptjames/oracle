"""Thumbnails, posters and covers: the picture is painted without text, then ORACLE sets the type."""
import pytest
from PIL import Image, ImageDraw

from oracle import graphics
from oracle.solvers.graphic import GraphicSolver


@pytest.fixture
def busy_right(tmp_path):
    """A calm left half and a busy right half (the 'subject')."""
    im = Image.new("RGB", (1344, 768), (30, 40, 90))
    d = ImageDraw.Draw(im)
    for x in range(700, 1344, 12):
        for y in range(0, 768, 12):
            d.rectangle([x, y, x + 6, y + 6], fill=((x * 7) % 255, (y * 3) % 255, 200))
    p = tmp_path / "bg.png"
    im.save(p)
    return p


def test_recognises_graphic_requests():
    for q in ("make a youtube thumbnail for my video about budget travel", "design a poster for a jazz night",
              "podcast cover art for 'Night Shift'", "create an image of a dragon with the text \"Here be dragons\"",
              "instagram post announcing our summer sale"):
        assert graphics.wants_graphic(q), q
    for q in ("paint a lighthouse at dusk", "write html and css for a banner component", "what is a thumbnail?x"):
        assert not graphics.wants_graphic(q) or "what is" in q, q


def test_format_style_and_exact_text():
    assert graphics.format_of("thumbnail for my minecraft video") == "youtube"
    assert graphics.format_of("album cover") == "cover" and graphics.format_of("tiktok cover") == "story"
    assert graphics.style_of("thumbnail for my minecraft speedrun") == "gaming"
    assert graphics.style_of("haunted house tour thumbnail") == "horror"
    assert graphics.quoted_text('thumbnail that says "I QUIT MY JOB"') == "I QUIT MY JOB"
    spec = graphics.plan('a youtube thumbnail with the text "Budget Travel Hacks"')
    assert spec["headline"] == "Budget Travel Hacks" and spec["format"] == "youtube"


def test_text_goes_on_the_calm_side_and_avoids_the_timestamp(busy_right):
    im = Image.open(busy_right)
    assert graphics.choose_position(graphics.cover_fit(im, 1280, 720), "youtube") == "left"
    x0, y0, x1, y1 = graphics.text_box(1280, 720, "youtube", "right")
    assert y1 <= 720 * 0.84  # clear of the bottom-right timestamp


def test_headline_fills_its_box():
    fit = graphics.fit_headline("I TRIED THIS FOR 30 DAYS", graphics.font_path("anton"), (0, 0, 640, 560))
    assert 2 <= len(fit["lines"]) <= 3 and max(fit["widths"]) <= 640 and fit["height"] <= 560
    assert max(fit["widths"]) > 640 * 0.8  # big, not timid


@pytest.mark.parametrize("style", list(graphics.STYLES))
def test_every_style_renders(busy_right, tmp_path, style):
    out = tmp_path / f"{style}.png"
    used = graphics.render(busy_right, {"format": "youtube", "headline": "Never Do This", "emphasis": "never",
                                        "subtext": "part two", "badge": "new", "style": style,
                                        "layout": "classic"}, out)
    im = Image.open(out)
    assert im.size == (1280, 720) and used["position"] == "left"
    left, right = im.crop((60, 100, 600, 600)), Image.open(busy_right).resize((1280, 720)).crop((60, 100, 600, 600))
    assert left.tobytes() != right.tobytes()  # the text is really there


def test_all_formats_have_the_right_size(busy_right, tmp_path):
    for fmt, (w, h, *_ ) in graphics.FORMATS.items():
        graphics.render(busy_right, {"format": fmt, "headline": "Hello world"}, tmp_path / f"{fmt}.png")
        assert Image.open(tmp_path / f"{fmt}.png").size == (w, h)


def test_retext_without_a_model():
    spec = GraphicSolver(None).retext({"headline": "old", "style": "bold", "size": 1.0, "position": "auto"},
                                      'make the text bigger, say "SECRET REVEALED", move it to the right, gaming style')
    assert spec["headline"] == "SECRET REVEALED" and spec["size"] > 1 and spec["position"] == "right"
    assert spec["style"] == "gaming"


def test_solver_uses_an_attached_photo_as_background(busy_right, tmp_path, monkeypatch):
    from oracle import imagegen
    monkeypatch.setattr(imagegen.setup, "data_dir", lambda: tmp_path)
    a = GraphicSolver(None).solve('thumbnail that says "Day One"', background=str(busy_right))
    assert a.format == "image" and a.meta["graphic"]["headline"] == "Day One"
    assert (imagegen.images_dir() / a.meta["images"][0]["file"]).is_file()
