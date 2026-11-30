"""Text themes that adapt to the topic: games, genres, and your own fonts."""
import shutil

import pytest
from PIL import Image

from oracle import graphics, setup, themes, typefaces


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(typefaces, "system_dirs", lambda: [])
    typefaces._index.update(key=None, fonts={})
    return tmp_path


def test_the_games_you_play_have_themes():
    assert themes.match_game("Assassin's Creed Shadows stream tonight")["font"] == "Cinzel"
    assert themes.match_game("no man's sky expedition")["name"] == "No Man's Sky"
    hd = themes.match_game("Helldivers 2 thumbnail")
    assert hd["fill"] == "#ffe81f" and "Stencil" in hd["font"]
    assert themes.match_game("a cooking video") is None


def test_every_theme_font_is_in_the_catalogue_or_bundled():
    names = set(typefaces.catalog()) | {"Anton", "Bangers", "Bebas Neue", "Archivo Black", "Russo One", "Creepster",
                                        "Abril Fatface", "Lobster", "Permanent Marker"}
    for _, t in themes.GAMES:
        assert t["font"] in names, t["name"]


def test_catalogue_entries_look_valid():
    cat = typefaces.catalog()
    assert len(cat) > 120
    for fam, e in cat.items():
        assert e["path"].split("/")[0] in ("ofl", "apache", "ufl") and e["path"].endswith(".ttf") and e["tags"], fam


def test_clean_rejects_junk():
    t = themes.clean({"font": "X", "fill": "red; drop", "accent": "#12345g", "effect": "explode", "tilt": 99,
                      "stroke": "#000", "stroke_w": 5})
    assert t["fill"] == "#ffffff" and t["accent"] == "#ffd400" and t["effect"] == "shadow"
    assert t["tilt"] == 8 and t["stroke_w"] == 0.14


def test_plan_picks_the_game_theme():
    spec = graphics.plan('Helldivers 2 stream thumbnail "Liberty Calls"')
    assert spec["theme"]["name"] == "Helldivers 2" and spec["headline"] == "Liberty Calls"


def test_your_own_font_is_found_by_name(home, tmp_path):
    src = tmp_path / "upload.ttf"
    shutil.copy(typefaces.bundled_dir() / "Bangers-Regular.ttf", src)
    info = typefaces.add_user_font(src, "MyGameFont.ttf")
    assert info["name"] == "Bangers"
    path, _ = typefaces.find("MyGameFont")
    assert path and path.endswith("MyGameFont.ttf")
    path, _ = typefaces.find("Bangers")
    assert path.endswith("MyGameFont.ttf")  # your copy wins over the bundled one


def test_prefer_uses_the_real_font_only_if_you_have_it(home, tmp_path):
    path, _ = typefaces.find("Anton", prefer=["Trajan Pro"])
    assert path.endswith("Anton-Regular.ttf")
    src = tmp_path / "t.ttf"
    shutil.copy(typefaces.bundled_dir() / "AbrilFatface-Regular.ttf", src)
    typefaces.add_user_font(src, "TrajanPro.ttf")
    path, _ = typefaces.find("Anton", prefer=["Trajan Pro"])
    assert path.endswith("TrajanPro.ttf")


def test_non_fonts_are_refused(home, tmp_path):
    bad = tmp_path / "x.ttf"
    bad.write_bytes(b"not a font")
    with pytest.raises(ValueError):
        typefaces.add_user_font(bad, "x.ttf")
    with pytest.raises(ValueError):
        typefaces.add_user_font(bad, "x.exe")


def test_theme_renders_with_a_custom_font(home, tmp_path):
    bg = tmp_path / "bg.png"
    Image.new("RGB", (1344, 768), (20, 30, 60)).save(bg)
    used = graphics.render(bg, {"format": "youtube", "headline": "Custom look", "theme": {
        "name": "Mine", "font": "Bangers", "fill": "#ff00aa", "accent": "#00ffcc", "stroke": "#000000",
        "stroke_w": 0.08, "effect": "glow", "glow": "#ff00aa"}}, tmp_path / "o.png")
    assert used["font_used"].startswith("Bangers")
    px = Image.open(tmp_path / "o.png").convert("RGB")
    raw = px.resize((320, 180)).tobytes()
    assert any(abs(raw[i] - 255) < 40 and raw[i + 1] < 80 and abs(raw[i + 2] - 170) < 60 for i in range(0, len(raw), 3))


def test_unknown_font_falls_back_to_a_style(home, tmp_path):
    bg = tmp_path / "bg.png"
    Image.new("RGB", (1344, 768), (20, 30, 60)).save(bg)
    used = graphics.render(bg, {"format": "youtube", "headline": "Fallback", "style": "clean",
                                "theme": {"font": "Definitely Not A Font 123"}}, tmp_path / "o.png")
    assert used["font_used"].startswith("BebasNeue")
