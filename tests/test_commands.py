"""Slash commands (/image, /video, /edit…) go straight to their engine."""
import pytest

from oracle import core as core_mod
from oracle.core import Answer, Oracle


@pytest.fixture
def o(monkeypatch):
    o = Oracle(use_llm=False, web=False)
    o.got = []
    for name in ("_image", "_video", "_edit", "_design", "_project", "_code"):
        monkeypatch.setattr(o, name, (lambda n: lambda *a, **k: o.got.append((n, a, k)) or Answer(n, n, 1, []))(name))
    o.llm = object()
    return o


def test_engines_are_forced(o):
    o.ask("a fox in the snow", force="image")
    o.ask("waves at sunset", force="video")
    o.ask("a cozy cabin", force="slideshow")
    o.ask("a landing page for a bakery", force="design")
    assert [g[0] for g in o.got] == ["_image", "_video", "_video", "_design"]
    assert o.got[2][1][0].startswith("slideshow: ")


def test_studio_asks_for_the_settings_first(o):
    o.ask("a knight", force="studio")
    assert o._image_mode == "plan"


def test_edit_uses_the_last_picture_in_the_conversation(o, tmp_path, monkeypatch):
    from oracle import imagegen
    monkeypatch.setattr(imagegen, "images_dir", lambda: tmp_path)
    (tmp_path / "oracle-1.png").write_bytes(b"x")
    hist = [{"question": "paint a fox", "answer": "a fox", "format": "image", "meta": {"images": [{"file": "oracle-1.png"}]}}]
    o.ask("make it night", force="edit", history=hist)
    assert o.got[-1][0] == "_edit" and o.got[-1][1][2].endswith("oracle-1.png")


def test_edit_without_a_picture_explains(o):
    a = o.ask("make it night", force="edit")
    assert "Attach a photo" in a.answer


def test_game_and_unknown(o):
    o.ask("snake with neon graphics", force="game")
    assert o.got[-1][0] == "_project" and "game" in o.got[-1][1][0]
    o.llm = None
    a = o.ask("2 + 2", force="nonsense")
    assert a.answer.strip() == "4"  # unknown commands fall back to normal answering
