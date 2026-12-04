from pathlib import Path

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from oracle import graphics, imagegen, imagemodels, thumbbg  # noqa: E402


def test_reading_the_two_scenes():
    assert thumbbg.split_of("Helldivers 2 thumbnail, fire on the left and the Illuminate on the right") == \
        ("fire", "the Illuminate")
    assert thumbbg.split_of("left: burning jungle; right: alien invasion with a UFO") == \
        ("burning jungle", "alien invasion with a UFO")
    assert thumbbg.split_of("half desert half ocean") == ("desert", "ocean")
    assert thumbbg.split_of("a thumbnail about my garden") is None
    spec = graphics.plan('Helldivers 2 thumbnail, title "GO", burning jungle on the left and purple alien storm on the right')
    assert spec["scene_left"] == "burning jungle" and spec["scene_right"] == "purple alien storm"


def test_best_installed_model(monkeypatch):
    def lst(ids):
        return lambda: {"models": [{"id": i, "installed": i in ids} for i in ("sdxl-lightning", "qwen-image",
                                                                               "flux-schnell", "flux-dev")]}
    monkeypatch.setattr(imagemodels, "listing", lst({"flux-schnell", "qwen-image"}))
    assert thumbbg.best_model() == "qwen-image"
    monkeypatch.setattr(imagemodels, "listing", lst(set()))
    assert thumbbg.best_model() is None  # nothing better installed: the default (never a surprise download)


@pytest.mark.parametrize("subject", [None, "cut.png"])
def test_paint_two_halves(tmp_path, monkeypatch, subject):
    monkeypatch.setattr(imagegen, "images_dir", lambda: tmp_path)
    monkeypatch.setattr(thumbbg, "best_model", lambda: "flux-dev")
    calls = []

    def fake_generate(prompt, negative, w, h, seed=None, progress=None, init_image=None, strength=0.6, model_id=None, **k):
        calls.append((prompt, init_image, model_id))
        col = (230, 60, 20) if "on the left" not in prompt and "fiery" in prompt else (90, 40, 230)
        if init_image:
            col = (128, 128, 128)
        p = tmp_path / f"g{len(calls)}.png"
        Image.new("RGB", (w, h), col).save(p)
        return {"path": str(p), "seed": 7, "seconds": 0, "settings": {}}
    monkeypatch.setattr(imagegen, "generate", fake_generate)
    spec = {"scene_left": "burning jungle", "scene_right": "alien invasion", "theme": {"name": "Helldivers 2"},
            "subject": subject}
    dest, trace = thumbbg.paint(spec, (1344, 768))
    assert all(c[2] == "flux-dev" for c in calls) and "Helldivers 2" in calls[0][0] and "fiery" in calls[0][0]
    if subject:
        assert len(calls) == 2 and "centre of the frame open" in calls[0][0]
        im = Image.open(dest)
        assert im.getpixel((20, 300))[0] > 200 and im.getpixel((1320, 300))[2] > 200  # warm left, cool right
    else:
        assert len(calls) == 3 and calls[2][1] is not None  # the light repaint pass over the seam
