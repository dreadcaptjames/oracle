from oracle import taste
from oracle.solvers import image


def test_defaults_off_and_settable(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "root", lambda: tmp_path)
    assert image._defaults() == {"fix_faces": False, "upscale": 0}
    taste.set_options(fix_faces=True, upscale=4)
    assert image._defaults() == {"fix_faces": True, "upscale": 4}
    taste.set_options(upscale=3)
    assert taste.settings()["upscale"] == 0
