from pathlib import Path

import pytest

from oracle import enhance, imagegen

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402


def test_has_people():
    assert enhance.has_people("portrait of a woman in the rain")
    assert enhance.has_people("1girl, smiling")
    assert not enhance.has_people("a lighthouse at dusk, oil painting")


def test_box_stays_inside():
    x0, y0, side = enhance._box({"x": 0, "y": 0, "w": 100, "h": 120}, 1024, 1024)
    assert x0 == 0 and y0 == 0 and side == int(120 * 1.9)
    x0, y0, side = enhance._box({"x": 950, "y": 950, "w": 60, "h": 60}, 1024, 1024)
    assert x0 + side <= 1024 and y0 + side <= 1024


def test_fix_faces_repaints_and_blends(tmp_path, monkeypatch):
    monkeypatch.setattr(imagegen, "images_dir", lambda: tmp_path)
    src = tmp_path / "pic.png"
    Image.new("RGB", (1024, 1024), (10, 10, 10)).save(src)
    monkeypatch.setattr(enhance, "find_faces", lambda *a, **k: [{"x": 400, "y": 300, "w": 120, "h": 150, "score": .9}])
    calls = []

    def fake_generate(prompt, negative, w, h, **kw):
        calls.append((prompt, w, kw["strength"], Path(kw["mask"]).exists()))
        out = tmp_path / "gen.png"
        Image.new("RGB", (w, h), (250, 250, 250)).save(out)
        return {"path": str(out), "seed": 1, "seconds": 0, "settings": {}}
    monkeypatch.setattr(imagegen, "generate", fake_generate)
    out = enhance.fix_faces(src, "a woman", "", {"model_id": None})
    assert out["faces"] == 1 and out["path"] != str(src)
    assert calls[0][1] == 1024 and "detailed eyes" in calls[0][0] and calls[0][3]
    im = Image.open(out["path"])
    assert im.getpixel((460, 375))[0] > 200   # the face centre was replaced
    assert im.getpixel((20, 20))[0] < 20      # the rest is untouched
    assert Image.open(src).getpixel((460, 375))[0] < 20  # the original file is kept


def test_fix_faces_no_faces(tmp_path, monkeypatch):
    monkeypatch.setattr(enhance, "find_faces", lambda *a, **k: [])
    src = tmp_path / "pic.png"
    Image.new("RGB", (64, 64)).save(src)
    assert enhance.fix_faces(src, settings={})["faces"] == 0


def test_amd_env(tmp_path, monkeypatch):
    for k in ("HSA_OVERRIDE_GFX_VERSION", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(enhance.sys, "platform", "linux")
    def node(n, v, simd):
        d = tmp_path / str(n)
        d.mkdir()
        (d / "properties").write_text(f"cpu_cores_count 0\nsimd_count {simd}\ngfx_target_version {v}\n")
    node(0, 0, 0)
    node(1, 100302, 112)  # RX 6600 (gfx1032): not built by PyTorch, runs as gfx1030
    assert enhance.amd_env(str(tmp_path)) == {"HSA_OVERRIDE_GFX_VERSION": "10.3.0"}
    node(2, 110003, 24)  # the processor's own graphics (gfx1103): smaller, so the RX 6600 is used
    assert enhance.amd_env(str(tmp_path)) == {"HIP_VISIBLE_DEVICES": "0", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"}
    node(3, 120001, 128)  # RX 9070 (gfx1201): built natively, just pick it
    assert enhance.amd_env(str(tmp_path)) == {"HIP_VISIBLE_DEVICES": "2"}
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "9.0.0")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    assert enhance.amd_env(str(tmp_path)) == {}


def test_torchvision_for():
    assert enhance.torchvision_for("2.7.1+rocm6.4") == (["torchvision", "torch==2.7.1+rocm6.4"],
                                                        "https://download.pytorch.org/whl/rocm6.4")
    assert enhance.torchvision_for("2.5.0") == (["torchvision", "torch==2.5.0"], None)
    assert enhance.torchvision_for("garbage") == (None, None)


def test_each_face_keeps_its_own_gender(tmp_path, monkeypatch):
    monkeypatch.setattr(imagegen, "images_dir", lambda: tmp_path)
    src = tmp_path / "pic.png"
    Image.new("RGB", (1024, 1024), (10, 10, 10)).save(src)
    monkeypatch.setattr(enhance, "find_faces", lambda *a, **k: [
        {"x": 100, "y": 300, "w": 120, "h": 150, "score": .9, "gender": "male"},
        {"x": 700, "y": 300, "w": 120, "h": 150, "score": .9, "gender": "female"},
        {"x": 450, "y": 700, "w": 60, "h": 60, "score": .9, "gender": None}])
    calls = []

    def fake_generate(prompt, negative, w, h, **kw):
        calls.append((prompt, negative))
        out = tmp_path / "gen.png"
        Image.new("RGB", (w, h)).save(out)
        return {"path": str(out), "seed": 1, "seconds": 0, "settings": {}}
    monkeypatch.setattr(imagegen, "generate", fake_generate)
    enhance.fix_faces(src, "a man and a woman at their wedding", "", {"model_id": None})
    (him, n1), (her, n2), (other, n3) = calls
    assert him.startswith("a man's face") and "woman" not in him and "feminine" in n1
    assert her.startswith("a woman's face") and " man " not in f" {her} ".replace("a man's", "") and "beard" in n2
    assert "a man and a woman" in other and "beard" not in n3
