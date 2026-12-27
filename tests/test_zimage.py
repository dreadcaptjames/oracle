from pathlib import Path

import pytest

from oracle import imagegen, imagemodels, zimage


@pytest.fixture
def mdir(tmp_path, monkeypatch):
    monkeypatch.setattr(imagemodels, "models_dir", lambda: tmp_path)
    monkeypatch.setattr(imagemodels, "_load", lambda: {"models": {}, "loras": {}, "default": "z-image-turbo"})
    monkeypatch.setattr(imagegen, "gpu", lambda: {"vendor": "nvidia", "vram_mb": 8192})
    monkeypatch.setattr("oracle.imageedit.large_card", lambda: False)
    return tmp_path


def test_listed_selectable_and_painted_as_prose(mdir):
    lst = imagemodels.listing()
    z = next(m for m in lst["models"] if m["id"] == "z-image-turbo")
    assert z["optional"] and not z["installed"] and lst["default"] == "z-image-turbo" and z["size_gb"] == 6.5
    m = imagemodels.get("z-image-turbo")
    assert m["arch"] == "zimage" and imagemodels.PRESETS["zimage"]["steps"] == 8
    assert imagemodels.PRESETS["zimage"]["cfg"] == 1.0
    imagemodels.set_default("z-image-turbo")


def test_card_size_picks_the_download(mdir):
    assert zimage.files(8192)["diffusion"][1][0][0] == "z_image_turbo-Q4_K.gguf"
    assert zimage.files(16384)["diffusion"][1][0][0] == "z_image_turbo-Q8_0.gguf" and zimage.size_gb(16384) == 9


def test_reuses_hand_placed_and_shared_files(mdir, monkeypatch):
    for n in ("z_image_turbo-Q6_K.gguf", "qwen_3_4b.safetensors", "ae.safetensors"):
        (mdir / n).write_bytes(b"x")
    monkeypatch.setattr(imagegen, "download", lambda *a, **k: pytest.fail("nothing should download"))
    f = zimage.ensure()
    assert f["diffusion"].name == "z_image_turbo-Q6_K.gguf" and f["text"].name == "qwen_3_4b.safetensors"
    assert zimage.installed()


def test_command_uses_the_documented_turbo_settings(mdir):
    for n in ("z_image_turbo-Q4_K.gguf", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "flux_ae.safetensors"):
        (mdir / n).write_bytes(b"x")
    h = "--diffusion-model --vae --llm --sampling-method --diffusion-fa --vae-tiling --offload-to-cpu "
    cmd = zimage.command(Path("sd"), h, "a sign that says OPEN", "blurry", 1024, 1024, 8, 1.0, 7, Path("o.png"))
    o = {cmd[i]: cmd[i + 1] for i in range(len(cmd) - 1)}
    assert o["--llm"].endswith("Qwen3-4B-Instruct-2507-Q4_K_M.gguf") and o["--vae"].endswith("flux_ae.safetensors")
    assert o["--steps"] == "8" and o["--cfg-scale"] == "1" and "-n" not in cmd  # no effect at CFG 1
    assert "--offload-to-cpu" in cmd and "--diffusion-fa" in cmd
    with pytest.raises(imagegen.ImageError, match="update"):
        zimage.command(Path("sd"), "--diffusion-model --vae ", "p", "", 1024, 1024, 8, 1.0, 1, Path("o.png"))
