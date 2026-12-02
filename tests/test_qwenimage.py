from pathlib import Path

import pytest

from oracle import imagegen, imagemodels, qwenimage


@pytest.fixture
def mdir(tmp_path, monkeypatch):
    monkeypatch.setattr(imagemodels, "models_dir", lambda: tmp_path)
    monkeypatch.setattr(imagemodels, "_load", lambda: {"models": {}, "loras": {}, "default": "qwen-image"})
    return tmp_path


def test_listed_and_selectable(mdir):
    lst = imagemodels.listing()
    q = next(m for m in lst["models"] if m["id"] == "qwen-image")
    assert q["optional"] and not q["installed"] and lst["default"] == "qwen-image"
    assert imagemodels.get("qwen-image")["arch"] == "qwen" and "qwen" in imagemodels.PRESETS


def test_finds_hand_placed_files(mdir):
    (mdir / "Qwen_Image-Q3_K_M.gguf").write_bytes(b"x")
    (mdir / "Qwen2.5-VL-7B-Instruct.Q8_0.gguf").write_bytes(b"x")
    (mdir / "qwen_image_vae.safetensors").write_bytes(b"x")
    assert qwenimage.find("diffusion").name == "Qwen_Image-Q3_K_M.gguf"
    assert qwenimage.find("text").name.startswith("Qwen2.5-VL") and qwenimage.installed()


def test_download_tries_each_address(mdir, monkeypatch):
    tried = []

    def fake_download(url, dest, progress=None, label=""):
        tried.append(url)
        if "city96" in url:
            raise OSError("404")
        Path(dest).write_bytes(b"x")
    monkeypatch.setattr(imagegen, "download", fake_download)
    monkeypatch.setattr("oracle.storage.need_space", lambda *a, **k: None)
    files = qwenimage.ensure()
    assert set(files) == {"diffusion", "text", "vae"} and any("QuantStack" in u for u in tried)


def test_command_flags(mdir, monkeypatch):
    for n in ("qwen-image-Q4_K_S.gguf", "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf", "qwen_image_vae.safetensors"):
        (mdir / n).write_bytes(b"x")
    monkeypatch.setattr("oracle.imageedit.large_card", lambda: False)
    help_old = "--diffusion-model --vae --qwen2vl --sampling-method --flow-shift --diffusion-fa --offload-to-cpu "
    cmd = qwenimage.command(Path("sd"), help_old, "a sign that says OPEN", "", 1024, 1024, 25, 2.5, 1, Path("o.png"))
    assert "--qwen2vl" in cmd and cmd[cmd.index("--flow-shift") + 1] == "3" and "--offload-to-cpu" in cmd
    cmd = qwenimage.command(Path("sd"), "--diffusion-model --vae --llm ", "p", "", 1024, 1024, 25, 2.5, 1, Path("o.png"))
    assert "--llm" in cmd and "--flow-shift" not in cmd
    with pytest.raises(imagegen.ImageError):
        qwenimage.command(Path("sd"), "--diffusion-model --vae ", "p", "", 1024, 1024, 25, 2.5, 1, Path("o.png"))
