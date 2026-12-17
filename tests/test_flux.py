from pathlib import Path

import pytest

from oracle import flux, imagegen, imagemodels


@pytest.fixture
def mdir(tmp_path, monkeypatch):
    monkeypatch.setattr(imagemodels, "models_dir", lambda: tmp_path)
    monkeypatch.setattr(imagemodels, "_load", lambda: {"models": {}, "loras": {}, "default": "flux-dev"})
    return tmp_path


def test_listed(mdir):
    lst = imagemodels.listing()
    ids = [m["id"] for m in lst["models"]]
    assert {"flux-schnell", "flux-dev"} <= set(ids) and lst["default"] == "flux-dev"
    assert imagemodels.get("flux-schnell")["arch"] == "flux" and imagemodels.PRESETS["flux-schnell"]["steps"] == 4


def test_shares_editor_files_and_ignores_kontext(mdir):
    for n in ("clip_l.safetensors", "t5xxl_fp8_e4m3fn.safetensors", "flux_ae.safetensors",
              "flux1-kontext-dev-Q4_K_S.gguf"):
        (mdir / n).write_bytes(b"x")
    assert not flux.installed("flux-dev")  # the photo editor's model is not FLUX.1 dev
    (mdir / "flux1-dev-Q5_K_S.gguf").write_bytes(b"x")
    assert flux.installed("flux-dev") and not flux.installed("flux-schnell")


def test_command(mdir, monkeypatch):
    for n in ("clip_l.safetensors", "t5xxl_fp8_e4m3fn.safetensors", "flux_ae.safetensors", "flux1-schnell-Q4_K_S.gguf",
              "flux1-dev-Q4_K_S.gguf"):
        (mdir / n).write_bytes(b"x")
    monkeypatch.setattr("oracle.imageedit.large_card", lambda: False)
    h = "--diffusion-model --vae --clip_l --t5xxl --guidance --sampling-method --clip-on-cpu --diffusion-fa "
    dev = flux.command("flux-dev", Path("sd"), h, "p", 1024, 768, 20, 1.0, 1, Path("o.png"))
    assert dev[dev.index("--guidance") + 1] == "3.5" and "--clip-on-cpu" in dev and "-n" not in dev
    fast = flux.command("flux-schnell", Path("sd"), h, "p", 1024, 768, 4, 1.0, 1, Path("o.png"))
    assert "--guidance" not in fast and "flux1-schnell" in fast[fast.index("--diffusion-model") + 1]
    with pytest.raises(imagegen.ImageError):
        flux.command("flux-dev", Path("sd"), "--vae ", "p", 1024, 768, 20, 1.0, 1, Path("o.png"))


def test_custom_checkpoint(mdir, monkeypatch):
    for n in ("clip_l.safetensors", "t5xxl_fp8_e4m3fn.safetensors", "flux_ae.safetensors", "cyber.safetensors"):
        (mdir / n).write_bytes(b"x")
    monkeypatch.setattr("oracle.imageedit.large_card", lambda: True)
    h = "--diffusion-model --vae --clip_l --t5xxl --guidance --sampling-method --diffusion-fa "
    c = flux.command("cyber", Path("sd"), h, "p", 1024, 1024, 20, 1.0, 1, Path("o.png"),
                     diffusion=mdir / "cyber.safetensors", guidance=3.5)
    assert c[c.index("--diffusion-model") + 1].endswith("cyber.safetensors") and c[c.index("--guidance") + 1] == "3.5"
    assert "--offload-to-cpu" not in c
