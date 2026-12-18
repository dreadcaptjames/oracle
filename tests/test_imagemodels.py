"""Image models you add yourself (Illustrious, Pony, SD 1.5, LoRAs) and the image studio."""
import json
import stat
import struct
import sys

import pytest

from oracle import imagegen, imagemodels
from oracle.solvers.image import ImageSolver


def fake_st(path, keys, meta=None):
    header = {k: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]} for k in keys}
    if meta:
        header["__metadata__"] = meta
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0")
    return path


XL = ["conditioner.embedders.1.model.ln_final.weight", "model.diffusion_model.input_blocks.0.0.weight"]
SD15 = ["cond_stage_model.transformer.text_model.final_layer_norm.weight", "model.diffusion_model.input_blocks.0.0.weight"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(imagegen.setup, "data_dir", lambda: tmp_path)
    return tmp_path


def test_classifies_checkpoints_and_loras(home):
    d = imagemodels.models_dir()
    assert imagemodels.classify(fake_st(d / "waiIllustriousSDXL_v150.safetensors", XL)) == \
        {"kind": "model", "arch": "sdxl", "preset": "illustrious"}
    assert imagemodels.classify(fake_st(d / "ponyDiffusionV6XL.safetensors", XL))["preset"] == "pony"
    assert imagemodels.classify(fake_st(d / "dreamshaper8.safetensors", SD15))["arch"] == "sd15"
    lora = fake_st(d / "style.safetensors", ["lora_unet_down_blocks_0.lora_down.weight", "lora_te2_text_model.alpha"])
    assert imagemodels.classify(lora)["kind"] == "lora"
    e = imagemodels.register(fake_st(d / "CyberRealistic_Flux.safetensors", ["double_blocks.0.img_attn.qkv.weight"]))
    assert e["arch"] == "flux" and e["preset"] == "flux-dev"
    with pytest.raises(imagemodels.ModelError):
        imagemodels.register(fake_st(d / "sd3.safetensors", ["joint_blocks.0.x.weight"]))


def test_registry_rescan_default_remove(home):
    fake_st(imagemodels.models_dir() / "waiIllustriousSDXL_v150.safetensors", XL)
    fake_st(imagemodels.loras_dir() / "inkstyle.safetensors", ["lora_unet_x.lora_down.weight", "lora_te2_y.alpha"])
    added = imagemodels.rescan()
    assert {a["kind"] for a in added} == {"model", "lora"} and imagemodels.rescan() == []
    mid = next(a["id"] for a in added if a["kind"] == "model")
    imagemodels.set_default(mid)
    lst = imagemodels.listing()
    assert lst["default"] == mid and len(lst["models"]) == 5 and len(lst["loras"]) == 1
    assert imagemodels.get(None)["preset"] == "illustrious"
    imagemodels.remove(mid)
    assert imagemodels.listing()["default"] == imagemodels.BUILTIN
    assert not (imagemodels.models_dir() / "waiIllustriousSDXL_v150.safetensors").exists()


def test_civitai_and_hugging_face_links(home, monkeypatch):
    calls = []
    def api(url, token=""):
        calls.append(url)
        return {"id": 99, "name": "v15", "baseModel": "Illustrious", "model": {"name": "WAI-NSFW-illustrious", "type": "Checkpoint"},
                "files": [{"name": "wai.safetensors", "primary": True, "downloadUrl": "https://civitai.com/api/download/models/99"},
                          {"name": "wai.pt"}]}
    monkeypatch.setattr(imagemodels, "_api", api)
    t = imagemodels._civitai_target("https://civitai.com/models/827184/wai?modelVersionId=99")
    assert t["preset"] == "illustrious" and t["file"] == "wai.safetensors" and not t["lora"]
    assert calls[-1].endswith("/model-versions/99")
    h = imagemodels._hf_target("https://huggingface.co/a/b/blob/main/x.safetensors")
    assert h["url"] == "https://huggingface.co/a/b/resolve/main/x.safetensors"


def test_civitai_key_is_private(home):
    imagemodels.set_civitai_token("abc123")
    p = imagemodels._secrets_path()
    assert imagemodels.civitai_token() == "abc123" and imagemodels.listing()["civitai_key"] is True
    if sys.platform != "win32":
        assert stat.S_IMODE(p.stat().st_mode) == 0o600


def test_plan_uses_the_models_preset(home):
    fake_st(imagemodels.models_dir() / "waiIllustriousSDXL_v150.safetensors", XL)
    mid = imagemodels.rescan()[0]["id"]
    st = ImageSolver(None).plan("draw a knight in the rain", model_id=mid)
    assert (st["steps"], st["cfg"], st["sampler"], st["clip_skip"]) == (28, 6, "euler_a", 2)
    assert st["prompt"].startswith("masterpiece") and st["model_id"] == mid
    again = ImageSolver(None).plan("now at night", base=dict(st, steps=35))
    assert again["steps"] == 35 and again["model_id"] == mid  # a follow-up keeps your changes


FAKE_SD = r'''#!%s
import sys, json
a = sys.argv[1:]
if "--help" in a:
    print("  --vae [VAE]\n  --sampling-method\n  --vae-tiling\n  --clip-skip\n  --lora-model-dir"); sys.exit(0)
o = {a[i]: a[i+1] for i in range(len(a) - 1) if a[i].startswith("-")}
open(o["-o"] + ".args", "w").write(json.dumps(a))
open(o["-o"], "wb").write(b"\x89PNG\r\n\x1a\n" + b"0" * 100)
'''


@pytest.mark.skipif(sys.platform == "win32", reason="stand-in engine is a script")
def test_generate_passes_model_settings_and_loras(home, monkeypatch):
    monkeypatch.setattr(imagegen, "free_gpu_memory", lambda **k: None)
    sd = home / "image" / "runtime" / "bin" / "sd"
    sd.parent.mkdir(parents=True)
    sd.write_text(FAKE_SD % sys.executable); sd.chmod(sd.stat().st_mode | stat.S_IEXEC)
    d = imagemodels.models_dir()
    (d / imagegen.MODEL["vae_file"]).write_bytes(b"x")
    fake_st(d / "waiIllustriousSDXL_v150.safetensors", XL)
    fake_st(imagemodels.loras_dir() / "inkstyle.safetensors", ["lora_unet_x.lora_down.weight", "lora_te2_y.alpha"])
    reg = {a["kind"]: a["id"] for a in imagemodels.rescan()}
    out = imagegen.generate("1girl, knight", model_id=reg["model"], seed=3, loras=[{"id": reg["lora"], "weight": 0.7}])
    args = json.loads(open(out["path"] + ".args").read())
    j = " ".join(args)
    assert "--clip-skip 2" in j and "--sampling-method euler_a" in j and "--steps 28" in j
    assert "<lora:inkstyle:0.7>" in j and "--lora-model-dir" in j
    assert out["settings"]["model_id"] == reg["model"]
