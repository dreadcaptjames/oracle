"""ComfyUI as the picture engine: recognising models, recipes, graphs, finding Easy AI Images, and routing."""
import json
import struct
from pathlib import Path

import pytest

from oracle import comfy, imagegen, imagemodels


def fake_st(path, shapes):
    header = {k: {"dtype": "F16", "shape": v, "data_offsets": [0, 2]} for k, v in shapes.items()}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0")
    return path


ZIMAGE = {"cap_embedder.1.bias": [3840], "cap_pad_token": [1, 3840], "x_embedder.weight": [3840, 64],
          "noise_refiner.0.attention.k_norm.weight": [128]}
SDXL_CKPT = {"model.diffusion_model.input_blocks.0.0.weight": [320, 4, 3, 3],
             "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight": [640, 2048],
             "conditioner.embedders.1.model.ln_final.weight": [1280], "first_stage_model.decoder.conv_in.weight": [1]}
SD15_CKPT = {"model.diffusion_model.input_blocks.0.0.weight": [320, 4, 3, 3],
             "model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight": [320, 768],
             "cond_stage_model.transformer.text_model.final_layer_norm.weight": [768],
             "first_stage_model.decoder.conv_in.weight": [1]}
FLUX_DEV = {"double_blocks.0.img_attn.norm.key_norm.scale": [128], "img_in.weight": [3072, 64],
            "guidance_in.in_layer.weight": [3072, 256]}
QWEN = {"txt_norm.weight": [3584], "transformer_blocks.0.attn.add_k_proj.weight": [3072, 3072]}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(imagegen.setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(comfy.Path, "home", staticmethod(lambda: tmp_path / "user"))
    monkeypatch.delenv("ORACLE_COMFY_ROOT", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    return tmp_path


def test_identifies_model_kinds():
    assert comfy.identify(ZIMAGE, "z_image_turbo_bf16.safetensors") == {
        "kind": "diffusion_model", "family": "zimage", "variant": None, "distilled": True, "text": False, "vae": False}
    xl = comfy.identify(SDXL_CKPT, "juggernaut.safetensors")
    assert (xl["kind"], xl["family"], xl["text"], xl["vae"]) == ("checkpoint", "sdxl", True, True)
    assert comfy.identify(SD15_CKPT, "dreamshaper.safetensors")["family"] == "sd15"
    dev = comfy.identify(FLUX_DEV, "flux1-dev.safetensors")
    assert (dev["family"], dev["variant"]) == ("flux1", "dev")
    schnell = comfy.identify({k: v for k, v in FLUX_DEV.items() if not k.startswith("guidance")}, "flux1-schnell.safetensors")
    assert (schnell["variant"], schnell["distilled"]) == ("schnell", True)
    assert comfy.identify(QWEN, "qwen_image.safetensors")["family"] == "qwen"
    assert comfy.identify(QWEN, "qwen_image_edit.safetensors")["variant"] == "special"
    lora = comfy.identify({"lora_unet_input_blocks_4_1_transformer_blocks_0_attn2_to_k.lora_down.weight": [16, 2048]}, "x")
    assert lora == {"kind": "lora", "family": "sdxl"}
    assert comfy.identify({"foo": [1]}, "x") == {"kind": "unknown"}


def test_helpers_and_recipes():
    z = comfy.identify(ZIMAGE, "z_image_turbo.safetensors")
    assert comfy.helpers_for(z) == ["qwen3-4b", "vae-flux"]
    assert comfy.settings_for(z)["steps"] == 8 and comfy.settings_for(z)["cfg"] == 1.0
    assert comfy.helpers_for(comfy.identify(SDXL_CKPT, "a.safetensors")) == []  # a full checkpoint has them built in
    assert comfy.unsupported(comfy.identify(QWEN, "qwen_image_edit.safetensors"))
    assert comfy.unsupported(z) is None


def _classes(graph):
    return [n["class_type"] for n in graph.values()]


def test_graph_for_a_full_checkpoint_with_lora_and_clip_skip():
    info = comfy.identify(SDXL_CKPT, "pony.safetensors")
    g = comfy.build_graph(info, "pony.safetensors", prompt="a fox", negative="blurry", width=832, height=1216,
                          steps=25, cfg=6, sampler="euler_ancestral", scheduler="normal", seed=7, clip_skip=2,
                          loras=[("style.safetensors", 0.8)])
    cls = _classes(g)
    assert cls[0] == "CheckpointLoaderSimple" and "LoraLoader" in cls and "CLIPSetLastLayer" in cls
    assert cls.count("CLIPTextEncode") == 2 and cls[-1] == "SaveImage"
    ks = next(n for n in g.values() if n["class_type"] == "KSampler")["inputs"]
    assert (ks["seed"], ks["steps"], ks["denoise"]) == (7, 25, 1.0)
    lat = next(n for n in g.values() if n["class_type"] == "EmptyLatentImage")["inputs"]
    assert (lat["width"], lat["height"]) == (832, 1216)
    skip = next(n for n in g.values() if n["class_type"] == "CLIPSetLastLayer")["inputs"]
    assert skip["stop_at_clip_layer"] == -2
    # every link points at a node that exists
    for n in g.values():
        for v in n["inputs"].values():
            if isinstance(v, list):
                assert v[0] in g


def test_graph_for_a_bare_diffusion_model_and_picture_to_picture():
    info = comfy.identify(ZIMAGE, "z_image_turbo.safetensors")
    helpers = {"qwen3-4b": "qwen_3_4b_fp8_mixed.safetensors", "vae-flux": "ae.safetensors"}
    g = comfy.build_graph(info, "z.safetensors", prompt="a fox", width=1024, height=1024, steps=8, cfg=1.0,
                          sampler="res_multistep", scheduler="simple", seed=1, helpers=helpers,
                          init_image="start.png", strength=0.5, mask="mask.png")
    cls = _classes(g)
    for c in ("UNETLoader", "CLIPLoader", "VAELoader", "ModelSamplingAuraFlow", "ConditioningZeroOut", "LoadImage",
              "ImageScale", "VAEEncode", "LoadImageMask", "SetLatentNoiseMask"):
        assert c in cls, c
    assert next(n for n in g.values() if n["class_type"] == "CLIPLoader")["inputs"]["type"] == "lumina2"
    assert next(n for n in g.values() if n["class_type"] == "KSampler")["inputs"]["denoise"] == 0.5


def test_flux_dev_uses_guidance_not_cfg():
    info = comfy.identify(FLUX_DEV, "flux1-dev.safetensors")
    helpers = {"clip-l": "clip_l.safetensors", "t5": "t5.safetensors", "vae-flux": "ae.safetensors"}
    g = comfy.build_graph(info, "f.safetensors", prompt="a fox", cfg=3.5, helpers=helpers)
    assert next(n for n in g.values() if n["class_type"] == "FluxGuidance")["inputs"]["guidance"] == 3.5
    assert next(n for n in g.values() if n["class_type"] == "KSampler")["inputs"]["cfg"] == 1.0
    assert next(n for n in g.values() if n["class_type"] == "DualCLIPLoader")["inputs"]["type"] == "flux"


def test_sampler_names_and_pytorch_choice():
    assert comfy.SAMPLER_NAMES["euler_a"] == "euler_ancestral"
    assert comfy.SAMPLER_NAMES["dpm++2m"] == "dpmpp_2m"
    assert comfy.torch_args("nvidia", "linux")[-1].endswith("/cu130")
    assert comfy.torch_args("nvidia-legacy", "win32")[-1].endswith("/cu126")
    assert comfy.torch_args("cpu", "linux")[-1].endswith("/cpu")
    assert comfy.torch_args("apple", "darwin") == ["torch", "torchvision", "torchaudio"]
    assert "rocm" in " ".join(comfy.torch_args("amd", "win32"))


def _fake_engine(root: Path):
    (root / f"ComfyUI-{comfy.COMFY_VERSION}").mkdir(parents=True)
    (root / f"ComfyUI-{comfy.COMFY_VERSION}" / "main.py").write_text("")
    py = comfy._python_in(root)
    py.parent.mkdir(parents=True)
    py.write_text("")
    (root / "installed.json").write_text(json.dumps({"comfy": comfy.COMFY_VERSION, "vendor": "cpu"}))


def test_uses_easy_ai_images_engine_and_its_helper_files(home, monkeypatch):
    monkeypatch.delenv("ORACLE_COMFY", raising=False)
    assert comfy.engine() is None and not comfy.enabled()
    easy = home / "user" / "EasyAI"
    _fake_engine(easy / "engine")
    e = comfy.engine()
    assert e["shared"] and e["comfy"] == easy / "engine" / f"ComfyUI-{comfy.COMFY_VERSION}"
    assert comfy.enabled()
    (easy / "models" / "vae").mkdir(parents=True)
    (easy / "models" / "vae" / "ae.safetensors").write_text("x")
    assert comfy.find_helper("vae-flux") == easy / "models" / "vae" / "ae.safetensors"
    conf = json.loads(comfy._extra_paths_file().read_text())
    assert any(v.get("vae") == str(easy / "models" / "vae") for v in conf.values())
    comfy.set_enabled(False)
    assert not comfy.enabled() and comfy.status()["installed"]
    comfy.set_enabled(True)
    # its own engine, once set up, wins
    _fake_engine(comfy.own_root())
    assert not comfy.engine()["shared"]


def test_easy_ai_images_data_folder_from_its_settings(home, monkeypatch):
    other = home / "D" / "Pictures AI"
    _fake_engine(other / "engine")
    conf = home / "user" / ".config" / "Easy AI Images"
    conf.mkdir(parents=True)
    (conf / "settings.json").write_text(json.dumps({"dataDir": str(other)}))
    monkeypatch.setattr(comfy.sys, "platform", "linux")
    assert comfy.engine()["root"] == other / "engine"


def test_registers_models_only_comfy_reads(home):
    f = fake_st(imagemodels.models_dir() / "z_image_turbo_bf16.safetensors", ZIMAGE)
    e = imagemodels.register(f)
    assert (e["arch"], e["preset"], e["family"]) == ("comfy", "comfy", "zimage")
    with pytest.raises(imagemodels.ModelError):
        imagemodels.register(fake_st(imagemodels.models_dir() / "weird.safetensors", {"foo": [1]}))


def test_comfy_only_model_needs_the_engine(home):
    e = imagemodels.register(fake_st(imagemodels.models_dir() / "z.safetensors", ZIMAGE))
    with pytest.raises(imagegen.ImageError, match="ComfyUI"):
        imagegen.generate("a fox", model_id=e["id"])


def test_generate_routes_through_comfy(home, monkeypatch):
    monkeypatch.delenv("ORACLE_COMFY", raising=False)
    _fake_engine(comfy.own_root())
    e = imagemodels.register(fake_st(imagemodels.models_dir() / "z_image_turbo.safetensors", ZIMAGE))
    seen = {}

    def fake_paint(m, **kw):
        seen.update(kw, model=m["id"])
        Path(kw["out"]).write_bytes(b"png")
        return {"steps": 8, "cfg": 1.0, "sampler": "res_multistep", "scheduler": "simple", "width": 1024,
                "height": 1024, "device": "cpu", "extra": []}
    monkeypatch.setattr(comfy, "paint", fake_paint)
    monkeypatch.setattr(imagegen, "ensure_runtime", lambda *a: pytest.fail("the built-in engine was used"))
    r = imagegen.generate("a fox in snow", model_id=e["id"], seed=5, steps=0, cfg=0)
    assert Path(r["path"]).exists() and r["settings"]["engine"] == "comfyui" and r["seed"] == 5
    assert seen["model"] == e["id"] and seen["steps"] is None and seen["prompt"].startswith("a fox")


def test_generate_keeps_the_safety_checks_with_comfy(home, monkeypatch):
    monkeypatch.delenv("ORACLE_COMFY", raising=False)
    _fake_engine(comfy.own_root())
    e = imagemodels.register(fake_st(imagemodels.models_dir() / "z.safetensors", ZIMAGE))
    monkeypatch.setattr(comfy, "paint", lambda *a, **k: pytest.fail("painted"))
    from oracle import adult
    monkeypatch.setattr(adult, "enabled", lambda: True)
    with pytest.raises(Exception):
        imagegen.generate("a nude 12 year old girl", model_id=e["id"])


class _FakeComfy:
    """A tiny stand-in for ComfyUI's web API and WebSocket, to test the job runner."""

    def __init__(self, tmp):
        import http.server
        import socketserver
        import threading
        out = tmp
        fake = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.posted = body
                data = json.dumps({"prompt_id": "p1"}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                import base64
                import hashlib
                key = self.headers["Sec-WebSocket-Key"]
                acc = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest())
                self.wfile.write(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                                 b"Sec-WebSocket-Accept: " + acc + b"\r\n\r\n")
                import time
                while not getattr(fake, "posted", None):
                    time.sleep(0.02)
                (out / "oracle-1_00001_.png").write_bytes(b"png")

                def send(obj, op=1):
                    p = json.dumps(obj).encode() if op == 1 else obj
                    head = bytes([0x80 | op]) + (bytes([len(p)]) if len(p) < 126 else bytes([126]) + struct.pack(">H", len(p)))
                    self.wfile.write(head + p)
                send({"type": "progress", "data": {"value": 1, "max": 2, "prompt_id": "p1"}})
                send(struct.pack(">II", 1, 1) + b"\xff\xd8jpeg", op=2)
                send({"type": "progress", "data": {"value": 2, "max": 2, "prompt_id": "p1"}})
                send({"type": "executed", "data": {"prompt_id": "p1", "output": {"images": [
                    {"filename": "oracle-1_00001_.png", "subfolder": "", "type": "output"}]}}})
                send({"type": "execution_success", "data": {"prompt_id": "p1"}})
                self.wfile.flush()
                time.sleep(0.3)

        self.srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


def test_job_runner_follows_progress_and_collects_the_picture(home, monkeypatch):
    out = comfy._data_dir("output")
    fake = _FakeComfy(out)

    class Proc:
        def poll(self):
            return None
    monkeypatch.setattr(comfy, "_url", fake.url)
    monkeypatch.setattr(comfy, "_proc", Proc())
    said = []
    preview = home / "x.preview.png"
    files = comfy.run({"1": {"class_type": "SaveImage", "inputs": {}}}, said.append, preview=preview)
    assert files == [out / "oracle-1_00001_.png"]
    assert fake.posted["prompt"]["1"]["class_type"] == "SaveImage"
    assert any("step 2 of 2 (100%)" in s for s in said)
    assert preview.read_bytes() == b"\xff\xd8jpeg"
    fake.srv.shutdown()


def test_refusal_and_error_explanations():
    msg = comfy._explain_refusal({"error": {"message": "Prompt outputs failed validation"},
                                  "node_errors": {"1": {"class_type": "CheckpointLoaderSimple", "errors": [
                                      {"message": "Value not in list", "details": "ckpt_name: 'x' not in []"}]}}})
    assert "CheckpointLoaderSimple" in msg and "not in list" in msg
    assert comfy._explain_error("torch.OutOfMemoryError", "CUDA out of memory") == comfy.OUT_OF_MEMORY
    assert "don't fit" in comfy._explain_error("RuntimeError", "size mismatch for x")


# ------------------------------------------------------------------ every kind of computer

def nv(name, driver="581.15", gb=12):
    return {"vendor": "nvidia", "name": name, "vram_gb": gb, "driver": driver, "gfx": ""}


@pytest.mark.parametrize("hw,plat,mach,kind,ok", [
    (nv("NVIDIA GeForce RTX 4070"), "win32", "amd64", "nvidia", True),
    (nv("NVIDIA GeForce RTX 3060", "572.16"), "win32", "amd64", "nvidia-cu128", True),
    (nv("NVIDIA GeForce RTX 3060", "546.33"), "linux", "x86_64", "nvidia-legacy", True),
    (nv("NVIDIA GeForce RTX 5090", "546.33"), "win32", "amd64", "cpu", False),
    (nv("NVIDIA GeForce RTX 5080", "576.02"), "win32", "amd64", "nvidia-cu128", True),
    (nv("NVIDIA GeForce GTX 1080 Ti"), "win32", "amd64", "nvidia-legacy", True),
    (nv("NVIDIA GeForce GTX 970"), "linux", "x86_64", "nvidia-legacy", True),
    (nv("NVIDIA GeForce GTX 750 Ti"), "win32", "amd64", "nvidia-legacy", True),
    (nv("Tesla V100-PCIE-16GB"), "linux", "x86_64", "nvidia-legacy", True),
    (nv("NVIDIA GeForce GTX 780"), "win32", "amd64", "cpu", False),
    (nv("NVIDIA GeForce GT 730"), "win32", "amd64", "cpu", False),
    (nv("NVIDIA GeForce RTX 2060", "472.12"), "win32", "amd64", "cpu", False),
    (nv("NVIDIA GeForce RTX 2060", ""), "win32", "amd64", "cpu", False),
    ({"vendor": "amd", "name": "AMD Radeon RX 7900 XTX", "gfx": ""}, "win32", "amd64", "amd", True),
    ({"vendor": "amd", "name": "AMD Radeon RX 9070 XT", "gfx": ""}, "win32", "amd64", "amd", True),
    ({"vendor": "amd", "name": "AMD Radeon RX 5700 XT", "gfx": ""}, "win32", "amd64", "amd", True),
    ({"vendor": "amd", "name": "AMD Radeon RX 6600", "gfx": ""}, "win32", "amd64", "amd", True),
    ({"vendor": "amd", "name": "Radeon RX Vega", "gfx": ""}, "win32", "amd64", "cpu", False),
    ({"vendor": "amd", "name": "Radeon RX 580 Series", "gfx": ""}, "win32", "amd64", "cpu", False),
    ({"vendor": "amd", "name": "AMD Radeon RX 6700 XT", "gfx": "gfx1031"}, "linux", "x86_64", "amd", True),
    ({"vendor": "amd", "name": "AMD Radeon RX 6800", "gfx": "gfx1030"}, "linux", "x86_64", "amd", True),
    ({"vendor": "amd", "name": "Radeon RX 580", "gfx": "gfx803"}, "linux", "x86_64", "cpu", False),
    ({"vendor": "amd", "name": "Radeon RX 5700", "gfx": "gfx1010"}, "linux", "x86_64", "cpu", False),
    ({"vendor": "amd", "name": "Radeon VII", "gfx": "gfx906"}, "linux", "x86_64", "cpu", False),
    ({"vendor": "intel", "name": "Intel(R) Arc(TM) A770 Graphics"}, "win32", "amd64", "intel", True),
    ({"vendor": "intel", "name": "Intel Arc"}, "linux", "x86_64", "intel", True),
    ({"vendor": "apple", "name": "Apple Silicon"}, "darwin", "arm64", "apple", True),
    ({"vendor": None, "name": "Intel Mac"}, "darwin", "x86_64", "cpu", False),
    ({"vendor": None, "name": ""}, "win32", "arm64", "cpu", True),
    ({"vendor": None, "name": ""}, "linux", "x86_64", "cpu", True),
])
def test_plan_covers_every_kind_of_computer(hw, plat, mach, kind, ok):
    p = comfy.plan(hw, plat, mach)
    assert (p["vendor"], p["ok"]) == (kind, ok)
    assert p["ok"] or p["why"]  # a refusal always says why
    assert p["gpu"] == (kind != "cpu")


def test_plan_sets_amd_override_only_where_needed():
    assert comfy.plan({"vendor": "amd", "name": "RX 6600", "gfx": "gfx1032"}, "linux", "x86_64")["env"] == \
        {"HSA_OVERRIDE_GFX_VERSION": "10.3.0"}
    assert comfy.plan({"vendor": "amd", "name": "RX 7900", "gfx": "gfx1100"}, "linux", "x86_64")["env"] == {}
    assert comfy.plan({"vendor": "amd", "name": "RX 7900", "gfx": ""}, "win32", "amd64")["env"] == {}


def test_torch_for_each_kind():
    assert comfy.torch_args("nvidia-cu128", "win32")[-1].endswith("/cu128")
    assert comfy.torch_args("nvidia-legacy", "linux")[-1].endswith("/cu126")
    assert comfy.torch_args("cpu", "win32")[-1].endswith("/cpu")


def test_rocm_target_from_kernel(tmp_path):
    (tmp_path / "0").mkdir()
    (tmp_path / "0" / "properties").write_text("cpu_cores_count 8\ngfx_target_version 0\n")
    (tmp_path / "1").mkdir()
    (tmp_path / "1" / "properties").write_text("simd_count 64\ngfx_target_version 100301\n")
    assert comfy._rocm_target(str(tmp_path)) == "gfx1031"
    (tmp_path / "1" / "properties").write_text("gfx_target_version 110001\n")
    assert comfy._rocm_target(str(tmp_path)) == "gfx1101"


def test_windows_registry_cards():
    out = ("AMD Radeon RX 7800 XT|17163091968|\nMicrosoft Basic Display Adapter||\n"
           "Intel(R) UHD Graphics 770||134217728\n")
    cards = imagegen.parse_windows_gpus(out)
    assert cards == [{"name": "AMD Radeon RX 7800 XT", "vram_mb": 16368}, {"name": "Intel(R) UHD Graphics 770", "vram_mb": 128}]


def test_windows_amd_and_arc_get_the_vulkan_engine(monkeypatch):
    assets = [{"name": n} for n in ("sd-master-abc-bin-win-avx2-x64.zip", "sd-master-abc-bin-win-vulkan-x64.zip",
                                     "sd-master-abc-bin-win-cuda12-x64.zip", "cudart-sd-bin-win-cu12-x64.zip")]
    monkeypatch.setattr(imagegen.sys, "platform", "win32")
    pick = lambda v: [a["name"] for a in imagegen._pick_asset(assets, {"vendor": v})]
    assert pick("amd") == ["sd-master-abc-bin-win-vulkan-x64.zip"]
    assert pick("intel") == ["sd-master-abc-bin-win-vulkan-x64.zip"]
    assert pick(None) == ["sd-master-abc-bin-win-avx2-x64.zip"]
    monkeypatch.setattr(imagegen, "_WIN_GPUS", [{"name": "Intel(R) UHD Graphics", "vram_mb": 128},
                                                {"name": "Intel(R) Arc(TM) B580 Graphics", "vram_mb": 12000}])
    assert imagegen.vulkan_card()["vendor"] == "intel"
    monkeypatch.setattr(imagegen, "_WIN_GPUS", [{"name": "AMD Radeon(TM) Graphics", "vram_mb": 512}])
    assert imagegen.vulkan_card() is None  # built-in graphics: the processor build stays


def test_engine_uses_processor_when_card_check_failed(home, monkeypatch):
    root = comfy.own_root()
    root.mkdir(parents=True)
    (root / "installed.json").write_text(json.dumps({"comfy": "x", "vendor": "nvidia", "device": "cpu", "why": "no card"}))
    assert comfy._installed_info(root)["device"] == "cpu"
    monkeypatch.setattr(comfy, "_HW", {"vendor": None, "name": "", "vram_gb": 0, "driver": "", "gfx": ""})
    st = comfy.status()
    assert st["possible"] and not st["gpu"] and st["setup_gb"] == 6


def test_install_refuses_with_reason(home, monkeypatch):
    monkeypatch.setattr(comfy, "_HW", {"vendor": None, "name": "Intel Mac", "vram_gb": 0, "driver": "", "gfx": ""})
    monkeypatch.setattr(comfy.sys, "platform", "darwin")
    monkeypatch.setattr(comfy, "_machine", lambda: "x86_64")
    with pytest.raises(comfy.ComfyError, match="Intel Mac"):
        comfy.install()


# ---------------------------------------------------------------- video

def _video(mid, image=False, cfg=5.0):
    files = {h: Path(comfy.HELPERS[h][2]).name for h in comfy.film_files(mid, image)}
    return comfy.build_video_graph(mid, files, prompt="a fox runs", negative="still", width=832, height=480,
                                   frames=33, fps=16, seed=9, steps=20, cfg=cfg, shift=8,
                                   start_image="start.png" if image else None)


def _node(g, cls):
    return [n["inputs"] for n in g.values() if n["class_type"] == cls]


def test_wan21_text_to_video_graph():
    g = _video("wan21-1.3b")
    assert _node(g, "UNETLoader")[0]["unet_name"] == "wan2.1_t2v_1.3B_fp16.safetensors"
    assert _node(g, "CLIPLoader")[0] == {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan",
                                         "device": "default"}
    assert _node(g, "VAELoader")[0]["vae_name"] == "wan_2.1_vae.safetensors"
    assert _node(g, "EmptyHunyuanLatentVideo")[0]["length"] == 33
    k = _node(g, "KSampler")[0]
    assert (k["sampler_name"], k["scheduler"], k["steps"], k["seed"]) == ("uni_pc", "simple", 20, 9)
    assert _node(g, "CreateVideo")[0]["fps"] == 16.0
    assert _node(g, "SaveVideo")[0]["format"] == "mp4" and _node(g, "SaveVideo")[0]["format.codec"] == "h264"
    assert "ConditioningZeroOut" not in _classes(g)


def test_wan22_5b_starts_from_a_photo_in_its_latent():
    g = _video("wan22-5b", image=True)
    lat = _node(g, "Wan22ImageToVideoLatent")[0]
    assert "start_image" in lat and _node(g, "LoadImage")[0]["image"] == "start.png"
    assert _node(g, "VAELoader")[0]["vae_name"] == "wan2.2_vae.safetensors"
    assert "start_image" not in _node(_video("wan22-5b"), "Wan22ImageToVideoLatent")[0]


def test_wan22_14b_hands_over_between_its_two_experts():
    g = _video("wan22-14b")
    assert [u["unet_name"] for u in _node(g, "UNETLoader")] == [
        "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors", "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors"]
    first, second = _node(g, "KSamplerAdvanced")
    assert (first["start_at_step"], first["end_at_step"], first["return_with_leftover_noise"]) == (0, 10, "enable")
    assert (second["start_at_step"], second["add_noise"]) == (10, "disable")
    assert second["latent_image"][0] in g and g[second["latent_image"][0]]["class_type"] == "KSamplerAdvanced"
    assert len(_node(g, "ModelSamplingSD3")) == 2
    gi = _video("wan22-14b", image=True)
    assert _node(gi, "UNETLoader")[0]["unet_name"].startswith("wan2.2_i2v_high")
    assert _node(gi, "WanImageToVideo") and not _node(gi, "EmptyHunyuanLatentVideo")


def test_video_at_cfg_1_skips_the_negative():
    g = _video("wan21-1.3b", cfg=1.0)
    assert "ConditioningZeroOut" in _classes(g) and len(_node(g, "CLIPTextEncode")) == 1


def test_video_files_reuse_what_is_on_disk(home):
    have = imagemodels.models_dir() / "wan_2.1_vae.safetensors"  # the built-in engine's copy
    have.write_bytes(b"x")
    assert comfy.find_helper("vae-wan21") == have
    assert comfy.film_files("wan22-14b", image=True) == ["wan22-i2v-high", "wan22-i2v-low", "umt5", "vae-wan21"]


def test_video_goes_through_comfy_when_it_is_on(home, monkeypatch, tmp_path):
    from oracle import videogen, sdserver
    monkeypatch.setattr(comfy, "can_film", lambda mid: True)
    monkeypatch.setattr(sdserver, "stop", lambda: None)
    monkeypatch.setattr(imagegen, "free_gpu_memory", lambda **k: None)
    monkeypatch.setattr(imagegen, "ensure_runtime", lambda *a, **k: pytest.fail("used the built-in engine"))
    seen = {}

    def film(mid, **kw):
        seen.update(kw, mid=mid)
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"v")
        return {"path": clip, "width": kw["width"], "height": kw["height"], "frames": kw["frames"], "steps": 20,
                "cfg": 5.0, "shift": 8.0, "sampler": "uni_pc", "device": "cuda"}

    monkeypatch.setattr(comfy, "film", film)
    monkeypatch.setattr(videogen, "to_mp4", lambda src, dest, **k: dest.write_bytes(src.read_bytes()) and dest)
    monkeypatch.setattr(videogen, "probe", lambda p: {"seconds": 2.0, "width": 1280, "height": 704})
    monkeypatch.setattr(videogen, "thumbnail", lambda p: p.with_suffix(".jpg"))
    r = videogen.generate("a fox", model_id="wan22-5b", steps=30, cfg=5.0, seed=4)
    assert seen["mid"] == "wan22-5b" and seen["steps"] is None and seen["seed"] == 4  # 30 is the built-in default
    assert (seen["width"], seen["height"], seen["frames"]) == (1280, 704, 65)
    assert r["settings"]["engine"] == "comfyui" and Path(r["path"]).exists() and not (tmp_path / "clip.mp4").exists()


def test_video_comfy_failure_without_builtin_files_is_reported(home, monkeypatch):
    from oracle import videogen

    def boom(mid, **kw):
        raise comfy.ComfyError("the GPU ran out of memory")

    monkeypatch.setattr(comfy, "can_film", lambda mid: True)
    monkeypatch.setattr(comfy, "film", boom)
    monkeypatch.setattr(imagegen, "free_gpu_memory", lambda **k: None)
    monkeypatch.setattr(imagegen, "ensure_runtime", lambda *a, **k: pytest.fail("would download the built-in engine"))
    with pytest.raises(imagegen.ImageError, match="out of memory"):
        videogen.generate("a fox", model_id="wan22-5b")


def test_video_listing_names_the_engine(home, monkeypatch):
    from oracle import videogen
    monkeypatch.setattr(imagegen, "gpu", lambda: {"vendor": None})
    monkeypatch.setattr(imagegen, "find_binary", lambda: None)
    monkeypatch.setattr(comfy, "can_film", lambda mid: mid in comfy.FILMS)
    rows = {r["id"]: r for r in videogen.listing()["models"]}
    assert rows["wan22-5b"]["engine"] == "comfyui" and rows["wan22-5b"]["steps"] == 20
    assert "18.1 GB" in rows["wan22-5b"]["note"] and not rows["wan22-5b"]["installed"]
    assert rows["ltx25"]["engine"] == "built-in" and rows["wan22-5b-fast"]["engine"] == "built-in"
