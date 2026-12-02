import json

from oracle import devices, imagegen, setup
from oracle.solvers import llm as L


def test_choices_and_effects(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    assert devices.load() == {"text": "auto", "image": "auto", "music": "auto", "upscale": "auto"}
    assert imagegen.runtime_dir().name == "runtime"
    devices.set_choice("image", "cpu")
    assert devices.cpu("image") and imagegen.runtime_dir().name == "runtime-cpu"
    assert devices.env("image")["CUDA_VISIBLE_DEVICES"] == "" and devices.env("music") == {}
    try:
        devices.set_choice("image", "turbo")
        assert False
    except ValueError:
        pass


def test_cpu_build_is_picked():
    assets = [{"name": n, "browser_download_url": n} for n in (
        "sd-master-bin-Linux-Ubuntu-24.04-x86_64.zip", "sd-master-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
        "sd-master-bin-Linux-Ubuntu-24.04-x86_64-cuda.zip")]
    import sys
    if sys.platform.startswith("linux"):
        assert imagegen._pick_asset(assets, {"vendor": None})[0]["name"].endswith("x86_64.zip")
        assert "vulkan" in imagegen._pick_asset(assets, {"vendor": "amd"})[0]["name"]


def test_language_model_on_processor(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    s = L.LocalLLMSolver(model="m")
    monkeypatch.setattr(s, "trained_context", lambda model=None: 32768)
    sent = []

    class R:
        def __init__(self): pass
        def read(self): return b'{"response":"ok","message":{"content":"ok"}}'
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(L.urllib.request, "urlopen", lambda req, timeout=0: (sent.append(json.loads(req.data)), R())[1])
    s.generate("hi")
    assert "num_gpu" not in sent[-1]["options"]
    devices.set_choice("text", "cpu")
    s.generate("hi")
    s.chat([{"role": "user", "content": "hi"}])
    assert sent[-2]["options"]["num_gpu"] == 0 and sent[-1]["options"]["num_gpu"] == 0


def test_context_setting(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    assert devices.context() == 131072 and L.memory_cap() == 131072
    devices.set_context(65536)
    devices.set_choice("music", "cpu")  # other settings keep the memory choice
    assert devices.context() == 65536 and devices.cpu("music")
    try:
        devices.set_context(1000)
        assert False
    except ValueError:
        pass
    s = L.LocalLLMSolver(model="m")
    monkeypatch.setattr(s, "trained_context", lambda model=None: 131072)
    devices.set_context(131072)
    assert s.num_ctx(100_000) == 131072 and s.num_ctx(500) == 8192
    monkeypatch.setattr(s, "trained_context", lambda model=None: 32768)  # never past what the model knows
    assert s.num_ctx(100_000) == 32768
