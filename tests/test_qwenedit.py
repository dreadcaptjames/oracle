from pathlib import Path

from oracle import qwenedit, imagegen


def test_command_passes_every_photo_and_2511_args(monkeypatch, tmp_path):
    files = {"diffusion": tmp_path / "qwen-image-edit-2511-Q4_K_M.gguf", "text": tmp_path / "t.gguf",
             "vae": tmp_path / "v.safetensors"}
    monkeypatch.setattr(qwenedit.qwenimage, "ensure", lambda *a, **k: files)
    monkeypatch.setattr("oracle.imageedit.large_card", lambda: False)
    help_ = "--llm -r --model-args --sampling-method --flow-shift --offload-to-cpu "
    cmd = qwenedit.command(Path("sd"), help_, ["a.png", "b.png", "c.png"], "p", 1344, 768, 1, tmp_path / "o.png")
    assert cmd.count("-r") == 3 and "qwen_image_zero_cond_t=true" in cmd and "--offload-to-cpu" in cmd
    assert cmd[cmd.index("--cfg-scale") + 1] == "2.5"


def test_direct_falls_back_without_llm():
    p = qwenedit.direct(None, "make a thumbnail", [{"what": "soldier"}, {"what": "station"}])
    assert "image 1" in p and "image 2" in p


def test_remix_preferred_then_montage_fallback(monkeypatch, tmp_path):
    from oracle.core import Oracle
    o = Oracle.__new__(Oracle)
    o.llm = None
    monkeypatch.setattr(qwenedit, "usable", lambda: True)
    monkeypatch.setattr("oracle.montage.MontageSolver.see", lambda self, p, s: [{"what": "x"}] * len(p))
    monkeypatch.setattr(qwenedit, "remix", lambda paths, prompt, fmt, progress=None: {
        "path": str(tmp_path / "oracle-thumb-1.png"), "seed": 1, "seconds": 5.0,
        "settings": {"width": 1344, "height": 768, "model": "Qwen-Image-Edit"}})
    a = o._remix("youtube thumbnail", ["a.png", "b.png", "c.png"], None, "youtube")
    assert a.meta["remix"]["photos"] == 3
    assert o._remix("a montage please", ["a.png"], None, "youtube") is None

    def boom(*a, **k):
        raise RuntimeError("no gpu")
    monkeypatch.setattr(qwenedit, "remix", boom)
    assert o._remix("thumbnail", ["a.png", "b.png"], None, "youtube") is None
