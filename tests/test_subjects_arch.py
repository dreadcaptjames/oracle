from oracle import subjects


def test_matching_by_arch(tmp_path, monkeypatch):
    from oracle import imagemodels
    monkeypatch.setattr(subjects, "root", lambda: tmp_path / "s")
    monkeypatch.setattr(imagemodels, "loras_dir", lambda: tmp_path)
    (tmp_path / "subject-cat.safetensors").write_bytes(b"x")
    subjects._save({"id": "cat", "name": "cat", "status": "done",
                    "lora": {"id": "l1", "file": "subject-cat.safetensors", "trigger": "osjcat", "weight": 0.9}})
    assert [h["id"] for h in subjects.matching("a cat on a sofa", {"arch": "sdxl"})] == ["l1"]
    assert subjects.matching("a cat on a sofa", {"arch": "sd15"}) == []
    assert [s["id"] for s in subjects.missing("a cat", {"arch": "sd15"})] == ["cat"]
    (tmp_path / "subject-cat-sd15.safetensors").write_bytes(b"x")
    s = subjects.load("cat")
    s["loras"] = {"sd15": {"id": "l2", "file": "subject-cat-sd15.safetensors", "trigger": "osjcat", "weight": 0.9}}
    subjects._save(s)
    assert [h["id"] for h in subjects.matching("cats", {"arch": "sd15"})] == ["l2"]
    assert subjects.missing("a cat", {"arch": "sd15"}) == []
    subjects.set_weight("cat", 1.2)
    assert all(lo["weight"] == 1.2 for lo in subjects.loras(subjects.load("cat")).values())


def test_train_arch():
    assert subjects.train_arch({"arch": "sd15"}) == "sd15"
    assert subjects.train_arch({"arch": "flux"}) == "sdxl"


def test_base_model_sd15(tmp_path, monkeypatch):
    import pytest
    from oracle import imagemodels, taste_train
    monkeypatch.setattr(imagemodels, "models_dir", lambda: tmp_path)
    monkeypatch.setattr(imagemodels, "get", lambda x: {"id": "b", "arch": "sdxl", "file": "b.safetensors", "name": "B"})
    monkeypatch.setattr(imagemodels, "_load", lambda: {"models": {"r": {"id": "r", "arch": "sd15", "file": "r.safetensors",
                                                                       "name": "Real"}}})
    with pytest.raises(ValueError):
        taste_train.base_model(arch="sd15")
    (tmp_path / "r.safetensors").write_bytes(b"x")
    assert taste_train.base_model(arch="sd15")["id"] == "r"


def test_capacity_small_cards():
    from oracle.taste_train import capacity
    hw = lambda v, vram=0, ram=16, plat="win32": {"gpu": {"vendor": v, "vram_mb": vram}, "ram_gb": ram, "platform": plat}
    assert capacity("sdxl", hw("nvidia", 12000))["mode"] == "normal"
    assert capacity("sdxl", hw("nvidia", 8000))["mode"] == "low"
    c = capacity("sdxl", hw("nvidia", 6000))
    assert not c["ok"] and "SD 1.5" in c["reason"]
    assert capacity("sd15", hw("nvidia", 6000))["mode"] == "normal"
    assert capacity("sd15", hw("nvidia", 4000))["mode"] == "low"
    assert not capacity("sd15", hw("nvidia", 2000))["ok"]
    assert capacity("sd15", hw(None))["mode"] == "cpu"
    assert not capacity("sdxl", hw(None))["ok"]
    assert capacity("sd15", hw("amd", 8000))["mode"] == "cpu"
    assert capacity("sdxl", hw("amd", 8000, plat="linux"))["mode"] == "low"


def test_dedupe_near_copies(tmp_path, monkeypatch):
    from PIL import Image, ImageDraw
    monkeypatch.setattr(subjects, "root", lambda: tmp_path)
    d = tmp_path / "dog" / "pictures"; d.mkdir(parents=True)
    subjects._save({"id": "dog", "name": "dog", "status": "ready", "captions": {"web-1.jpg": "x"}})
    im = Image.new("RGB", (400, 300), "white"); ImageDraw.Draw(im).ellipse((50, 40, 300, 260), fill="brown")
    im.save(d / "mine-1.png"); im.resize((200, 150)).save(d / "web-1.jpg", quality=70)
    other = Image.new("RGB", (400, 300), "white"); ImageDraw.Draw(other).rectangle((0, 0, 120, 300), fill="blue")
    other.save(d / "web-2.jpg")
    assert subjects.dedupe("dog") == 1
    assert sorted(f.name for f in subjects.pictures("dog")) == ["mine-1.png", "web-2.jpg"]
    assert "web-1.jpg" not in subjects.load("dog")["captions"]
    try:
        subjects.add_pictures("dog", [d / "mine-1.png"])
        assert False
    except ValueError as e:
        assert "already" in str(e)


def test_own_batch_skips_web(tmp_path, monkeypatch):
    from PIL import Image
    from oracle import refpaint, search
    monkeypatch.setattr(subjects, "root", lambda: tmp_path)
    d = tmp_path / "fox" / "pictures"; d.mkdir(parents=True)
    for i in range(subjects.MIN):
        Image.new("RGB", (64, 64), (i * 20, 0, 0)).save(d / f"mine-{i}.png")
    subjects._save({"id": "fox", "name": "fox", "status": "ready"})
    called = []
    monkeypatch.setattr(search, "enabled", lambda: True)
    monkeypatch.setattr(refpaint, "fetch_pictures", lambda *a: called.append(1) or [])
    monkeypatch.setattr(subjects, "dedupe", lambda sid: 0)
    subjects._run("fox", None, True)  # fails later (no trainer here); the web step is what matters
    assert not called
