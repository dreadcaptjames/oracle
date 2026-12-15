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
