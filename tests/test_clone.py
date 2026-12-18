from pathlib import Path

from oracle import imageedit, imagegen, qwenedit
from oracle.solvers.image import CloneSolver


def test_instruction_locks_details():
    t = CloneSolver.instruction("having a coffee", {"subject": "armoured soldier", "details": ["yellow cape", "visor"],
                                                    "style": "game render"})
    assert "exact same armoured soldier" in t and "yellow cape; visor" in t and "having a coffee" in t


def test_clone_runs_with_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(imagegen, "images_dir", lambda: tmp_path / "img")
    (tmp_path / "img").mkdir()
    src = tmp_path / "up.png"; src.write_bytes(b"x")
    out = tmp_path / "img" / "oracle-x.png"; out.write_bytes(b"y")
    seen = {}
    monkeypatch.setattr(qwenedit, "usable", lambda: True)

    def remix(images, prompt, fmt, seed=None, progress=None):
        seen["images"], seen["prompt"] = images, prompt
        return {"path": str(out), "seed": 1, "seconds": 1.0,
                "settings": {"mode": "remix", "prompt": prompt, "width": 1024, "height": 1024, "seed": 1, "model": "Q"}}
    monkeypatch.setattr(qwenedit, "remix", remix)
    a = CloneSolver(None).solve("having a coffee", str(src))
    assert Path(seen["images"][0]).parent == tmp_path / "img"  # the original is kept beside the pictures
    assert a.meta["edit"]["mode"] == "clone" and a.meta["edit"]["clone_source"].startswith("oracle-clone-source-")


def test_clone_checks_details(tmp_path, monkeypatch):
    monkeypatch.setattr(imagegen, "images_dir", lambda: tmp_path)
    src = tmp_path / "up.png"; src.write_bytes(b"x")
    out = tmp_path / "oracle-x.png"; out.write_bytes(b"y")
    monkeypatch.setattr(qwenedit, "usable", lambda: True)
    monkeypatch.setattr(qwenedit, "remix", lambda *a, **k: {"path": str(out), "seed": 1, "seconds": 1.0,
        "settings": {"mode": "remix", "prompt": "p", "width": 8, "height": 8, "seed": 1, "model": "Q"}})
    monkeypatch.setattr(CloneSolver, "study", lambda self, i, s: {"subject": "soldier", "details": ["red visor"]})
    from oracle.solvers import vision
    monkeypatch.setattr(vision.VisionSolver, "describe", lambda self, *a, **k: '{"missing": []}')

    class L:
        def available(self): return True
    a = CloneSolver(L()).solve("in a forest", str(src))
    assert a.meta["edit"]["mode"] == "clone"
