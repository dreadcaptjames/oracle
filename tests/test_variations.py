"""Variations (the picture's "2 variations" button) are painted and finished like the first picture."""
from oracle import enhance, imagegen, refpaint, server, setup
from oracle.solvers.image import ImageSolver


def _fake(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(imagegen, "images_dir", lambda: tmp_path / "img")
    (tmp_path / "img").mkdir()
    made = []

    def gen(prompt, negative, w, h, **k):
        p = tmp_path / "img" / f"v{len(made)}.png"
        p.write_bytes(b"png")
        made.append(k)
        return {"path": str(p), "seed": 10 + len(made), "seconds": 1,
                "settings": {"model": "m", "loras": [], "width": w, "height": h}}
    monkeypatch.setattr(imagegen, "generate", gen)
    monkeypatch.setattr(refpaint, "generate", lambda *a, **k: gen(*a[:2], a[3], a[4], **k))
    fixed = []

    def fix(path, prompt, negative, settings, progress=None, **k):
        fixed.append(path)
        out = path.replace(".png", "-ff.png")
        open(out, "wb").write(b"png")
        return {"path": out, "faces": 1}
    monkeypatch.setattr(enhance, "fix_faces", fix)
    return made, fixed


def test_variation_fixes_faces_and_keeps_face_references(tmp_path, monkeypatch):
    made, fixed = _fake(tmp_path, monkeypatch)
    face = tmp_path / "collections" / "Sarah" / "a.jpg"
    face.parent.mkdir(parents=True)
    face.write_bytes(b"jpg")
    outside = tmp_path.parent / "elsewhere.jpg"
    outside.write_bytes(b"jpg")
    body = {"prompt": "Sarah at a gala", "negative": "blurry", "width": 832, "height": 1216,
            "settings": {"model_id": "m", "steps": 20, "cfg": 5, "sampler": "euler", "loras": [], "seed": 5,
                         "fix_faces": True, "upscale": 0, "refs": [str(face), str(outside)], "ref_face": True,
                         "style_id": "x"}}
    st = server.vary_settings(body)
    assert st["refs"] == [str(face.resolve())] and st["seed"] is None and st["batch"] == 1 and "style_id" not in st
    a = ImageSolver(None).paint(st)
    img = a.meta["images"][0]
    assert fixed and img["file"].endswith("-ff.png") and img["faces"] == 1


def test_variation_follows_the_fix_faces_setting(tmp_path, monkeypatch):
    made, fixed = _fake(tmp_path, monkeypatch)
    st = server.vary_settings({"prompt": "a lighthouse", "settings": {"fix_faces": False}})
    ImageSolver(None).paint(st)
    assert made and not fixed
