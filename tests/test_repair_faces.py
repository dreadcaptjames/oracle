from pathlib import Path
from PIL import Image
from oracle import enhance, imageedit, imagegen


def test_repair_faces_blends_fixed_face(tmp_path, monkeypatch):
    monkeypatch.setattr(imagegen, "images_dir", lambda: tmp_path)
    src = tmp_path / "oracle-edit.png"
    Image.new("RGB", (400, 400), (0, 0, 255)).save(src)
    monkeypatch.setattr(enhance, "find_faces", lambda p, progress=None: [{"x": 150, "y": 150, "w": 100, "h": 100}])
    seen = {}

    def edit(image, instruction, progress=None, size=None, retry=True):
        seen["ins"], seen["retry"] = instruction, retry
        out = tmp_path / "fixed.png"
        Image.new("RGB", (1024, 1024), (255, 0, 0)).save(out)
        return {"path": str(out)}
    monkeypatch.setattr(imageedit, "edit", edit)
    r = enhance.repair_faces(src)
    im = Image.open(r["path"])
    assert r["faces"] == 1 and "Repair" in seen["ins"] and seen["retry"] is False
    assert im.getpixel((200, 200))[0] > 200 and im.getpixel((5, 5)) == (0, 0, 255)
    assert Path(src).exists()
