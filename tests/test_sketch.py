from pathlib import Path

from oracle import sketch

SHEET = "\n".join(f"{k}: detail for {k}" for k in sketch.FEATURES).replace("age: detail for age", "age: 35-45")


class FakeLLM:
    auto_setup = False

    def __init__(self, scores):
        self.scores, self.calls = list(scores), []

    def generate(self, ask, system="", model=None, images=None, temperature=0.2, **k):
        self.calls.append(system)
        if system == sketch.STUDY:
            return SHEET
        if system == sketch.COMPOSE:
            return "PROMPT: portrait of a man, wide nose\nNEGATIVE: narrow nose"
        s = self.scores.pop(0)
        return f"SCORE: {s}\nOFF: nose: too narrow -> wider; eyes: too close -> wider apart\nPROMPT: fixed {s}\nNEGATIVE: n{s}"


def _img(p: Path, color):
    from PIL import Image
    Image.new("RGB", (300, 400), color).save(p)
    return p


def test_sheet_parsing_keeps_only_known_features():
    s = sketch.parse_sheet("**Eyes**: almond, wide set\nnose: long\nrandom: x\n- jaw_chin: square")
    assert s == {"eyes": "almond, wide set", "nose": "long", "jaw_chin": "square"}


def test_witness_rounds_keep_the_best_draft(tmp_path, monkeypatch):
    monkeypatch.setattr(sketch, "face_crop", lambda p, prog=None: p)
    monkeypatch.setattr("oracle.attachments.vision_image", lambda p: str(p))
    src = _img(tmp_path / "src.png", "white")
    n = iter(range(10))
    paint = lambda pr, ng: str(_img(tmp_path / f"d{next(n)}.png", "gray"))
    r = sketch.run(src, FakeLLM([6, 8, 7]), rounds=3, paint=paint)
    assert r["score"] == 8 and r["prompt"] == "fixed 6"  # draft 2 was painted from round 1's correction
    assert len(r["drafts"]) == 3 and r["best"].endswith("d1.png")
    assert "nose: too narrow -> wider" in r["off"]


def test_without_painting_the_composed_prompt_is_returned(tmp_path, monkeypatch):
    monkeypatch.setattr(sketch, "face_crop", lambda p, prog=None: p)
    monkeypatch.setattr("oracle.attachments.vision_image", lambda p: str(p))
    r = sketch.run(_img(tmp_path / "s.png", "white"), FakeLLM([]), rounds=0)
    assert r["prompt"] == "portrait of a man, wide nose" and r["drafts"] == [] and r["sheet"]["age"] == "35-45"


def test_page_links_find_the_main_picture():
    html = '<html><meta property="og:image" content="/img/face.jpg?x=1&amp;y=2"></html>'
    assert sketch.page_image(html, "https://example.org/p/1") == "https://example.org/img/face.jpg?x=1&y=2"
    assert sketch.find_url("/sketch https://e.org/a.jpg, older") == "https://e.org/a.jpg"
