import pytest
from pathlib import Path

from oracle import sketch

SHEET = "\n".join(f"{k}: detail for {k}" for k in sketch.FEATURES).replace("age: detail for age", "age: 35-45")


class FakeLLM:
    auto_setup = False

    def __init__(self, scores):
        self.scores, self.calls = list(scores), []

    def generate(self, ask, system="", model=None, images=None, temperature=0.2, **k):
        self.calls.append(system)
        self.asks = getattr(self, 'asks', []) + [ask]
        if system == sketch.STUDY:
            return SHEET
        if system == sketch.COMPOSE_FULL:
            return "PROMPT: full forensic portrait of a man\nNEGATIVE: wrong face"
        if system.startswith(sketch.REGION[:40]):
            return "shape: almond, about one eye-width apart\ntilt: not visible\ndistinctive: heavy lids"
        if system == sketch.AUDIT:
            return "eyes.shape: almond, hooded\nextra.mole: small mole left of the nose"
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


def _setup(monkeypatch):
    monkeypatch.setattr(sketch, "face_crop", lambda p, prog=None: p)
    monkeypatch.setattr("oracle.attachments.vision_image", lambda p: str(p))


def test_witness_rounds_keep_the_best_draft(tmp_path, monkeypatch):
    _setup(monkeypatch)
    src = _img(tmp_path / "src.png", "white")
    n = iter(range(10))
    paint = lambda pr, ng, seed: str(_img(tmp_path / f"d{next(n)}.png", "gray"))
    r = sketch.run(src, FakeLLM([6, 8, 7]), rounds=3, paint=paint, match=None)
    assert r["score"] == 8 and r["prompt"] == "fixed 6"  # draft 2 was painted from round 1's correction
    assert len(r["drafts"]) == 3 and r["best"].endswith("d1.png") and r["scorer"] == "vision"
    assert "nose: too narrow -> wider" in r["off"]


def test_every_round_uses_the_same_seeds_and_face_match_picks_the_draft(tmp_path, monkeypatch):
    _setup(monkeypatch)
    seeds, n = [], iter(range(20))

    def paint(pr, ng, seed):
        seeds.append(seed)
        return str(_img(tmp_path / f"d{next(n)}.png", "gray"))
    face = iter([[3.0, 5.5], [7.5, 4.0]])
    llm = FakeLLM([2, 2])
    r = sketch.run(_img(tmp_path / "s.png", "white"), llm, rounds=2, per_round=2, paint=paint,
                   match=lambda ref, shots, prog=None: next(face))
    assert seeds[:2] == seeds[2:] and seeds[1] == seeds[0] + 1  # same two seeds each round
    assert r["scorer"] == "face" and r["score"] == 7.5 and r["best"].endswith("d2.png") and r["seed"] == seeds[0]
    assert [d["score"] for d in r["drafts"]] == [3.0, 5.5, 7.5, 4.0]
    assert "nose (wrong 1 times)" in llm.asks[-1]  # a repeated miss is flagged so it gets a heavier weight


def test_prompts_are_trimmed_and_unweighted_where_needed():
    p = "a man, " + ", ".join(f"feature number {i}" for i in range(40))
    assert len(sketch.tighten(p, 20).split()) <= 20 and sketch.tighten(p, 20).startswith("a man, feature number 0")
    assert sketch.unweight("(wide flat nose:1.3), (blue eyes: 1.15), smile") == "wide flat nose, blue eyes, smile"


def test_face_similarity_maps_to_a_score():
    assert sketch.sim_to_score(None) is None
    assert sketch.sim_to_score(0.8) == 10 and sketch.sim_to_score(-0.1) == 0
    assert 5.5 < sketch.sim_to_score(sketch.SAME_PERSON) < 6.5


def test_the_most_photoreal_installed_model_paints_the_drafts():
    L = lambda ms, d="sdxl-lightning": {"default": d, "models": [dict(m, installed=True) for m in ms]}
    base = {"id": "sdxl-lightning", "arch": "sdxl", "preset": "lightning", "builtin": True}
    anime = {"id": "waifu", "name": "Waifu XL", "arch": "sdxl", "preset": "illustrious"}
    real = {"id": "jugg", "name": "Juggernaut XL", "arch": "sdxl", "preset": "sdxl"}
    assert sketch.pick_model(L([base, anime], "waifu"))["id"] == "sdxl-lightning"
    assert sketch.pick_model(L([base, anime, real], "waifu"))["id"] == "jugg"
    assert sketch.pick_model(L([base, real, {"id": "flux-dev", "arch": "flux"}]))["id"] == "flux-dev"


def test_without_painting_the_composed_prompt_is_returned(tmp_path, monkeypatch):
    monkeypatch.setattr(sketch, "face_crop", lambda p, prog=None: p)
    monkeypatch.setattr("oracle.attachments.vision_image", lambda p: str(p))
    r = sketch.run(_img(tmp_path / "s.png", "white"), FakeLLM([]), rounds=0, match=None)
    assert r["prompt"] == "portrait of a man, wide nose" and r["drafts"] == [] and r["sheet"]["age"] == "35-45"


def test_page_links_find_the_main_picture():
    html = '<html><meta property="og:image" content="/img/face.jpg?x=1&amp;y=2"></html>'
    assert sketch.page_image(html, "https://example.org/p/1") == "https://example.org/img/face.jpg?x=1&y=2"
    assert sketch.find_url("/sketch https://e.org/a.jpg, older") == "https://e.org/a.jpg"


def test_forensic_dossier(tmp_path, monkeypatch):
    monkeypatch.setattr(sketch, "proportions", lambda f, p=None: ["eyes set wide apart"])
    r = sketch.run(_img(tmp_path / "s.png", "white"), FakeLLM([]), rounds=0, match=None)
    s = r["sheet"]
    assert len(s) > len(sketch.FEATURES) + len(sketch.REGIONS)
    assert s["nose.shape"].startswith("almond") and "nose.tilt" not in s
    assert s["eyes.shape"] == "almond, hooded" and "mole" in s["extra.mole"]
    assert s["measured.1"] == "eyes set wide apart"
    assert r["full_prompt"].startswith("full forensic")


def test_measure():
    # wide mouth, straight on
    m = sketch.measure([0, 0, 200, 240, 50, 100, 150, 100, 100, 140, 40, 180, 160, 180])
    assert "facing the camera straight on" in m
    assert any(x.startswith("wide mouth") for x in m)
    assert sketch.measure(None) == [] and sketch.measure([1, 2]) == []


def test_boost_keeps_closest_face(tmp_path):
    face = _img(tmp_path / "f.png", "white")
    calls = []

    def paint_ref(p, n, seed, st):
        calls.append((p, seed, st))
        return str(_img(tmp_path / f"b{len(calls)}.png", "gray"))
    r = sketch.boost(face, "a man, wide nose", "narrow nose", paint_ref, 100, tries=4,
                     match=lambda f, d, p=None: [4.0, 8.5, 6.0, 7.0][:len(d)])
    assert [c[1] for c in calls] == [100, 100, 100, 101] and [c[2] for c in calls][:3] == [0.55, 0.7, 0.85]
    assert all(c[0] == "a man, wide nose" for c in calls)
    assert r["score"] == 8.5 and r["strength"] == 0.7 and r["best"].endswith("b2.png")


def test_sketch_boost_uses_sketch_prompt_and_face(tmp_path, monkeypatch):
    from oracle import core, imagegen, refpaint, imagemodels
    monkeypatch.setattr(imagegen, "images_dir", lambda: tmp_path)
    _img(tmp_path / "src.face.jpg", "white")
    monkeypatch.setattr(imagemodels, "listing", lambda: {"models": [{"id": "sdxl-lightning", "arch": "sdxl",
                                                                       "preset": "lightning", "installed": True}]})
    seen = {}

    def gen(p, n, refs, width=0, height=0, seed=None, model_id=None, strength=0, progress=None, face=False):
        seen.update(p=p, refs=refs, seed=seed, face=face)
        return {"path": str(_img(tmp_path / f"o{seed}{strength}.png", "gray"))}
    monkeypatch.setattr(refpaint, "generate", gen)
    monkeypatch.setattr(sketch, "likeness", lambda f, d, p=None: [7.0] * len(d))
    o = core.Oracle.__new__(core.Oracle)
    o._effort = "instant"
    hist = [{"meta": {"prompt": "a man, wide nose", "negative": "x", "sketch": {"seed": 42, "face": "src.face.jpg",
                                                                                "model": "sdxl-lightning", "score": 4, "scorer": "face"}}}]
    a = o._sketch_boost(hist, None)
    assert seen["p"] == "a man, wide nose" and seen["refs"][0].endswith("src.face.jpg") and seen["face"] and seen["seed"] == 42
    assert a.meta["images"] and "7/10" in a.answer and "up from 4/10" in a.answer


def test_sketch_boost_flux_uses_draft_and_face(tmp_path, monkeypatch):
    from oracle import core, imagegen, imageedit
    monkeypatch.setattr(imagegen, "images_dir", lambda: tmp_path)
    _img(tmp_path / "src.face.jpg", "white")
    _img(tmp_path / "draft.png", "gray")
    seen = {}

    def comp(images, instruction, w=832, h=1024, seed=None, guidance=None, progress=None, **k):
        seen.update(images=images, instruction=instruction, seed=seed, guidance=guidance, size=(w, h))
        return {"path": str(_img(tmp_path / f"k{seed}{guidance}.png", "black"))}
    monkeypatch.setattr(imageedit, "multi_ref", comp)
    monkeypatch.setattr(sketch, "likeness", lambda f, d, p=None: [8.0] * len(d))
    o = core.Oracle.__new__(core.Oracle)
    o._effort = "instant"
    hist = [{"meta": {"prompt": "a man", "images": [{"file": "draft.png"}],
                      "sketch": {"seed": 7, "face": "src.face.jpg", "model": "flux-dev", "score": 5, "scorer": "face",
                                 "full_prompt": "a man with a (wide nose:1.3)"}}}]
    a = o._sketch_boost(hist, None)
    assert seen["images"][0].endswith("draft.png") and seen["images"][1].endswith("src.face.jpg")
    assert "wide nose" in seen["instruction"] and ":1.3" not in seen["instruction"] and seen["seed"] == 7
    assert "Kontext" in a.answer and "8/10" in a.answer and seen["size"] == (832, 1024)


def test_boost_discards_copies(tmp_path):
    face, draft = _img(tmp_path / "f.png", "white"), _img(tmp_path / "d.png", "gray")
    with pytest.raises(RuntimeError, match="copies"):
        sketch.boost(face, "p", "", lambda *a: str(_img(tmp_path / "c.png", "gray")), 1, tries=2,
                     match=None, copies=[face, draft])


def test_pick_model_designs_for_long_prompts():
    real = {"id": "jugg", "name": "Juggernaut XL", "arch": "sdxl", "preset": "sdxl", "installed": True}
    flux = {"id": "flux-dev", "arch": "flux", "installed": False}
    qwen = {"id": "qwen-image", "arch": "qwen", "installed": True}
    L = lambda ms: {"models": ms, "default": "jugg"}
    assert sketch.pick_model(L([real, flux]))["id"] == "flux-dev"          # downloads rather than cut the prompt
    assert sketch.pick_model(L([real, flux, qwen]))["id"] == "qwen-image"  # installed long-prompt model first
    assert sketch.long_prompt(qwen) and not sketch.long_prompt(real)


def test_history_keeps_sketch_for_boost():
    from oracle.server import clean_history
    h = clean_history([{"question": "/sketch", "answer": "x", "meta": {"kind": "prompt", "sketch": {"face": "f.png", "seed": 3}}}])
    assert h[0]["meta"]["sketch"]["face"] == "f.png"


def test_adult_guard_ignores_safety_wording(monkeypatch):
    from oracle import adult
    monkeypatch.setattr(adult, "enabled", lambda: True)
    adult.check("adult woman with large breasts, topless, not a minor, no childlike or teenage features")
    for bad in ("a teen girl topless", "not a minor but a teen"):
        with pytest.raises(adult.Refused):
            adult.check(bad)


def test_adult_guard_allows_stated_adult_teen_ages(monkeypatch):
    from oracle import adult
    monkeypatch.setattr(adult, "enabled", lambda: True)
    adult.check("19 year old teen, topless")
    adult.check("an 18yo teenager in lingerie")
    for bad in ("a teen topless", "18 year old teen with her 15 year old sister"):
        with pytest.raises(adult.Refused):
            adult.check(bad)
