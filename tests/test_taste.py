import json
import threading
import time
import urllib.request

import pytest

from oracle import attachments, graphics, imagegen, setup, taste


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(imagegen, "gpu", lambda: {"vendor": "nvidia", "name": "RTX Test", "vram_mb": 12000})
    monkeypatch.setattr(taste, "ram_gb", lambda: 32.0)
    return tmp_path


def picture(path, subject="left", colours=((200, 30, 30), (20, 20, 30))):
    """A test 'thumbnail': dark background, a busy red subject on one side."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (640, 360), colours[1])
    d = ImageDraw.Draw(im)
    x0 = 30 if subject == "left" else 400
    for i in range(0, 200, 8):  # stripes: lots of detail
        d.rectangle([x0 + i, 60, x0 + i + 4, 300], fill=colours[0])
    im.save(path)
    return path


def test_tiers_follow_the_hardware():
    L = taste.limits
    assert L({"vendor": None}, 8, "linux") == {"max": "lite", "recommended": "lite", "notes": L({"vendor": None}, 8, "linux")["notes"]}
    assert L({"vendor": None}, 32, "win32")["max"] == "standard"
    assert L({"vendor": "nvidia", "vram_mb": 4000}, 16, "win32")["max"] == "lite"
    assert L({"vendor": "nvidia", "vram_mb": 8000}, 16, "win32")["max"] == "standard"
    big = L({"vendor": "nvidia", "vram_mb": 24000}, 64, "win32")
    assert big["max"] == "full" and big["recommended"] == "standard"
    assert L({"vendor": "amd", "vram_mb": 16000}, 32, "linux")["max"] == "full"
    win_amd = L({"vendor": "amd", "vram_mb": 16000}, 32, "win32")
    assert win_amd["max"] == "standard" and any("Windows" in n for n in win_amd["notes"])
    assert L({"vendor": "apple"}, 16, "darwin")["max"] == "standard"


def test_off_by_default_and_tier_limits(home, monkeypatch):
    assert taste.settings()["tier"] == "off" and not taste.enabled()
    taste.set_tier("full")
    monkeypatch.setattr(imagegen, "gpu", lambda: {"vendor": None, "name": "CPU only"})
    monkeypatch.setattr(taste, "ram_gb", lambda: 8.0)
    with pytest.raises(ValueError):
        taste.set_tier("standard")
    taste.set_tier("lite")
    assert taste.settings()["tier"] == "lite"


def test_pixels_measure_palette_and_layout(tmp_path):
    px = taste.pixels(picture(tmp_path / "a.png", "left"))
    assert px["subject_x"] == "left" and px["calm_side"] == "right" and px["shape"] == "wide"
    hexes = [c["hex"] for c in px["palette"]]
    assert any(taste._dist(h, "#c81e1e") < 40 for h in hexes)
    assert taste.pixels(picture(tmp_path / "b.png", "right"))["subject_x"] == "right"


def test_lite_profile_learns_and_steers(home):
    taste.set_tier("lite")
    p = taste.create("Red gaming")
    assert taste.settings()["active"] == p["id"]  # the first style is used straight away
    for i in range(3):
        taste.add_example(p["id"], picture(home / f"ex{i}.png", "left"))
    taste.analyse(p["id"])
    p = taste.load(p["id"])
    s = p["summary"]
    assert s["examples"] == 3 and s["subject_x"] == "left" and s["brightness"] == "dark"
    assert taste._dist(s["accent"], "#c81e1e") < 48
    assert "keywords" not in s  # Lite: no vision model
    assert "palette" in s["text"] and "left" in s["text"]
    assert taste.for_request("a thumbnail about space")["id"] == p["id"]
    assert taste.for_request("a thumbnail about space, no style") is None
    b = taste.brief(p, "graphic")
    assert "Red gaming" in b and s["accent"] in b
    taste.set_notes(p["id"], "always yellow text")
    assert "always yellow text" in taste.brief(taste.load(p["id"]))
    taste.set_tier("off")
    assert taste.for_request("a thumbnail about space") is None


def test_named_style_beats_the_active_one(home):
    taste.set_tier("lite")
    a, b = taste.create("Red gaming"), taste.create("Neon posters")
    for p in (a, b):
        taste.add_example(p["id"], picture(home / f"{p['id']}.png"))
        taste.analyse(p["id"])
    assert taste.for_request("a cover in my neon posters style")["id"] == b["id"]
    assert taste.for_request("a cover")["id"] == a["id"]
    taste.delete(a["id"])
    assert taste.settings()["active"] == b["id"]


def test_standard_tier_reads_examples_with_the_vision_model(home, monkeypatch):
    monkeypatch.setattr(setup, "ensure_llm", lambda *a, **k: True)
    seen = []

    class LLM:
        auto_setup = False

        def generate(self, prompt, system="", model=None, images=None, **k):
            seen.append((model, images))
            return json.dumps({"kind": "thumbnail", "mood": "intense, gritty", "lighting": "hard rim light",
                               "composition": "soldier left, title right", "colour": "red and black",
                               "typography": {"present": True, "words": 2, "style": "heavy stencil", "case": "upper",
                                              "treatment": "thick black outline", "size": "huge", "position": "right"},
                               "effects": ["smoke", "sparks"], "keywords": ["gritty", "military", "cinematic"]})
    taste.set_tier("standard")
    p = taste.create("War")
    taste.add_example(p["id"], picture(home / "w.png"))
    taste.analyse(p["id"], LLM())
    s = taste.load(p["id"])["summary"]
    assert seen and seen[0][1]
    assert s["kind"] == "thumbnail" and s["typography"]["style"] == "heavy stencil" and "gritty" in s["keywords"]
    assert "heavy stencil" in s["text"] and "smoke" in s["text"]
    assert "gritty" in taste.prompt_words(taste.load(p["id"]))


def test_vision_failure_keeps_the_pixels(home):
    class Broken:
        def generate(self, *a, **k):
            raise RuntimeError("model missing")
    taste.set_tier("standard")
    p = taste.create("X")
    taste.add_example(p["id"], picture(home / "x.png"))
    taste.analyse(p["id"], None)
    e = taste.load(p["id"])["examples"][0]
    assert e["status"] == "done" and e["pixels"] and e["error"]
    assert taste.load(p["id"])["summary"]["examples"] == 1


def test_graphic_plan_uses_the_style_without_a_model(home):
    taste.set_tier("lite")
    p = taste.create("Red gaming")
    taste.add_example(p["id"], picture(home / "a.png"))
    taste.analyse(p["id"])
    spec = graphics.plan("make a youtube thumbnail about cooking pasta")
    assert spec["style_profile"] == "Red gaming"
    assert spec["theme"]["accent"] == taste.load(p["id"])["summary"]["accent"]
    assert "contrast" in spec["image_prompt"]
    plain = graphics.plan("make a youtube thumbnail about cooking pasta, no style")
    assert "style_profile" not in plain


def test_graphic_plan_gives_the_brief_to_the_model(home):
    taste.set_tier("lite")
    p = taste.create("Red gaming")
    taste.add_example(p["id"], picture(home / "a.png"))
    taste.analyse(p["id"])
    prompts = []

    class LLM:
        def available(self):
            return True

        def generate(self, prompt, system="", **k):
            prompts.append(prompt)
            return json.dumps({"headline": "PASTA", "image_prompt": "a bowl of pasta"})
    graphics.plan("make a poster about pasta", LLM())
    assert "Red gaming" in prompts[0]


def test_image_prompt_follows_the_style(home):
    from oracle.solvers.image import ImageSolver
    taste.set_tier("lite")
    p = taste.create("Moody")
    taste.add_example(p["id"], picture(home / "a.png"))
    taste.analyse(p["id"])
    st = ImageSolver(None).plan("a lighthouse at night")
    assert st["style_profile"] == "Moody" and "contrast" in st["prompt"]
    assert ImageSolver(None).plan("a lighthouse at night, no style")["style_profile"] == ""


def test_server_flow(home, monkeypatch):
    from http.server import ThreadingHTTPServer
    from oracle import server
    from oracle.core import Oracle
    monkeypatch.setattr(attachments, "uploads_dir", lambda: (home / "up").mkdir(exist_ok=True) or home / "up")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(Oracle(use_llm=False, web=False)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def post(path, body, headers=None, raw=False):
        h = {"Content-Type": "application/json"} if not raw else {}
        h.update(headers or {})
        req = urllib.request.Request(base + path, data=body if raw else json.dumps(body).encode(), headers=h)
        try:
            return json.loads(urllib.request.urlopen(req).read())
        except urllib.error.HTTPError as e:
            return {"status": e.code, **json.loads(e.read())}
    try:
        st = json.loads(urllib.request.urlopen(base + "/api/taste").read())
        assert st["settings"]["tier"] == "off" and len(st["tiers"]) == 4
        assert post("/api/taste", {"action": "create", "name": "Mine"})["profiles"][0]["name"] == "Mine"
        pid = taste.profiles()[0]["id"]
        assert "turn the taste engine on" in post("/api/taste", {"action": "add", "id": pid, "uploads": []})["error"]
        post("/api/taste", {"action": "tier", "tier": "lite"})
        up = post("/api/upload", picture(home / "a.png").read_bytes(), {"X-Filename": "a.png"}, raw=True)
        post("/api/taste", {"action": "add", "id": pid, "uploads": [up["id"]]})
        for _ in range(50):
            p = taste.load(pid)
            if p["summary"]:
                break
            time.sleep(0.1)
        assert p["summary"]["examples"] == 1
        img = urllib.request.urlopen(f"{base}/api/taste/img/{pid}/{p['examples'][0]['file']}").read()
        assert img[:4] == b"\x89PNG"
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{base}/api/taste/img/{pid}/..%2Fprofile.json")
        r = post("/api/taste", {"action": "remove", "id": pid, "example": p["examples"][0]["id"]})
        assert r["profiles"][0]["examples"] == []
        assert post("/api/taste", {"action": "nope"})["status"] == 400
    finally:
        srv.shutdown()
