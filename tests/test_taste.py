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
    assert L({"vendor": "nvidia", "vram_mb": 6000}, 16, "win32")["max"] == "standard"
    assert L({"vendor": "nvidia", "vram_mb": 8000}, 16, "win32")["max"] == "full"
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


def styled(home, name="Red gaming", n=2):
    taste.set_tier("lite")
    p = taste.create(name)
    for i in range(n):
        taste.add_example(p["id"], picture(home / f"{name}{i}.png", "left"))
    taste.analyse(p["id"])
    return taste.load(p["id"])


def test_feedback_tunes_the_style_and_learns_what_to_avoid(home):
    p = styled(home)
    from PIL import Image
    bright = home / "bright.png"
    Image.new("RGB", (640, 360), (250, 250, 240)).save(bright)
    taste.feedback(p["id"], bright, -1, "rate")
    s = taste.load(p["id"])["summary"]
    assert s["disliked"] == 1 and "too bright" in s["avoid"] and "avoid: too bright" in s["text"]
    assert "too bright" in taste.negative_words(taste.load(p["id"]))
    liked = picture(home / "liked.png", "left", ((30, 200, 40), (10, 10, 10)))
    taste.feedback(p["id"], liked, 1, "pick")
    s = taste.load(p["id"])["summary"]
    assert s["liked"] == 1 and any(taste._dist(c, "#1ec828") < 60 for c in s["palette"])  # the liked green joins
    taste.feedback(p["id"], bright, 0, "rate")  # cleared
    assert taste.load(p["id"])["summary"]["disliked"] == 0


def test_downloads_count_only_with_auto_learn_and_never_beat_a_rating(home):
    p = styled(home)
    pic = picture(home / "r.png", "right")
    taste.set_auto(p["id"], False)
    taste.feedback(p["id"], pic, 1, "download")
    assert taste.load(p["id"])["feedback"] == []
    taste.set_auto(p["id"], True)
    taste.feedback(p["id"], pic, -1, "rate")
    taste.feedback(p["id"], pic, 1, "download")
    assert taste.load(p["id"])["feedback"][0]["vote"] == -1


def test_undo_restores_examples_notes_and_feedback(home):
    p = styled(home, n=3)
    taste.set_notes(p["id"], "yellow text")
    taste.remove_example(p["id"], p["examples"][0]["id"])
    assert len(taste.load(p["id"])["examples"]) == 2
    taste.undo(p["id"])
    q = taste.load(p["id"])
    assert len(q["examples"]) == 3 and taste.example_path(p["id"], q["examples"][0]["file"])  # the file came back
    taste.undo(p["id"])
    assert taste.load(p["id"])["notes"] == ""
    h = taste.history(p["id"])
    assert len(h) == 1 and "added" in h[0]["label"] and "more" in h[0]["label"]  # three adds made one step
    taste.undo(p["id"])
    assert taste.load(p["id"])["examples"] == []
    with pytest.raises(ValueError):
        taste.undo(p["id"])


def test_critic_scores_and_names_fixes(home):
    p = styled(home)
    good = picture(home / "good.png", "left")
    v = taste.score(p, good)
    assert v["score"] >= taste.PASS and not v["issues"]
    from PIL import Image
    bad = home / "bad.png"
    Image.new("RGB", (640, 360), (240, 240, 250)).save(bad)
    v = taste.score(p, bad)
    assert v["score"] < taste.PASS and "darker" in v["fixes"] and any("palette" in f for f in v["fixes"])


def test_image_solver_variants_and_critic_retry(home, monkeypatch):
    from oracle.solvers.image import ImageSolver
    from PIL import Image
    p = styled(home)
    taste.set_options(variants=2)
    calls = []

    def fake_generate(prompt, negative, w, h, seed=None, progress=None, **k):
        calls.append(prompt)
        out = imagegen.images_dir() / f"t{len(calls)}.png"
        if len(calls) <= 2:  # the first two miss the style (pale)
            Image.new("RGB", (640, 360), (235, 235, 245)).save(out)
        else:  # the critic's retry matches
            picture(out, "left")
        return {"path": str(out), "seed": len(calls), "seconds": 1,
                "settings": {"model": "m", "loras": [], "width": w, "height": h, "seed": len(calls)}}
    monkeypatch.setattr(imagegen, "images_dir", lambda: (home / "imgs").mkdir(exist_ok=True) or home / "imgs")
    monkeypatch.setattr(imagegen, "generate", fake_generate)
    monkeypatch.setattr(ImageSolver, "finish", staticmethod(lambda path, st, settings, say, trace: (path, {})))
    a = ImageSolver(None).solve("a lighthouse")
    assert len(calls) == 3 and "darker" in calls[2]
    imgs = a.meta["images"]
    assert len(imgs) == 3 and imgs[0]["file"] == "t3.png" and imgs[0]["style_score"] > imgs[1]["style_score"]
    assert a.meta["style"]["id"] == p["id"] and "painted again" in " ".join(a.reasoning)
    assert "too bright" not in a.meta["negative"]
    taste.set_options(critic=False, variants=1)
    calls.clear()
    a = ImageSolver(None).solve("a lighthouse")
    assert len(calls) == 1 and len(a.meta["images"]) == 1


def test_no_model_prompt_has_no_brief_text(home):
    from oracle.solvers.image import ImageSolver
    styled(home)
    st = ImageSolver(None).plan("a lighthouse at night")
    assert "Follow the user's" not in st["prompt"] and "lighthouse at night" in st["prompt"].split(",")[0]


SITE_CSS = """:root{--bg:#0b1020;--surface:#141a2e;--text:#e8ecf8;--primary:#7c5cff;--accent:#22d3a6}
body{font-family:'Inter',system-ui,sans-serif;background:var(--bg);color:var(--text)}
h1{font-family:"Space Grotesk",sans-serif}.card{border-radius:14px;box-shadow:0 4px 20px rgba(0,0,0,.3);background:#141a2e}
.btn{border-radius:14px;background:#7c5cff}.tag{border-radius:6px;color:rgba(34,211,166,1)}"""


@pytest.fixture
def site():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/s.css":
                body, ct = SITE_CSS.encode(), "text/css"
            else:
                body, ct = (b'<html><head><link rel="stylesheet" href="/s.css"><style>p{color:#e8ecf8}</style>'
                            b'</head><body><h1>Hi</h1></body></html>'), "text/html"
            self.send_response(200)
            self.send_header("Content-Type", ct)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/"
    srv.shutdown()


def test_css_tokens():
    t = taste.css_tokens(SITE_CSS)
    assert t["named"]["primary"] == "#7c5cff" and t["named"]["bg"] == "#0b1020"
    assert t["fonts"][:2] == ["Inter", "Space Grotesk"] and t["radius"] == 14 and t["shadows"] == 1
    assert "#141a2e" in t["colors"]


def test_website_becomes_a_design_system(home, site):
    taste.set_tier("lite")
    p = taste.create("Midnight UI", "web")
    assert taste.settings()["active_by_use"]["web"] == p["id"] and taste.settings()["active"] == ""
    taste.add_site(p["id"], site)
    taste.analyse(p["id"])
    p = taste.load(p["id"])
    e = p["examples"][0]
    assert e["status"] == "done" and e["file"] is None and e["css"]["named"]["primary"] == "#7c5cff"  # Lite: no screenshot
    t = p["summary"]["tokens"]
    assert t["background"] == "#0b1020" and t["primary"] == "#7c5cff" and t["surface"] == "#141a2e"
    assert t["text"] == "#e8ecf8" and t["accent"] == "#22d3a6" and t["fonts"][0] == "Inter" and t["radius"] == "14px"
    b = taste.brief(p, "web")
    assert "--primary: #7c5cff" in b and "WCAG" in b and "Inter" in b
    assert taste.for_request("a landing page", "web")["id"] == p["id"]
    assert taste.for_request("a landing page") is None  # not a picture style
    with pytest.raises(ValueError):
        taste.add_site(p["id"], "not a site")


def test_unreadable_text_colour_is_never_learned(home):
    p = {"use": "web", "examples": [{"css": {"named": {"bg": "#ffffff", "text": "#eeeeee"}, "colors": [], "fonts": [],
                                             "radius": None, "shadows": 0}}]}
    assert taste.web_tokens(p, {})["text"] == "#111111"


def test_standard_screenshots_websites(home, site, monkeypatch):
    from oracle import browse
    shots = []

    def fake_shot(url, out, progress=None):
        shots.append(url)
        picture(out, "left", ((124, 92, 255), (11, 16, 32)))
        return out
    monkeypatch.setattr(browse, "screenshot", fake_shot)
    monkeypatch.setattr(setup, "ensure_llm", lambda *a, **k: True)

    class LLM:
        auto_setup = False

        def generate(self, prompt, system="", model=None, images=None, **k):
            return json.dumps({"kind": "web", "mood": "calm", "keywords": ["minimal"], "typography": {"present": True},
                               "ui": {"fonts": "geometric sans", "corners": "rounded", "shadows": "subtle",
                                      "density": "airy", "patterns": ["full-bleed hero", "card grid"]}})
    taste.set_tier("standard")
    p = taste.create("Midnight UI", "web")
    taste.add_site(p["id"], site)
    taste.analyse(p["id"], LLM())
    p = taste.load(p["id"])
    assert shots == [site] and p["examples"][0]["file"] and p["examples"][0]["pixels"]
    t = p["summary"]["tokens"]
    assert t["patterns"] == ["full-bleed hero", "card grid"] and t["density"] == "airy" and t["primary"] == "#7c5cff"
    assert "card grid" in p["summary"]["text"]


def test_each_kind_of_work_has_its_own_style(home):
    taste.set_tier("lite")
    g = styled(home, "Thumbs")
    lg = taste.create("Brand marks", "logo")
    taste.add_example(lg["id"], picture(home / "logo.png"))
    taste.analyse(lg["id"])
    w = taste.create("Site", "web")
    taste.add_example(w["id"], picture(home / "shot.png"))
    taste.analyse(w["id"])
    assert taste.for_request("a poster")["id"] == g["id"]
    assert taste.for_design("a logo for my bakery")[0]["id"] == lg["id"]
    st, use = taste.for_design("a pricing page")
    assert st["id"] == w["id"] and use == "web" and "tokens" in st["summary"]
    assert taste.for_design("a pricing page in my Thumbs style")[0]["id"] == g["id"]  # naming one wins
    taste.set_use(lg["id"], "web")  # moving a style: the logo slot empties, web keeps its own
    st = taste.settings()["active_by_use"]
    assert st["logo"] == "" and st["web"] == w["id"]


def test_design_engine_and_code_agent_get_the_style(home, monkeypatch):
    from oracle import codeagent, creative
    from oracle.solvers.design import DesignSolver
    taste.set_tier("lite")
    w = taste.create("Site", "web")
    taste.add_example(w["id"], picture(home / "shot.png"))
    taste.analyse(w["id"])
    monkeypatch.setattr(creative, "direct", lambda *a, **k: None)
    seen = []

    class LLM:
        def generate(self, prompt, system="", **k):
            seen.append(prompt)
            return "<!DOCTYPE html><html><body>hi</body></html>"
    a = DesignSolver(LLM(), "m").solve("a pricing page")
    assert "Follow the user's saved style \"Site\"" in seen[0] and "--background" in seen[0]
    assert a.meta["style"]["name"] == "Site" and "learned design style" in a.reasoning[0]
    assert codeagent.design_style("make a landing page for my band", True)["id"] == w["id"]
    assert codeagent.design_style("fix the failing unit test in parser.py", False) is None


FAKE_WORKER = r'''
import json, os, struct, sys, time
job = json.load(open(sys.argv[1]))
out = job["out"]; ck = os.path.join(out, "checkpoint.pt")
step = int(open(ck).read()) if job.get("resume") and os.path.exists(ck) else 0
print("ORACLE loading the base model", flush=True)
while step < job["steps"]:
    if os.path.exists(os.path.join(out, "stop")):
        open(ck, "w").write(str(step)); sys.exit(3)
    step += 10
    print(f"ORACLE STEP {step} {job['steps']} 0.1234", flush=True)
    time.sleep(job.get("delay", 0.002))
head = {"__metadata__": {"ss_base_model_version": "sdxl_base_v1-0", "oracle_trigger": job["trigger"]},
        "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q.lora_down.weight":
        {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}
h = json.dumps(head).encode()
open(os.path.join(out, "style.safetensors"), "wb").write(struct.pack("<Q", len(h)) + h + b"\0\0")
'''


@pytest.fixture
def trainer(home, monkeypatch):
    import sys as _sys
    from oracle import taste_train
    monkeypatch.setattr(taste_train, "ensure_trainer", lambda progress=None: _sys.executable)
    monkeypatch.setattr(taste_train, "base_model", lambda progress=None: {"path": "base.safetensors",
                                                                          "name": "SDXL test", "id": "x"})
    monkeypatch.setattr(taste_train, "WORKER", FAKE_WORKER)
    monkeypatch.setattr(imagegen, "free_gpu_memory", lambda **k: None)
    return taste_train


def wait(tt, pid, statuses, t=20):
    for _ in range(int(t / 0.05)):
        if tt.state(pid)["status"] in statuses and not tt.running(pid):
            return tt.state(pid)
        time.sleep(0.05)
    raise AssertionError(tt.state(pid))


def test_training_needs_full_and_enough_examples(trainer):
    tt = trainer
    p = styled(trainer and setup.data_dir(), n=3)
    assert "Full level" in tt.check(p["id"])["reason"]
    taste.set_tier("full")
    assert "at least 5" in tt.check(p["id"])["reason"]
    w = taste.create("Site", "web")
    assert "design system" in tt.check(w["id"])["reason"]
    with pytest.raises(ValueError):
        tt.start(p["id"])


def test_train_install_and_use(trainer, monkeypatch):
    from oracle import imagemodels
    from oracle.solvers.image import ImageSolver
    tt = trainer
    home = setup.data_dir()
    p = styled(home, n=5)
    taste.set_tier("full")
    tt.start(p["id"])
    st = wait(tt, p["id"], ("done", "failed"))
    assert st["status"] == "done", st
    p = taste.load(p["id"])
    lo = p["lora"]
    assert lo["trigger"].startswith("ost") and lo["steps"] == 500 and lo["examples"] == 5
    assert imagemodels._load()["loras"][lo["id"]]["arch"] == "sdxl"  # registered as an SDXL LoRA
    monkeypatch.setattr(imagemodels, "get", lambda mid=None: {"id": "m", "name": "M", "arch": "sdxl", "preset": "sdxl",
                                                                "file": "m.safetensors"})
    plan = ImageSolver(None).plan("a castle")
    assert plan["loras"] == [{"id": lo["id"], "name": f"Style: {p['name']}", "weight": 0.8}]
    assert plan["prompt"].startswith(lo["trigger"] + " style, ")
    tt.set_weight(p["id"], 1.2)
    assert ImageSolver(None).plan("a castle")["loras"][0]["weight"] == 1.2
    monkeypatch.setattr(imagemodels, "get", lambda mid=None: {"id": "f", "name": "F", "arch": "flux", "preset": "sdxl",
                                                                "file": "f.safetensors"})
    assert ImageSolver(None).plan("a castle")["loras"] == []  # not an SDXL model: not used
    tt.forget(p["id"])
    assert "lora" not in taste.load(p["id"]) and lo["id"] not in imagemodels._load()["loras"]


def test_pause_resume_and_interrupted(trainer, monkeypatch):
    tt = trainer
    p = styled(setup.data_dir(), n=5)
    taste.set_tier("full")
    real_plan = tt.plan
    monkeypatch.setattr(tt, "plan", lambda *a: dict(real_plan(*a), steps=2000))
    monkeypatch.setattr(tt, "WORKER", FAKE_WORKER.replace('job.get("delay", 0.002)', "0.02"))
    tt.start(p["id"])
    for _ in range(200):
        if tt.state(p["id"]).get("step", 0) >= 50:
            break
        time.sleep(0.05)
    tt.pause(p["id"])
    st = wait(tt, p["id"], ("paused",))
    paused_at = int(open(taste._dir(p["id"]) / "train" / "checkpoint.pt").read())
    assert 0 < paused_at < 2000
    monkeypatch.setattr(tt, "WORKER", FAKE_WORKER)
    tt.start(p["id"], resume=True)
    st = wait(tt, p["id"], ("done", "failed"))
    assert st["status"] == "done"
    # ORACLE closed mid-training: the job shows as paused (with a checkpoint) or idle (without)
    tt._set(p["id"], status="training")
    assert tt.state(p["id"])["status"] == "idle"
    (taste._dir(p["id"]) / "train").mkdir(exist_ok=True)
    (taste._dir(p["id"]) / "train" / "checkpoint.pt").write_text("5")
    assert tt.state(p["id"])["status"] == "paused"


def test_a_failed_run_is_reported(trainer, monkeypatch):
    tt = trainer
    p = styled(setup.data_dir(), n=5)
    taste.set_tier("full")
    monkeypatch.setattr(tt, "WORKER", "import sys; print('CUDA out of memory'); sys.exit(1)")
    tt.start(p["id"])
    st = wait(tt, p["id"], ("failed",))
    assert "out of memory" in st["error"]


def test_style_switch_off_for_one_request(home):
    styled(home)
    assert taste.for_request("a castle")
    taste.REQUEST["off"] = True
    try:
        assert taste.for_request("a castle") is None
        assert taste.for_request("a castle in my Red gaming style") is None  # off means off
    finally:
        taste.REQUEST["off"] = False
