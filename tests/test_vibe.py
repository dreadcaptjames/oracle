import json

import pytest

from oracle import codeagent as ca, codecheck, codekit, codespace as cs, designreview as dr, jobs, setup


@pytest.fixture
def empty_ws(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path / "data")
    (tmp_path / "data").mkdir()
    proj = tmp_path / "site"
    proj.mkdir()
    return cs.open_local(str(proj))["id"], proj


class FakeLLM:
    """Plays back replies to chat(); answers generate() (the design review) from a list too."""
    def __init__(self, chats, reviews=()):
        self.chats, self.reviews, self.systems, self.images = list(chats), list(reviews), [], []

    def chat(self, msgs, system="", **k):
        self.systems.append(system)
        a = self.chats.pop(0)
        return a if isinstance(a, str) else json.dumps(a)

    def generate(self, prompt, system="", model=None, temperature=0.2, images=None, **k):
        self.images.append(images)
        return json.dumps(self.reviews.pop(0))


def test_fenced_file_after_the_json():
    reply = 'Writing it.\n```json\n{"tool": "write", "path": "index.html"}\n```\n```html\n<!doctype html>\n<p>{x}</p>\n```'
    assert ca.parse_action(reply)["path"] == "index.html"
    assert ca.fenced(reply) == "<!doctype html>\n<p>{x}</p>\n"
    bare = '{"tool": "write", "path": "a.css"}\n```css\nbody{color:red}\n```'
    assert ca.fenced(bare) == "body{color:red}\n"
    assert ca.fenced('{"tool":"write","path":"x"}') is None
    # a reply cut off before the closing fence still yields the file
    assert ca.fenced('{"tool":"write","path":"x"}\n```js\nlet a = 1;') == "let a = 1;\n"


def test_kit_only_for_plain_new_web_builds():
    assert codekit.wants_kit("build a landing page for my bakery", True)
    assert not codekit.wants_kit("build a landing page for my bakery", False)
    assert not codekit.wants_kit("make a react dashboard", True)
    assert not codekit.wants_kit("write a python cli that renames files", True)


def test_code_model_is_the_seeing_model(monkeypatch):
    import oracle.imagegen as ig
    monkeypatch.setattr(ig, "gpu", lambda: {"vram_mb": 24000})
    assert setup.recommended_code_model() == "qwen3.5:27b"
    monkeypatch.setattr(ig, "gpu", lambda: {"vram_mb": 0})
    monkeypatch.setattr(setup, "total_ram_gb", lambda: 16)
    assert setup.recommended_code_model() == "qwen3.5:9b"
    assert dr.vision_model("qwen3.5:9b") == "qwen3.5:9b"


def test_review_parse():
    r = dr.parse('```json\n{"score": "6", "verdict": "Generic.", "fixes": ["Bigger hero type", ""], "strengths": []}\n```')
    assert r == {"score": 6, "verdict": "Generic.", "fixes": ["Bigger hero type"], "strengths": []}
    assert dr.parse("no") is None


def test_build_seeds_kit_writes_fenced_files_and_polishes(empty_ws, monkeypatch, tmp_path):
    wid, proj = empty_ws
    shot = tmp_path / "s.png"
    shot.write_bytes(b"png")
    monkeypatch.setattr(codecheck, "browser", lambda base, entry, progress=None: ([], str(shot)))
    page = '<!doctype html><html><head><link rel="stylesheet" href="css/base.css"></head><body><h1>Hi</h1></body></html>'
    llm = FakeLLM([
        "**Concept**: Crumb, a neighbourhood bakery. Warm, editorial, cream and deep brown. " * 3,  # the brief
        {"tool": "list", "path": ""},
        '{"tool": "write", "path": "index.html"}\n```html\n' + page + '\n```',
        {"tool": "done", "summary": "Built it."},
        {"tool": "edit", "path": "index.html", "old": "<h1>Hi</h1>", "new": "<h1>Fresh bread, every morning</h1>"},
        {"tool": "done", "summary": "Polished it."},
    ], reviews=[{"score": 5, "verdict": "Plain.", "fixes": ["Write a real headline"]},
                {"score": 8, "verdict": "Warm and polished.", "fixes": []}])
    events = []
    jobs.begin()
    try:
        res = ca.run(wid, "build a landing page for my bakery", llm, "qwen3.5:9b", lambda k, d: events.append((k, d)))
    finally:
        jobs.end()
    assert (proj / "css" / "base.css").is_file()
    assert "Fresh bread" in (proj / "index.html").read_text()
    assert "DESIGN FOUNDATION" in llm.systems[1] and "CREATIVE BRIEF" in llm.systems[1]
    assert [e[1]["score"] for e in events if e[0] == "review"] == [5, 8]
    assert res["review"]["score"] == 8 and "Polished" in res["summary"]
    assert "css/base.css" in res["changed"]
    assert not llm.chats


def test_instant_skips_brief_and_review(empty_ws, monkeypatch, tmp_path):
    wid, proj = empty_ws
    monkeypatch.setattr(codecheck, "browser", lambda base, entry, progress=None: ([], str(tmp_path / "s.png")))
    llm = FakeLLM(['{"tool": "write", "path": "index.html"}\n```html\n<!doctype html><title>x</title><p>x</p>\n```',
                   {"tool": "done", "summary": "ok"}])
    jobs.begin()
    try:
        res = ca.run(wid, "make a page", llm, "m", lambda k, d: None, effort="instant")
    finally:
        jobs.end()
    assert res.get("review") is None and not llm.images
