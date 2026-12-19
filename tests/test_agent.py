import json
import threading

from oracle import agent, jobs


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, msgs, **k):
        return self.replies.pop(0)


class FakeBrowser:
    def __init__(self, *a, **k):
        self.ops = []

    def do(self, op, **kw):
        self.ops.append((op, kw))
        return {"ok": True, "url": "https://shop.example", "title": "Shop", "text": "Widgets $5",
                "refs": '[1] button "Buy now"\n[2] a "Reviews"'}

    def close(self):
        pass


def _run(monkeypatch, replies, answer=None):
    monkeypatch.setattr(agent, "Browser", FakeBrowser)
    events = []

    def emit(kind, data):
        events.append((kind, data))
        if kind in ("approve", "ask"):
            threading.Timer(0.05, lambda: agent.answer_approval(data["id"], *answer)).start()
    res = agent.run("task", FakeLLM(replies), "m", emit)
    return res, events


def test_agent_opens_page_and_finishes(monkeypatch):
    res, ev = _run(monkeypatch, [json.dumps({"tool": "open", "url": "shop.example"}),
                                 json.dumps({"tool": "done", "summary": "Widgets cost $5."})])
    assert res["summary"] == "Widgets cost $5." and res["steps"] == 2
    assert any(k == "step" and "Opening" in d["title"] for k, d in ev)


def test_risky_click_asks_first_and_respects_no(monkeypatch):
    res, ev = _run(monkeypatch, [json.dumps({"tool": "open", "url": "https://shop.example"}),
                                 json.dumps({"tool": "click", "ref": 1}),
                                 json.dumps({"tool": "done", "summary": "ok"})], answer=(False,))
    assert any(k == "approve" and "Buy now" in d["command"] for k, d in ev)
    assert any(k == "result" and "said NO" in d["text"] for k, d in ev)


def test_safe_click_needs_no_ok():
    assert agent._needs_ok({"tool": "click", "ref": 2}, '[1] button "Buy now"\n[2] a "Reviews"') == ""
    assert agent._needs_ok({"tool": "open", "url": "x", "confirm": "buy the shoes"}, "") == "buy the shoes"


def test_never_types_passwords(monkeypatch):
    res, ev = _run(monkeypatch, [json.dumps({"tool": "type", "ref": 3, "text": "hunter2", "thought": "enter the password"}),
                                 json.dumps({"tool": "done", "summary": "ok"})])
    assert any(k == "result" and "never type passwords" in d["text"] for k, d in ev)


def test_ask_and_write_file(monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "out_dir", lambda: tmp_path)
    res, ev = _run(monkeypatch, [json.dumps({"tool": "ask", "question": "Which city?"}),
                                 json.dumps({"tool": "write_file", "name": "notes", "content": "hi"}),
                                 json.dumps({"tool": "done", "summary": "ok"})], answer=(True, "Boston"))
    assert any(k == "result" and "Boston" in d["text"] for k, d in ev)
    assert (tmp_path / "notes.md").read_text() == "hi" and res["files"] == ["notes.md"]


def test_ordinary_clicks_need_no_ok():
    page = '[1] button/submit "Search"\n[2] a "Next month"\n[3] button "Sign in"\n[4] button/submit "Place order"'
    for r in (1, 2, 3):
        assert agent._needs_ok({"tool": "click", "ref": r}, page) == ""
    assert "Place order" in agent._needs_ok({"tool": "click", "ref": 4}, page)
    assert agent._needs_ok({"tool": "click", "text": "Search", "confirm": "run the search"}, page) == ""
    assert agent._needs_ok({"tool": "click", "text": "Pay", "confirm": "pay $40 for tickets"}, page)


def test_paint_saves_art(monkeypatch, tmp_path):
    from oracle import imagegen
    src = tmp_path / "src.png"
    src.write_bytes(b"png")
    seen = {}

    def fake_generate(prompt, negative, w, h, **k):
        seen.update(prompt=prompt, w=w, h=h)
        return {"path": str(src), "seed": 7, "seconds": 3}
    monkeypatch.setattr(imagegen, "generate", fake_generate)
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(agent, "out_dir", lambda: out)
    res, ev = _run(monkeypatch, [json.dumps({"tool": "paint", "prompt": "a jay in watercolor", "shape": "portrait",
                                             "name": "jay"}),
                                 json.dumps({"tool": "done", "summary": "ok"})])
    assert seen == {"prompt": "a jay in watercolor", "w": 832, "h": 1216}
    assert res["files"] == ["jay.png"] and (out / "jay.png").read_bytes() == b"png"
    assert any(k == "file" and d["name"] == "jay.png" for k, d in ev)


def test_live_view_needs_a_running_agent_and_checks_input():
    from oracle import agent
    agent._live = None
    assert not agent.live_frame()["ok"]
    assert not agent.live_input({"kind": "tap", "x": 1, "y": 1})["ok"]
