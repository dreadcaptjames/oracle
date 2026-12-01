"""Conversations: follow-ups that build on earlier answers."""
import io
import json

import pytest

from oracle import Oracle, attachments as att, conversation as conv
from oracle.core import Answer
from oracle.server import clean_history, result


class RewritingLLM:
    """Rewrites follow-ups the way the real model is asked to, from a small script."""
    model = "general"

    def __init__(self, rewrites):
        self.rewrites, self.solved, self.generated = rewrites, [], []

    def available(self):
        return True

    def generate(self, prompt, system=None, model=None, temperature=0.2, on_token=None, images=None):
        self.generated.append(prompt)
        if system == conv.REWRITE_SYSTEM:
            msg = prompt.rsplit("New message: ", 1)[1]
            standalone, edits = self.rewrites.get(msg, (msg, False))
            return json.dumps({"standalone": standalone, "edits_previous": edits})
        return "ok"

    def solve(self, q, hint=None, on_token=None, on_status=None, sources=None, context="", **kw):
        self.solved.append((q, context))
        return Answer("because …", "local-llm:general", 0.8, [])


def turn(q, a):
    return json.loads(json.dumps(result(q, a)))


def test_now_integrate_it_becomes_an_exact_question():
    llm = RewritingLLM({"now integrate it": ("integrate x^2 - 5x + 6", False)})
    o = Oracle(use_llm=False, web=False); o.llm = llm
    first = o.ask("solve x^2 - 5x + 6 = 0")
    a = o.ask("now integrate it", history=[turn("solve x^2 - 5x + 6 = 0", first)], force="exact")
    assert a.solver == "symbolic-algebra" and "x**3/3" in a.answer


def test_why_gets_the_conversation_as_context():
    llm = RewritingLLM({})
    o = Oracle(use_llm=False, web=False); o.llm = llm
    hist = [turn("Is Pluto a planet?", Answer("No — a dwarf planet since 2006.", "local-llm:general", .8, []))]
    o.ask("why?", history=hist)
    q, ctx = llm.solved[-1]
    assert "dwarf planet since 2006" in ctx and "Is Pluto a planet?" in ctx


@pytest.fixture
def painted(tmp_path, monkeypatch):
    from oracle import imagegen
    monkeypatch.setattr(imagegen, "images_dir", lambda: tmp_path)
    (tmp_path / "a.png").write_bytes(b"png"); (tmp_path / "b.png").write_bytes(b"png")
    img = Answer("a lighthouse", "image:SDXL", .9, [], format="image",
                 meta={"kind": "image", "prompt": "a lighthouse at dusk", "images": [{"file": "a.png"}, {"file": "b.png"}]})
    return [turn("paint a lighthouse at dusk", img)]


def test_make_it_darker_restyles_the_latest_picture(painted, monkeypatch):
    from oracle.solvers import image as image_solver
    got = []
    monkeypatch.setattr(image_solver.ImageSolver, "solve",
                        lambda self, q, on_status=None, init_image=None, base=None: got.append((q, init_image)) or Answer("x", "image", 1, []))
    o = Oracle(use_llm=False, web=False)
    o.llm = RewritingLLM({"make it darker": ("a lighthouse at dusk, much darker night sky", True),
                          "another one": ("another image of a lighthouse at dusk", False)})
    a = o.ask("make it darker", history=painted)
    o.ask("another one", history=painted)
    assert got[0][1].endswith("b.png") and "darker" in got[0][0]      # edits the latest variation
    assert got[1][1] is None and "lighthouse" in got[1][0]             # a fresh one, same subject
    assert a.reasoning[0].startswith("Follow-up understood as:")


def test_design_and_code_follow_ups_work_on_the_earlier_result(monkeypatch):
    from oracle.solvers import design
    seen = {}
    monkeypatch.setattr(design.DesignSolver, "revise",
                        lambda self, req, html, on_token=None, on_status=None: seen.update(req=req, html=html) or Answer("p", "design:x", .6, []))
    monkeypatch.setattr(Oracle, "_code", lambda self, q, t, s: seen.update(code=q) or Answer("c", "code:x", 1, []))
    monkeypatch.setattr(Oracle, "coding_model", lambda self, on_status=None: "coder")
    o = Oracle(use_llm=False, web=False)
    o.llm = RewritingLLM({"make the header blue": ("make the page header blue", True),
                          "add type hints": ("add type hints to the mean function", True)})
    page = turn("design a landing page", Answer("", "design:x", .9, [], format="design",
                                                  meta={"kind": "checked", "html": "<html><title>Ember</title></html>"}))
    code = turn("write mean", Answer("```python\ndef mean(xs):\n    return sum(xs)/len(xs)\n```", "code:coder", .9, [],
                                     format="markdown", meta={"kind": "tested"}))
    o.ask("make the header blue", history=[page])
    o.ask("add type hints", history=[page, code])
    assert seen["html"] == "<html><title>Ember</title></html>" and "blue" in seen["req"]
    assert "def mean(xs)" in seen["code"] and "type hints" in seen["code"]


def test_song_follow_up_keeps_the_previous_version(monkeypatch):
    from oracle.solvers import music
    seen = {}
    monkeypatch.setattr(music.MusicSolver, "solve",
                        lambda self, q, on_status=None, mode=None, **k: seen.update(q=q, mode=mode) or Answer("s", "music", 1, []))
    o = Oracle(use_llm=False, web=False); o.llm = RewritingLLM({"make it faster": ("make the summer song faster", True)})
    song = turn("make a song about summer", Answer("Saltwater Summer", "music:ACE-Step", .9, [], format="audio",
                meta={"kind": "song", "mode": "song", "title": "Saltwater Summer", "tags": "indie pop, 112 BPM",
                      "lyrics": "[chorus]\nhold on", "audio": {"base": "x", "duration": 60, "peaks": []}}))
    o.ask("make it faster", history=[song])
    assert "faster" in seen["q"] and "indie pop, 112 BPM" in seen["q"] and "hold on" in seen["q"] and seen["mode"] == "song"


def test_earlier_attachments_carry_forward(tmp_path, monkeypatch):
    monkeypatch.setattr(att.setup, "data_dir", lambda: tmp_path)
    doc = att.save("report.txt", io.BytesIO(b"Page 2: churn fell to 3.1%."), 27)
    o = Oracle(use_llm=False, web=False); llm = RewritingLLM({"what about churn?": ("what does report.txt say about churn?", False)})
    o.llm = llm
    first = Answer("Summary…", "local-llm:general", .75, [], format="markdown",
                   meta={"kind": "read", "attachments": [{"id": doc["id"], "name": "report.txt", "kind": "document"}]})
    a = o.ask("what about churn?", history=[turn("summarise", first)])
    assert a.meta["kind"] == "read" and "churn fell to 3.1%" in llm.generated[-1]


def test_without_a_model_follow_ups_are_anchored_to_the_earlier_question():
    f = conv.resolve("and in French?", [{"question": "How do you say hello in Spanish?", "answer": "Hola", "meta": {}}])
    assert f.standalone == "and in French? (regarding: How do you say hello in Spanish?)" and not f.edits


def test_reply_to_targets_an_earlier_turn():
    hist = [{"question": "q0", "answer": "a0", "meta": {}}, {"question": "q1", "answer": "a1", "meta": {}}]
    assert conv.find_target(hist, 0)["question"] == "q0" and conv.find_target(hist)["question"] == "q1"


def test_server_trims_history():
    raw = [{"question": "x" * 9000, "answer": "y" * 50000, "format": "design",
            "meta": {"html": "<p>" * 300000, "secret": "drop me", "prompt": "p"}}] * 20 + ["junk"]
    h = clean_history(raw)
    assert len(h) == 20 and len(h[0]["question"]) == 4000 and len(h[0]["answer"]) == 20000
    assert len(h[0]["meta"]["html"]) == 400000 and "secret" not in h[0]["meta"]


# ---------------------------------------------------------------- chat continuity (ChatGPT/Claude/Gemini style)

def test_messages_carry_the_whole_conversation():
    from oracle import conversation as cv
    hist = [{"question": "Who wrote Dune?", "answer": "Frank Herbert wrote *Dune* (1965).", "format": "markdown"},
            {"question": "paint a sandworm", "answer": "a sandworm", "format": "image",
             "meta": {"images": [{"file": "a.png"}], "prompt": "giant sandworm in the desert"}}]
    m = cv.messages(hist)
    assert [x["role"] for x in m] == ["user", "assistant", "user", "assistant"]
    assert m[1]["content"].startswith("Frank Herbert") and "sandworm" in m[3]["content"]


def test_long_conversations_keep_the_latest_turns():
    from oracle import conversation as cv
    hist = [{"question": f"q{i}", "answer": "a" * 5000, "format": "markdown"} for i in range(20)]
    m = cv.messages(hist, limit_chars=12000)
    assert m[0]["content"].startswith("[") and "not shown" in m[0]["content"]
    assert m[-2]["content"] == "q19"


def test_follow_up_sees_earlier_answers_and_gets_a_full_reply():
    from oracle.core import Oracle
    from oracle.solvers import llm as llm_mod

    class Chat(llm_mod.LocalLLMSolver):
        def __init__(self):
            super().__init__(model="m")
            self.sent = []

        def available(self):
            return True

        def chat(self, messages, **kw):
            self.sent.append(messages)
            return ("<think>He means Herbert.</think>\nHe was born in **1920** in Tacoma, Washington.\n"
                    "FINAL ANSWER: 1920")

    o = Oracle(use_llm=False, web=False)
    o.llm = Chat()
    hist = [{"question": "Who wrote Dune?", "answer": "Frank Herbert.", "format": "markdown", "solver": "local-llm"}]
    a = o.ask("When was he born?", history=hist)
    sent = o.llm.sent[0]
    assert sent[0] == {"role": "user", "content": "Who wrote Dune?"} and sent[1]["content"] == "Frank Herbert."
    assert sent[-1] == {"role": "user", "content": "When was he born?"}  # the user's own words
    assert a.format == "markdown" and a.answer.startswith("He was born in **1920**")
    assert "FINAL ANSWER" not in a.answer and a.meta["final"] == "1920" and "He means Herbert." in a.reasoning


def test_a_new_conversation_starts_clean():
    from oracle.core import Oracle
    from oracle.solvers import llm as llm_mod

    class Chat(llm_mod.LocalLLMSolver):
        sent = []

        def available(self):
            return True

        def chat(self, messages, **kw):
            Chat.sent.append(messages)
            return "Hello!\nFINAL ANSWER: hello"

    o = Oracle(use_llm=False, web=False)
    o.llm = Chat(model="m")
    o.ask("Who wrote Dune?", history=[{"question": "x", "answer": "y", "format": "markdown"}])
    o.ask("hi there, how are you")
    assert Chat.sent[-1] == [{"role": "user", "content": "hi there, how are you"}]
