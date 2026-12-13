"""Reasoning methods are invoked on purpose (/cot, /tot, /oracle …) and each runs its real procedure."""
import json
import re

import pytest

from oracle import reasoning
from oracle.core import Oracle
from oracle.reasoning import METHODS, Reasoner


class Scripted:
    """A stand-in model: answers by matching what each method asks for."""
    model = "m"

    def __init__(self):
        self.calls = []

    def available(self):
        return True

    def chat(self, messages, system=None, temperature=0.2, on_token=None, model=None, max_tokens=None):
        p = messages[-1]["content"]
        self.calls.append(p)
        out = self.reply(p, temperature)
        if on_token:
            on_token(out)
        return out

    def generate(self, prompt, system=None, model=None, temperature=0.2, on_token=None, **kw):
        return self.chat([{"role": "user", "content": prompt}], system, temperature, on_token)

    def reply(self, p, t):
        if "genuinely different first steps" in p:
            return '["try small cases", "use symmetry", "brute force"]'
        if "How promising" in p:
            return json.dumps({"score": 9 if "symmetry" in p else 4, "why": "w"})
        if "Give 2 different next steps" in p:
            return '["pair up items", "count pairs"]'
        if "Write a short, self-contained Python 3 program" in p:
            return "```python\nprint('answer:', 6*7)\n```"
        if "Break this into" in p:
            return '["what is 6?", "what is 6*7?"]'
        if "verification questions" in p:
            return '["Is 6*7 42?"]'
        if p.startswith("Task:"):
            return ("Thought: compute it\nAction: calculate[6*7]" if "Observation" not in p
                    else "Thought: done\nAction: finish[The answer is **42**.]")
        if "Are follow-up questions needed" in p:
            return "So the final answer is: 42"
        if "skeleton" in p.lower() and "JSON" in p:
            return '["first point", "second point"]'
        if "specific, actionable feedback" in p:
            return "NO CHANGES"
        # every sample of self-consistency: one dissenter at high temperature
        return "Reasoning…\nFINAL ANSWER: " + ("41" if t > 0.8 and len(self.calls) % 3 == 0 else "42")


@pytest.fixture
def r():
    return Reasoner(Scripted(), effort="think", web=False, oracle=Oracle(use_llm=False, web=False))


def test_every_method_runs(r):
    for m in METHODS:
        if m == "exact":
            continue
        a = Reasoner(Scripted(), effort="instant", web=False, oracle=Oracle(use_llm=False, web=False)).run(m, "what is 6*7?")
        assert a.meta["method"] == m and a.answer and a.reasoning[0].startswith("Method:"), m


def test_self_consistency_votes(r):
    a = r.run("sc", "what is 6*7?")
    assert "42" in a.answer and a.meta["votes"]["42"] >= 2 and "agree" in " ".join(a.reasoning)


def test_tree_of_thoughts_keeps_the_best_branch(r):
    a = r.run("tot", "puzzle")
    tree = "\n".join(a.reasoning)
    assert "9/10" in tree and "use symmetry" in r.llm.calls[-1]  # the answer follows the top-scored branch


def test_pal_really_runs_the_program(r):
    a = r.run("pal", "what is 6*7?")
    assert "answer: 42" in "\n".join(a.reasoning) and "```python" in a.answer


def test_react_uses_tools(r):
    a = r.run("react", "what is 6*7?")
    assert "**42**" in a.answer and any("Observation: 42" in t for t in a.reasoning)


def test_exact_engines_on_demand():
    o = Oracle(use_llm=False, web=False)
    assert "x**3/3" in o.ask("integrate x^2", force="exact").answer
    assert "None of the exact engines" in o.ask("why is the sky blue", force="exact").answer


def test_default_is_a_plain_assistant(monkeypatch):
    from oracle.solvers import llm as llm_mod

    class M(llm_mod.LocalLLMSolver):
        sys_seen = []

        def available(self):
            return True

        def chat(self, messages, system=None, **kw):
            M.sys_seen.append(system)
            return "Paris is the capital of France."
    o = Oracle(use_llm=False, web=False)
    o.llm = M(model="m")
    a = o.ask("what is the capital of France")
    assert a.answer == "Paris is the capital of France." and M.sys_seen == [llm_mod.PLAIN_SYSTEM]
    assert "step by step" not in llm_mod.PLAIN_SYSTEM.lower()


def test_methods_come_through_ask():
    o = Oracle(use_llm=False, web=False)
    o.llm = Scripted()
    a = o.ask("what is 6*7?", force="cot")
    assert a.solver == "reason:cot" and "42" in a.answer
    assert "Write the question" in o.ask("", force="tot").answer


def test_native_thinking_mode(monkeypatch):
    from oracle.solvers import llm
    monkeypatch.delenv("ORACLE_THINKING", raising=False)
    assert llm.thinking_mode() == "prompt"
    monkeypatch.setenv("ORACLE_THINKING", "native")
    assert llm.thinking_mode() == "native"
    s = llm._native_system(llm.CHAT_SYSTEM)
    assert "<think>" not in s.replace("do not write <think> tags", "") and "FINAL ANSWER" in s


def test_thinkbench_questions_have_answers():
    from oracle import thinkbench
    assert len(thinkbench.QUESTIONS) >= 10 and all(ok for _, ok in thinkbench.QUESTIONS)


def test_document_stays_in_conversation():
    from oracle import conversation as conv
    hist = [{"question": "read this", "answer": "ok", "meta": {"attachments": [{"id": "abc123abc123", "name": "a.txt"}]}}]
    hist += [{"question": f"q{i}", "answer": "a", "meta": {}} for i in range(20)]
    assert conv.carried_attachments(hist) == ["abc123abc123"]  # not forgotten after 8 turns
    m = conv.messages(hist[:1])
    assert any("still part of this conversation" in x["content"] for x in m)


def test_reasoning_method_gets_attached_document(tmp_path, monkeypatch):
    from oracle import attachments as att
    from oracle.core import Oracle
    monkeypatch.setattr(att, "load", lambda ids: [{"id": "x", "name": "notes.txt", "kind": "document",
                                                   "path": _write(tmp_path), "size": 10, "url": ""}])
    o = Oracle.__new__(Oracle)
    o.llm = None
    docs = o._conversation_docs("what is the code word?", [], [{"question": "read", "answer": "ok",
                                "meta": {"attachments": [{"id": "x", "name": "notes.txt"}]}}], None)
    assert "PELICAN" in docs


def _write(d):
    p = d / "notes.txt"
    p.write_text("The code word is PELICAN.")
    return p


def test_memory_keeps_sources_and_condenses(monkeypatch):
    from oracle import conversation as conv
    src = [{"n": 1, "title": "Page A", "url": "https://a.example", "excerpt": "Alpha fact."}]
    hist = [{"question": "old q", "answer": "x" * 5000, "meta": {}} for _ in range(10)]
    hist += [{"question": "web q", "answer": "web answer [1]", "meta": {"sources": src}}]
    m = conv.messages(hist, limit_chars=12000)
    text = "\n".join(x["content"] for x in m)
    assert "Alpha fact." in text and "(condensed)" in text
    assert "User: web q" in conv.transcript(hist, 12000)


def test_thinking_setting(tmp_path, monkeypatch):
    from oracle import devices
    from oracle.solvers import llm
    monkeypatch.setattr(devices, "_path", lambda: tmp_path / "devices.json")
    monkeypatch.delenv("ORACLE_THINKING", raising=False)
    assert llm.thinking_mode() == "prompt"
    devices.set_thinking("native")
    assert llm.thinking_mode() == "native" and devices.info()["thinking"] == "native"


def test_adult_switch_and_minor_guard(tmp_path, monkeypatch):
    from oracle import adult, devices
    monkeypatch.setattr(devices, "_path", lambda: tmp_path / "devices.json")
    assert adult.enabled() is False and devices.info()["adult"] is False
    adult.check("a nude adult woman on a beach")  # off: not painted explicitly anyway, but not refused
    import pytest
    with pytest.raises(adult.Refused):
        adult.check("naked teen")  # refused whatever the switch says
    adult.check("a child flying a kite")
    assert "loli" not in adult.negative("blurry")
    adult.set_enabled(True)
    assert adult.enabled() and devices.info()["adult"]
    with pytest.raises(adult.Refused):
        adult.check("a child flying a kite")
    adult.check("a nude adult woman on a beach")
    assert "loli" in adult.negative("blurry") and "young" not in adult.negative("") and adult.negative("").startswith("child")


def test_adult_auto_model(tmp_path, monkeypatch):
    from oracle import adult, devices, imagemodels
    monkeypatch.setattr(devices, "_path", lambda: tmp_path / "devices.json")
    monkeypatch.setattr(imagemodels, "models_dir", lambda: tmp_path)
    (tmp_path / "ponyDiffusionV6XL.safetensors").write_bytes(b"x")
    monkeypatch.setattr(imagemodels, "_load", lambda: {"models": {"pony": {
        "id": "pony", "name": "Pony Diffusion V6 XL", "file": "ponyDiffusionV6XL.safetensors", "source": ""}}})
    assert adult.pick("a nude adult woman") is None  # switch off
    adult.set_enabled(True)
    assert adult.pick("a nude adult woman") == "pony"
    assert adult.pick("a mountain at sunset") is None


def test_adult_model_prefers_pony_v6_and_pin(tmp_path, monkeypatch):
    from oracle import adult, devices, imagemodels
    monkeypatch.setattr(devices, "_path", lambda: tmp_path / "devices.json")
    monkeypatch.setattr(imagemodels, "models_dir", lambda: tmp_path)
    for f in ("autismmixPony.safetensors", "ponyDiffusionV6XL.safetensors", "real.safetensors"):
        (tmp_path / f).write_bytes(b"x")
    reg = {"models": {"amix": {"name": "AutismMix Pony", "file": "autismmixPony.safetensors", "source": ""},
                      "pv6": {"name": "Pony Diffusion V6 XL", "file": "ponyDiffusionV6XL.safetensors",
                              "source": "https://civitai.com/models/257749"},
                      "real": {"name": "Realistic", "file": "real.safetensors", "source": ""}}}
    monkeypatch.setattr(imagemodels, "_load", lambda: reg)
    assert adult.model_id() == "pv6"
    adult.set_model("real")
    assert adult.model_id() == "real" and len(adult.choices()) == 3
    adult.set_model("")
    assert adult.model_id() == "pv6"


def test_image_lookup_trigger():
    from oracle.solvers.image import wants_lookup
    assert wants_lookup("look up what a 1967 Shelby GT500 looks like, then draw one racing")
    assert wants_lookup("research Greek hoplite armour and paint a hoplite in battle")
    assert not wants_lookup("a cat on a windowsill at sunset")


def test_learn_subject_request_and_matching(tmp_path, monkeypatch):
    from oracle import subjects, imagemodels
    assert subjects.learn_request("learn what a Helldiver from Helldivers 2 looks like") == "Helldiver from Helldivers 2"
    assert subjects.learn_request("Learn what Helldivers look like, then draw one") == "Helldivers"
    assert subjects.wants_learn("study the T-800 so you can draw it")
    assert not subjects.wants_learn("learn python")
    monkeypatch.setattr(subjects, "root", lambda: tmp_path)
    monkeypatch.setattr(imagemodels, "loras_dir", lambda: tmp_path)
    (tmp_path / "subject-x.safetensors").write_bytes(b"x")
    subjects._save({"id": "helldiver-from-helldivers-2", "name": "Helldiver from Helldivers 2", "status": "done",
                    "lora": {"id": "L1", "file": "subject-x.safetensors", "trigger": "osjabc", "weight": 0.9}})
    hit = subjects.matching("paint two helldivers on a battlefield", {"arch": "sdxl"})
    assert hit and hit[0]["trigger"] == "osjabc"
    assert subjects.matching("paint a cat", {"arch": "sdxl"}) == []
    assert subjects.matching("paint a helldiver", {"arch": "flux"}) == []


def test_refpaint_only_sdxl():
    from oracle import refpaint
    assert refpaint.usable({"arch": "sdxl"}) and not refpaint.usable({"arch": "flux"})


def test_subject_own_pictures(tmp_path, monkeypatch):
    from oracle import subjects
    monkeypatch.setattr(subjects, "root", lambda: tmp_path / "subj")
    (tmp_path / "subj").mkdir()
    src = tmp_path / "a.jpg"
    src.write_bytes(b"\xff\xd8\xff" + b"0" * 9000)
    src2 = tmp_path / "c.jpg"
    src2.write_bytes(b"\xff\xd8\xff" + b"1" * 9000)
    (tmp_path / "b.txt").write_text("no")
    s = subjects.add_pictures("My Ship", [src, src, src2, tmp_path / "b.txt"])  # the repeat is skipped
    assert s["status"] == "ready" and [f.name for f in subjects.pictures("my-ship")] == ["mine-1.jpg", "mine-2.jpg"]
    assert subjects.listing()[0]["files"] == ["mine-1.jpg", "mine-2.jpg"]
    assert subjects.picture_path("my-ship", "../../etc/passwd") is None
    subjects.remove_picture("my-ship", "mine-1.jpg")
    assert [f.name for f in subjects.pictures("my-ship")] == ["mine-2.jpg"]
    import pytest
    with pytest.raises(ValueError, match="already"):
        subjects.add_pictures("my-ship", [src2])


def test_reply_to_picture_revises_its_prompt():
    from oracle.solvers.image import ImageSolver

    class FakeLLM:
        def available(self):
            return True

        def generate(self, prompt, system="", temperature=0.0):
            assert "Previous prompt: a red fox in snow" in prompt and "make it night" in prompt
            return '{"prompt": "a red fox in snow at night, moonlight", "negative": "blurry"}'

    p = ImageSolver(FakeLLM()).revise_prompt("a red fox in snow", "blurry", "make it night")
    assert p["prompt"] == "a red fox in snow at night, moonlight" and p["expanded"]
    q = ImageSolver(None).revise_prompt("a red fox in snow", "blurry", "make it night")
    assert q["prompt"].startswith("a red fox in snow, ") and q["negative"] == "blurry"
