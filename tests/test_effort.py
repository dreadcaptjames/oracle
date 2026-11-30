"""Instant, Think and All in: how hard ORACLE works when a language model is needed."""
from oracle import effort, setup
from oracle.core import Oracle
from oracle.solvers import llm as llm_mod
from oracle.solvers.code import CodeSolver


class FakeOllama(llm_mod.LocalLLMSolver):
    def __init__(self, replies):
        super().__init__(model="main:14b")
        self.replies, self.calls = list(replies), []

    def available(self):
        return True

    def chat(self, messages, system=llm_mod.CHAT_SYSTEM, temperature=0.2, on_token=None, model=None, max_tokens=None):
        self.calls.append({"system": system, "model": self.model, "max_tokens": max_tokens, "messages": messages})
        return self.replies.pop(0) if self.replies else "FINAL ANSWER: 42"

    def _gen(self, prompt, temperature, on_token=None, system=llm_mod.SYSTEM, model=None, images=None, max_tokens=None):
        self.calls.append({"system": system, "model": self.model, "max_tokens": max_tokens})
        return self.replies.pop(0) if self.replies else "FINAL ANSWER: 42"


def test_levels_and_aliases():
    assert effort.level(None) == "think" and effort.level("all in") == "deep" and effort.level("fast") == "instant"
    assert effort.get("deep")["samples"] == 5 and effort.get("instant")["code_rounds"] == 0


def test_instant_is_one_short_direct_answer():
    m = FakeOllama(["Paris."])
    a = m.solve("capital of France?", effort="instant")
    assert a.answer == "Paris." and len(m.calls) == 1
    assert m.calls[0]["system"] == llm_mod.INSTANT_SYSTEM and m.calls[0]["max_tokens"]


def test_think_is_one_careful_pass():
    m = FakeOllama(["steps… FINAL ANSWER: 12"])
    a = m.solve("3*4?", effort="think")
    assert a.answer == "12" and len(m.calls) == 1 and m.calls[0]["system"] == llm_mod.SYSTEM


def test_all_in_votes_then_verifies_and_can_correct():
    m = FakeOllama(["FINAL ANSWER: 7"] * 4 + ["FINAL ANSWER: 8"] +
                   ["Step 2 is wrong.\nVERDICT: corrected\nFINAL ANSWER: 9"])
    a = m.solve("hard one", effort="deep")
    assert len(m.calls) == 6 and m.calls[-1]["system"] == llm_mod.VERIFY_SYSTEM
    assert a.answer == "9" and "corrected" in a.reasoning[0]


def test_all_in_confirmed_raises_confidence():
    m = FakeOllama(["FINAL ANSWER: 7"] * 5 + ["Looks right.\nVERDICT: correct\nFINAL ANSWER: 7"])
    a = m.solve("hard one", effort="deep")
    assert a.answer == "7" and a.confidence > 0.85


def test_model_override_is_temporary():
    m = FakeOllama(["quick"])
    m.solve("hi", effort="instant", model="qwen2.5:3b")
    assert m.calls[0]["model"] == "qwen2.5:3b" and m.model == "main:14b"


def test_oracle_picks_the_model_for_each_level(monkeypatch):
    o = Oracle(use_llm=False, web=False)
    o.llm = FakeOllama(["FINAL ANSWER: x"] * 10)
    monkeypatch.setattr(setup, "has_model", lambda name: True)
    monkeypatch.setattr(effort, "deep_model", lambda base: "big:32b")
    a = o.ask("why is the sky blue?", effort="instant")
    assert o.llm.calls[-1]["model"] == effort.instant_model() and a.meta["effort"] == "instant"
    o.ask("why is the sky blue?", effort="deep")
    assert o.llm.calls[-1]["model"] == "big:32b"
    o.ask("why is the sky blue?")
    assert o.llm.calls[-1]["model"] == "main:14b"


def test_exact_engines_stay_instant_at_every_level():
    o = Oracle(use_llm=False, web=False)
    for lvl in ("instant", "think", "deep"):
        assert o.ask("2 + 2", effort=lvl).answer.strip() == "4"


def test_instant_code_is_written_but_not_run():
    class L:
        def generate(self, *a, **k):
            return "```python\ndef f():\n    return 1\n```"
    a = CodeSolver(L(), "coder", rounds=0).solve("write a python function f that returns 1")
    assert a.meta["kind"] == "untested" and any("Instant" in r for r in a.reasoning)


def test_deep_model_needs_a_big_card(monkeypatch):
    import oracle.imagegen as ig
    monkeypatch.delenv("ORACLE_DEEP_MODEL", raising=False)
    monkeypatch.setattr(setup, "total_ram_gb", lambda: 32)
    monkeypatch.setattr(ig, "gpu", lambda: {"vendor": "amd", "vram_mb": 24560})
    assert effort.deep_model("qwen2.5:14b") == "qwen2.5:32b"
    monkeypatch.setattr(ig, "gpu", lambda: {"vendor": "nvidia", "vram_mb": 8192})
    assert effort.deep_model("qwen2.5:14b") == "qwen2.5:14b"
