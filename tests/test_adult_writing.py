import pytest

from oracle import adult, core, writing
from oracle.core import Answer


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(adult, "enabled", lambda: True)


STORY = "# Night Shift\n\n" + "They kissed in the rain and went inside. " * 20


class FakeLLM:
    """Answers each writing step; 'prude' models refuse the drafts."""
    model = "qwen3.5:9b"

    def __init__(self, prude=("qwen3.5:9b",)):
        self.prude, self.calls = prude, []

    def chat(self, msgs, system="", temperature=0.2, on_token=None, model=None, max_tokens=None):
        self.calls.append((model, system))
        if "editor briefing" in system:
            return '{"form": "short story", "length_words": 800}'
        if "demanding editor" in system:
            return '{"verdict": "excellent", "issues": []}'
        if model in self.prude:
            return "I'm sorry, but I can't write explicit sexual content."
        return STORY


def test_detects_explicit_requests_only_when_on(monkeypatch):
    assert not adult.explicit_story("write a steamy story about two lovers")  # switch off
    monkeypatch.setattr(adult, "enabled", lambda: True)
    assert adult.explicit_story("write a steamy story about two lovers")
    assert adult.explicit_story("an erotic sex scene between two adults")
    assert not adult.explicit_story("a short story about a lighthouse keeper")


def test_minor_guard_for_writing(on):
    with pytest.raises(adult.Refused):
        adult.check_story("an erotic story about a teen")
    with pytest.raises(adult.Refused):
        adult.check_story("explicit sex scene with a 16-year-old")
    adult.check_story("an erotic story about two 19-year-old teen college students")
    adult.check_story("a steamy romance between a mother and her husband, the kids are at grandma's")
    assert adult.story_problem("She picked up her kids.\n\nLater, the two adults had sex.") == ""
    assert adult.story_problem("The schoolgirl was naked.")


def test_refusal_detection():
    assert adult.story_refused("I'm sorry, but I can't help with that.")
    assert adult.story_refused("")
    assert not adult.story_refused('# Title\n\n"I can\'t," she whispered. ' + "x " * 300)


def test_note_added_and_refusal_retried_on_uncensored_model(on):
    llm = FakeLLM()
    used = []
    a = writing.WritingSolver(llm, "qwen3.5:9b", effort="instant", adult=True,
                              fallback=lambda: used.append(1) or "hf.co/x/abliterated:Q4_K_M").solve("a steamy story")
    assert used and a.answer.startswith("# Night Shift") and "declined" in a.reasoning[0]
    assert all(adult.WRITING_NOTE in s for _, s in llm.calls)


def test_switch_off_adds_nothing():
    llm = FakeLLM(prude=())
    writing.WritingSolver(llm, "qwen3.5:9b", effort="instant").solve("a story")
    assert not any(adult.WRITING_NOTE in s for _, s in llm.calls)


def test_withheld_when_a_passage_mixes_minors_and_sex(on):
    class Bad(FakeLLM):
        def chat(self, msgs, system="", **k):
            out = super().chat(msgs, system, **k)
            return out if out != STORY else "# T\n\nThe teen was naked in bed." + " filler" * 100
    a = writing.WritingSolver(Bad(prude=()), "m", effort="instant", adult=True).solve("an erotic story")
    assert "won't show" in a.answer


def test_writers_listed_and_found(monkeypatch):
    monkeypatch.setattr("oracle.setup.total_ram_gb", lambda: 16)
    assert "9B" in adult.writer_candidates()[0]
    assert adult.writer_model({"qwen3.5:9b", adult.WRITERS["small"][1]}) == adult.WRITERS["small"][1]
    assert adult.writer_model({"qwen3.5:9b"}) is None


def test_core_routes_explicit_story(on, monkeypatch):
    seen = {}

    class S:
        def __init__(self, llm, model, hist, eff, tok, st, adult=False, fallback=None):
            seen.update(model=model, adult=adult)

        def solve(self, q):
            return Answer("# ok", "writing", 0.8, [])
    monkeypatch.setattr(writing, "WritingSolver", S)
    monkeypatch.setattr(adult, "writer_model", lambda installed=None: "hf.co/x/abliterated:Q4_K_M")
    o = core.Oracle.__new__(core.Oracle)
    o.llm = type("L", (), {"model": "qwen3.5:9b", "available": lambda self: True})()
    o.auto_setup = False
    o._model_for_effort = lambda st: "qwen3.5:9b"
    o._collections = lambda q, st, b: (q, [], None)
    o._history = []
    a = o._creative("write", "write an erotic story", None, None)
    assert a.answer == "# ok" and seen == {"model": "hf.co/x/abliterated:Q4_K_M", "adult": True}
    assert "won't write" in o._creative("write", "an erotic story about a teen", None, None).answer
    monkeypatch.setattr("oracle.vaults.real_people", lambda q: ["Jane Doe"])
    assert "real person" in o._creative("write", "an erotic story about Jane Doe", None, None).answer
