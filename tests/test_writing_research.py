import json

from oracle import research, writing


class FakeLLM:
    model = "fake"

    def __init__(self, replies):
        self.replies, self.calls = replies, []

    def _next(self, prompt, system):
        self.calls.append((system[:30], prompt[:60]))
        for key, val in self.replies:
            if key in system:
                return val(prompt) if callable(val) else val
        return ""

    def chat(self, msgs, system=None, temperature=0.7, on_token=None, model=None):
        out = self._next(msgs[-1]["content"], system or "")
        if on_token:
            on_token(out)
        return out

    def generate(self, prompt, system=None, model=None, temperature=0.2, on_token=None):
        out = self._next(prompt, system or "")
        if on_token:
            on_token(out)
        return out


def test_routing():
    assert writing.wants_writing("write a short story about a dragon")
    assert writing.wants_writing("Write me a sonnet for my wife")
    assert not writing.wants_writing("write a python function to sort")
    assert writing.wants_lyrics("write song lyrics about summer")
    assert writing.wants_lyrics("help me with songwriting for a breakup song")
    assert not writing.wants_writing("write song lyrics about summer")
    assert research.wants_research("do deep research on solid-state batteries")
    assert not research.wants_research("what is the capital of France")


def test_form_checks():
    assert writing.form_checks("haiku", "An old silent pond\nA frog jumps into the pond\nSplash! Silence again") == []
    assert writing.form_checks("haiku", "one\ntwo") != []
    assert "14 lines" in writing.form_checks("sonnet", "a\nb\nc")[0]
    assert writing.cliche_hits("my broken heart") == ["broken heart"]


def test_writing_solver_revises():
    llm = FakeLLM([("You are an editor briefing", json.dumps({"form": "short story", "length_words": 500})),
                   ("You are a demanding editor", json.dumps({"verdict": "good", "issues": ["sharper ending"]})),
                   ("You are an accomplished writer", lambda p: "# Revised\n\nBetter." if "Editor's notes" in p
                    else ("1. beats" if "Plan the piece" in p else "# Draft\n\nText."))])
    toks = []
    a = writing.WritingSolver(llm, effort="think", on_token=toks.append).solve("write a short story about rain")
    assert a.answer.startswith("# Revised")
    assert toks and toks[-1].startswith("# Revised")
    assert a.meta["writing"]["form"] == "short story"


LYR = """# Paper Boats

[Verse 1]
I folded every letter into paper boats
And watched them drift away

[Chorus]
Sail on, sail on
Paper boats

[Verse 2]
You kept the one I never wrote
It's sinking in the bay

[Chorus]

## Chords
Key G, 92 BPM. Verse: G – Em – C – D
"""


def test_lyrics_and_singable():
    assert "[chorus]\nSail on, sail on\nPaper boats" in writing.singable(LYR).split("[verse]")[-1]
    assert "Chords" not in writing.singable(LYR)
    llm = FakeLLM([("You are a hit songwriter", json.dumps({"title": "Paper Boats", "genre": "folk", "bpm": 92})),
                   ("You are a demanding editor", json.dumps({"verdict": "excellent", "issues": []})),
                   ("You are a professional lyricist", LYR)])
    a = writing.LyricsSolver(llm, effort="think").solve("write song lyrics about letters")
    assert a.meta["song"]["title"] == "Paper Boats" and "folk" in a.meta["song"]["tags"]


def test_deep_research(monkeypatch):
    from oracle import search
    pages = {"q1": [{"title": "A", "url": "http://a", "text": "alpha facts"}],
             "q2": [{"title": "B", "url": "http://b", "text": "beta facts"}]}
    monkeypatch.setattr(search, "research", lambda q, *a, **k: {"sources": pages.get(q, [])})
    llm = FakeLLM([("You are a research lead", json.dumps({"goal": "g", "subquestions": ["s"], "queries": ["q1"]})),
                   ("You review research", json.dumps({"done": False, "queries": ["q2"]})),
                   ("Extract what", "notes"),
                   ("You are a senior research", "# Report\n\nAlpha [1], beta [2], ghost [9].")])
    a = research.DeepResearch(llm, effort="instant").run("deep research on x")
    assert a.meta["cited"] == [1, 2] and len(a.meta["sources"]) == 2
    assert "[9]" not in a.answer
