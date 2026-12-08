"""Deep research interprets its findings and leaves a knowledge brief the rest of the conversation uses."""
from oracle import conversation as conv
from oracle import research, search
from oracle.research import DeepResearch


class FakeLLM:
    model = "fake"

    def __init__(self):
        self.calls = []

    def available(self):
        return True

    def generate(self, prompt, system=None, model=None, temperature=0.2, on_token=None, **kw):
        self.calls.append((system, prompt))
        if system == research.PLAN_SYSTEM:
            return '{"goal": "how birds fly", "subquestions": ["wings?"], "queries": ["bird flight"]}'
        if system == research.GAPS_SYSTEM:
            return '{"done": true, "queries": []}'
        if system == research.NOTES_SYSTEM:
            return "Feathers: hollow shafts; the barn swallow has a deeply forked blue-black tail."
        if system == research.ANALYZE_SYSTEM:
            return "ANALYSIS: lift comes from wing camber [1]; the evidence is strong."
        if system == research.REPORT_SYSTEM:
            return "# Bird flight\n## Executive summary\nWings make lift [1]."
        if system == research.BRIEF_SYSTEM:
            return "Topic: bird flight\n- Barn swallow: forked blue-black tail, rusty throat [1]"
        if system == conv.INFORM_SYSTEM:
            return "A barn swallow with a forked blue-black tail and rusty throat, flying"
        return ""


def fake_search(q, on_status=None, n_results=6, n_read=3):
    return {"sources": [{"title": "Flight", "url": "https://ex.org/a", "text": "birds fly with wings " * 20}]}


def run(monkeypatch, knowledge=""):
    monkeypatch.setattr(search, "research", fake_search)
    llm = FakeLLM()
    return llm, DeepResearch(llm, "fake").run("research how birds fly", knowledge)


def test_report_is_written_from_an_interpretation_of_the_evidence(monkeypatch):
    llm, a = run(monkeypatch)
    report_prompt = next(p for s, p in llm.calls if s == research.REPORT_SYSTEM)
    assert "ANALYSIS: lift comes from wing camber" in report_prompt
    assert any("Analyst's notes" in t for t in a.reasoning)


def test_research_keeps_a_brief_without_citations(monkeypatch):
    _, a = run(monkeypatch)
    r = a.meta["research"]
    assert r["brief"].startswith("Topic: bird flight") and "[1]" not in r["brief"]
    assert a.meta["knowledge"] is True


def test_new_research_builds_on_earlier_research(monkeypatch):
    llm, _ = run(monkeypatch, "Topic: bird song\n- earlier facts")
    plan = next(p for s, p in llm.calls if s == research.PLAN_SYSTEM)
    assert "earlier facts" in plan


def turn(brief, on=True):
    meta = {"research": {"brief": brief}}
    if not on:
        meta["knowledge"] = False
    return {"question": "research birds", "answer": "long report", "format": "markdown", "meta": meta}


def test_knowledge_collects_research_and_respects_the_switch():
    h = [turn("Topic: birds"), {"question": "hi", "answer": "hello"}, turn("Topic: hidden", on=False)]
    k = conv.knowledge(h)
    assert "Topic: birds" in k and "hidden" not in k


def test_creative_requests_draw_on_the_research():
    llm = FakeLLM()
    out = conv.inform("animate a swallow flying", [turn("Topic: birds")], llm)
    assert "forked blue-black tail" in out
    assert conv.inform("animate a swallow", [], llm) == "animate a swallow"


def test_research_that_scrolled_away_is_still_in_the_messages():
    h = [turn("Topic: birds, the key facts")] + [{"question": f"q{i}", "answer": "x" * 3000} for i in range(20)]
    msgs = conv.messages(h, limit_chars=10000)
    assert any("Topic: birds, the key facts" in m["content"] for m in msgs)


def test_image_requests_are_informed(monkeypatch):
    from oracle.core import Oracle
    o = Oracle.__new__(Oracle)
    o.llm, o._history = FakeLLM(), [turn("Topic: birds")]
    seen = {}
    import oracle.solvers.image as im
    monkeypatch.setattr(im.ImageSolver, "solve", lambda self, q, **kw: seen.setdefault("q", q))
    monkeypatch.setattr(im.ImageSolver, "__init__", lambda self, llm: None)
    o._image("a swallow", lambda m: None)
    assert "forked blue-black tail" in seen["q"]
