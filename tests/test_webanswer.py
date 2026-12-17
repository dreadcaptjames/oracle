"""Web answers that reason: opinions that commit, how-tos that research until complete."""
from oracle import search, webanswer
from oracle.core import Oracle
from oracle.solvers import llm as llm_mod


def test_intent():
    assert webanswer.intent("what is the best restaurant in Seattle?") == "opinion"
    assert webanswer.intent("which GPU should I buy for 1440p gaming") == "opinion"
    assert webanswer.intent("give me step by step instructions to install Steam on Linux") == "howto"
    assert webanswer.intent("how do I enable multilib on Arch") == "howto"
    assert webanswer.intent("when did the Space Needle open?") == "fact"


def test_howto_prompt_targets_this_computer():
    p = webanswer.system_prompt("howto")
    assert "ONE command per" in p and "{system}" not in p and webanswer.system_context() in p


SOURCES = [{"n": 1, "title": "Eater Seattle 38", "url": "https://seattle.eater.com/x", "text": "Canlis ...", "snippet": ""},
           {"n": 2, "title": "Seattle Times critics", "url": "https://seattletimes.com/x", "text": "Canlis ...", "snippet": ""}]


class Model(llm_mod.LocalLLMSolver):
    def __init__(self, replies):
        super().__init__(model="m")
        self.replies, self.calls = list(replies), []

    def available(self):
        return True

    def _gen(self, prompt, temperature, on_token=None, system=llm_mod.SYSTEM, model=None, images=None, max_tokens=None):
        self.calls.append(system)
        return self.replies.pop(0)

    def generate(self, prompt, system=llm_mod.SYSTEM, model=None, temperature=0.2, on_token=None, images=None):
        self.calls.append(system)
        return self.replies.pop(0)


def test_opinion_commits_and_keeps_the_whole_answer():
    m = Model(["**My pick: Canlis** — the consensus fine-dining choice [1][2].\n### Why\n- Both critics [1][2]\n"
               "FINAL ANSWER: Canlis"])
    a = m.solve("what is the best restaurant in Seattle?", sources=SOURCES, web_kind="opinion")
    assert a.answer.startswith("**My pick: Canlis**") and "FINAL ANSWER" not in a.answer
    assert "COMMIT" in m.calls[0] and a.meta["final"] == "Canlis" and a.meta["cited"] == [1, 2]


def test_research_continues_until_the_gaps_are_filled(monkeypatch):
    calls = []

    def fake_research(q, on_status=None, n_results=6, n_read=3):
        calls.append(q)
        return {"provider": "DuckDuckGo", "sources": [{"n": 1, "title": q, "url": f"https://x/{len(calls)}",
                                                       "snippet": "s", "text": "t"}]}
    monkeypatch.setattr(search, "research", fake_research)
    m = Model(['{"enough": false, "queries": ["steam arch multilib"]}', '{"enough": true, "queries": []}'])
    out = webanswer.deepen("install steam on cachyos", fake_research("install steam on cachyos"), m, rounds=3)
    assert calls == ["install steam on cachyos", "steam arch multilib"] and out["rounds"] == 1
    assert [s["n"] for s in out["sources"]] == [1, 2]


def test_oracle_uses_the_howto_writer(monkeypatch):
    monkeypatch.setattr(search, "research", lambda q, on_status=None, n_results=6, n_read=3, **k: {
        "provider": "DuckDuckGo", "sources": [dict(SOURCES[0], title="Steam - ArchWiki")]})
    o = Oracle(use_llm=False, web=True)
    o.llm = Model(['{"enough": true}', "### Steps\n1. **Install** [1]\n\n```bash\nsudo pacman -S steam\n```\nFINAL ANSWER: done"])
    a = o.ask("step by step instructions to install steam on linux")
    assert "```bash\nsudo pacman -S steam\n```" in a.answer and a.meta["web_kind"] == "howto"
