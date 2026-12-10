from oracle.solvers import music as m


class FakeLLM:
    def __init__(self, outs): self.outs = list(outs)
    def available(self): return True
    def generate(self, prompt, system=None, temperature=0.2): return self.outs.pop(0)


def test_lyricist_rewrites_then_polishes():
    good = "[verse]\nThe kettle sings at 3 a.m.\nYour coat still on the hook\n\n[chorus]\nPaper boats\nPaper boats\n\n[bridge]\nThe harbour lights go out one by one tonight"
    better = good.replace("kettle", "radiator")
    assert m.write_lyrics(FakeLLM([good, better]), "song", "[verse]\nx") == better


def test_lyricist_keeps_draft_on_refusal():
    assert m.write_lyrics(FakeLLM(["I'm sorry, I can't.", "nope"]), "song", "[verse]\nx") == "[verse]\nx"
