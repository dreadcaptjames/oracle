import json
from oracle.solvers import refused
from oracle.solvers.video import VideoSolver


class Fake:
    def __init__(self, out): self.out = out
    def available(self): return True
    def generate(self, *a, **k): return self.out


def test_refused_words():
    assert refused("I'm sorry, but I can't create that content.")
    assert refused("This prompt is inappropriate and I will not generate it")
    assert not refused("a woman in a red dress dancing on a beach at sunset, slow pan")


def test_video_falls_back_to_user_words():
    v = VideoSolver(Fake(json.dumps({"prompt": "I cannot generate this inappropriate request."})))
    assert v._json("s", "a dancer on a beach") == {}
    v = VideoSolver(Fake(json.dumps({"prompt": "a dancer spinning on a beach, warm light"})))
    assert v._json("s", "a dancer on a beach")["prompt"].startswith("a dancer")
