import json

from oracle import youtube
from oracle.youtube import find, parse_json3, parse_vtt, lines_to_text, YouTubeSolver, _times_to_links


def test_find_links():
    assert find("summarise https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10 please")[1] == "dQw4w9WgXcQ"
    assert find("https://youtu.be/dQw4w9WgXcQ?si=x")[1] == "dQw4w9WgXcQ"
    assert find("https://youtube.com/shorts/dQw4w9WgXcQ")[1] == "dQw4w9WgXcQ"
    assert find("make a video of a youtube intro") is None


def test_parsers():
    j = json.dumps({"events": [{"tStartMs": 0, "segs": [{"utf8": "hello"}]}, {"tStartMs": 65000, "segs": [{"utf8": "world"}]}]})
    assert parse_json3(j) == [(0.0, "hello"), (65.0, "world")]
    v = "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nhi <c>there</c>\n\n00:00:02.000 --> 00:00:04.000\nhi there\n"
    assert parse_vtt(v) == [(1, "hi there")]
    assert lines_to_text([(0, "a"), (40, "b"), (41, "c")]).splitlines() == ["[0:00] a b", "[0:41] c"]


def test_timestamp_links():
    assert _times_to_links("- **[1:05]** x", "U") == "- **[1:05](U&t=65s)** x"


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt, system="", temperature=0.2, **k):
        self.prompts.append(prompt)
        return "## In short\nAn SR-71 flies. [0:40]"


def test_solver(monkeypatch):
    monkeypatch.setattr(youtube, "fetch", lambda url, on_status=None: {
        "id": "dQw4w9WgXcQ", "url": url, "title": "SR-71 takeoff", "channel": "Air", "date": "20240102", "duration": 90,
        "views": 5, "likes": 1, "description": "d", "tags": [], "chapters": [(0, "Intro")], "language": "en",
        "auto_captions": True, "transcript": [(0, "engines start"), (40, "wheels up")], "thumbnail": ""})
    llm = FakeLLM()
    a = YouTubeSolver(llm).solve("what happens? https://youtu.be/dQw4w9WgXcQ")
    assert "wheels up" in llm.prompts[0] and "User's question: what happens?" in llm.prompts[0]
    assert "watch?v=dQw4w9WgXcQ&t=40s" in a.answer
    assert a.meta["knowledge"] and a.meta["research"]["brief"]
