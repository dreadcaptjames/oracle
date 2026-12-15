import io

from oracle import attachments as att
from oracle import transcribe as tr
from oracle.core import Oracle

SEGS = [[0.0, 2.5, "Hello there."], [31.0, 33.0, "Second part."]]


def test_formats():
    assert tr.to_srt(SEGS).startswith("1\n00:00:00,000 --> 00:00:02,500\nHello there.")
    assert tr.to_vtt(SEGS).startswith("WEBVTT\n\n00:00:00.000 --> 00:00:02.500")
    assert tr.to_text(SEGS) == "[0:00] Hello there. Second part."
    assert tr.wants_transcript("transcribe this video") and tr.wants_transcript("make subtitles for this")
    assert not tr.wants_transcript("what colour is the car?")


def _oracle(tmp_path, monkeypatch):
    monkeypatch.setattr(att.setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(tr, "transcribe", lambda p, progress=None, language=None:
                        {"language": "en", "duration": 33, "model": "small", "segments": SEGS})
    o = Oracle(use_llm=False, auto_setup=True, web=False)
    o.auto_setup = True
    return o, att.save("talk.mp3", io.BytesIO(b"ID3" * 100), 300)["id"]


def test_transcribe_request_returns_the_words(tmp_path, monkeypatch):
    o, aid = _oracle(tmp_path, monkeypatch)
    a = o.ask("transcribe this", attachments=[aid])
    assert "Hello there." in a.answer and f"/api/upload/{aid}/transcript.srt" in a.answer


def test_question_about_audio_uses_the_transcript(tmp_path, monkeypatch):
    o, aid = _oracle(tmp_path, monkeypatch)
    seen = {}

    class LLM:
        model = "m"
        def available(self): return True
        def generate(self, prompt, system=None, **k):
            seen["p"] = prompt
            return "They greet you."
        def stream(self, prompt, system=None, **k):
            seen["p"] = prompt
            yield "They greet you."
    o.llm = LLM()
    a = o.ask("what is this recording about?", attachments=[aid])
    assert any("Listened to talk.mp3" in r for r in a.reasoning), (a.solver, a.reasoning)
