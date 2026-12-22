import base64
import pytest
from oracle import voice


class FakeProc:
    def __init__(self):
        self.sent = []
        self.stdin = self
        self.stdout = self

    def write(self, s):
        self.sent.append(s)

    def flush(self):
        pass

    def readline(self):
        return '{"text": "what time is it", "language": "en"}'

    def poll(self):
        return None


def test_listen_uses_running_worker(monkeypatch, tmp_path):
    fake = FakeProc()
    monkeypatch.setattr(voice, "_proc", fake)
    monkeypatch.setattr(voice.transcribe, "extract_audio", lambda src, dest: dest)
    out = voice.listen_b64({"audio": base64.b64encode(b"x" * 2000).decode(), "type": "audio/ogg;codecs=opus"})
    assert out["text"] == "what time is it"
    assert '"audio"' in fake.sent[0]


def test_listen_rejects_empty():
    with pytest.raises(voice.VoiceError):
        voice.listen(b"")


def test_worker_error_is_reported(monkeypatch):
    fake = FakeProc()
    fake.readline = lambda: '{"error": "bad audio"}'
    monkeypatch.setattr(voice, "_proc", fake)
    monkeypatch.setattr(voice.transcribe, "extract_audio", lambda src, dest: dest)
    with pytest.raises(voice.VoiceError, match="bad audio"):
        voice.listen(b"y" * 2000)


def test_ui_has_voice():
    s = open("oracle/web/index.html", encoding="utf-8").read()
    assert 'id="mic"' in s and "/api/voice/listen" in s and "speechSynthesis" in s
