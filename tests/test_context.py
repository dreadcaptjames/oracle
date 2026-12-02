import json

from oracle import attachments as att
from oracle.solvers import llm as L


def make(monkeypatch, trained=131072, cap=16384):
    s = L.LocalLLMSolver(model="m")
    monkeypatch.setattr(s, "trained_context", lambda model=None: trained)
    monkeypatch.setattr(L, "memory_cap", lambda: cap)
    return s


def test_num_ctx_buckets(monkeypatch):
    s = make(monkeypatch, cap=32768)
    assert s.num_ctx(1000) == 8192
    assert s.num_ctx(10000) == 16384
    assert s.num_ctx(28000) == 32768
    assert s.num_ctx(90000) == 32768          # never above what memory allows
    assert make(monkeypatch, trained=8192, cap=32768).num_ctx(20000) == 8192  # nor above what the model knows


def test_fit_prompt_keeps_start_and_end():
    p = "SETUP " + "x" * 100000 + " QUESTION?"
    out = L.fit_prompt(p, 4000)
    assert out.startswith("SETUP") and out.endswith("QUESTION?") and len(out) <= 4000 * L.CHARS_PER_TOKEN
    assert L.fit_prompt("short", 4000) == "short"


class FakeResp:
    def __init__(self, body):
        self.body = body

    def read(self):
        return json.dumps(self.body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_generate_and_chat_stay_within_memory(monkeypatch):
    s = make(monkeypatch, cap=16384)
    sent = []

    def fake_open(req, timeout=0):
        sent.append(json.loads(req.data))
        return FakeResp({"response": "ok", "message": {"content": "ok"}})
    monkeypatch.setattr(L.urllib.request, "urlopen", fake_open)
    s.generate("A" * 200000 + " what?")
    p = sent[-1]
    assert p["options"]["num_ctx"] == 16384
    assert L.tokens(p["prompt"]) + L.tokens(p["system"]) + L.REPLY_ROOM <= 16384 and p["prompt"].endswith("what?")
    msgs = [{"role": "user", "content": "old " * 20000}, {"role": "assistant", "content": "a"},
            {"role": "user", "content": "latest question"}]
    s.chat(msgs)
    c = sent[-1]
    assert c["messages"][-1]["content"] == "latest question" and len(c["messages"]) < 4
    assert c["options"]["num_ctx"] == 8192


def test_documents_respect_room(tmp_path, monkeypatch):
    from oracle import setup
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    f = tmp_path / "big.txt"
    f.write_text("\n\n".join(f"paragraph {i} " + "word " * 60 for i in range(3000)))
    items = [{"kind": "document", "name": "big.txt", "path": f}]
    text, notes = att.documents_block(items, "paragraph 2500", room=20000)
    assert len(text) < 22000 and "paragraph 2500" in text and any("Searched" in n for n in notes)
