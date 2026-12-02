import json

from oracle import attachments as att, rag, setup


def test_chunk_overlaps_and_tags_pages():
    text = "\n\n".join(f"[page {p}]\n" + " ".join(f"Sentence {p}.{i} about topic {p}." for i in range(40))
                       for p in range(1, 6))
    ch = rag.chunk(text)
    assert len(ch) > 5 and all(len(c["text"]) <= rag.CHUNK + 5 for c in ch)
    assert ch[0]["where"] == "page 1" and any(c["where"] == "page 5" for c in ch)
    assert ch[1]["text"][:30] in text[: ch[1]["pos"] + 40]


def test_bm25_prefers_the_matching_passage():
    s = rag._bm25(["warranty"], ["the garden soil", "the warranty lasts 3 years", "weather report"])
    assert s.index(max(s)) == 1


def _book(tmp_path, n=4000):
    paras = [f"Chapter {i // 100}. The village had {i} houses and a mill by the river." for i in range(n)]
    paras[3333] = "The secret treasure was buried under the old oak tree near the north gate."
    f = tmp_path / "book.txt"
    f.write_text("A Tale of Rivers by Jane Doe.\n\n" + "\n\n".join(paras))
    return f


def test_retrieve_keywords_only(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(rag, "_embed", lambda *a, **k: None)
    f = _book(tmp_path)
    ix = rag.index(f, "book.txt", att.text_of)
    text, notes = rag.retrieve([ix], "where was the treasure buried?", 6000)
    assert "old oak tree" in text and "Jane Doe" in text and len(text) < 7000
    assert "by keywords" in notes[0]
    assert list((tmp_path / "rag").glob("*.json"))  # saved for next time


def test_retrieve_by_meaning(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)

    def fake_embed(texts, prefix, progress=None):  # a toy "meaning": hidden gold ~ treasure
        return [rag._unit([1.0, 0.0] if ("treasure" in t or "hidden gold" in t) else [0.0, 1.0]) for t in texts]
    monkeypatch.setattr(rag, "_embed", fake_embed)
    ix = rag.index(_book(tmp_path), "book.txt", att.text_of)
    assert ix["vectors"] and len(ix["vectors"]) == len(ix["chunks"])
    text, notes = rag.retrieve([ix], "where is the hidden gold?", 4000)  # no shared keyword with the passage
    assert "old oak tree" in text and "meaning" in notes[0]
    again = rag.index(_book(tmp_path), "book.txt", att.text_of)  # loaded from disk
    assert len(again["vectors"]) == len(ix["vectors"])


class LLM:
    def __init__(self):
        self.calls = 0

    def generate(self, prompt, system="", **k):
        self.calls += 1
        return "notes: " + ("treasure under oak" if "oak tree" in prompt else "houses and mills")


def test_overview_reads_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(rag, "_embed", lambda *a, **k: None)
    ix = rag.index(_book(tmp_path), "book.txt", att.text_of)
    llm = LLM()
    notes, trace = rag.overview([ix], "summarise the whole book", llm, 30000)
    assert llm.calls >= 8 and "treasure under oak" in notes and "sections" in trace[0]
    assert rag.wants_overview("Summarize this book") and not rag.wants_overview("where is the treasure?")


def test_documents_block_uses_retrieval_when_too_big(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(rag, "_embed", lambda *a, **k: None)
    small = tmp_path / "note.md"
    small.write_text("Remember the north gate.")
    items = [{"kind": "document", "name": "book.txt", "path": _book(tmp_path)},
             {"kind": "document", "name": "note.md", "path": small}]
    text, notes = att.documents_block(items, "where was the treasure buried?", room=8000)
    assert "old oak tree" in text and len(text) < 9500
    text2, _ = att.documents_block(items[1:], "x", room=8000)
    assert "Remember the north gate." in text2 and "Passages" not in text2
