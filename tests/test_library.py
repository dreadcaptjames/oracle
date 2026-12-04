import json
import time

import pytest

from oracle import library, rag, setup


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(rag, "_embed", lambda *a, **k: None)  # keywords only (no Ollama here)
    monkeypatch.setattr(library, "index_soon", lambda: library._index_all())  # index right away in tests
    return tmp_path


def T(q, a):
    return {"question": q, "answer": a, "meta": {}}


def test_conversations_saved_searchable_and_private(home):
    library.save_conversation("c1", "Logo work", [T("What colours for the logo?", "We chose teal #0f766e and coral.")])
    library.save_conversation("c2", "Secret plans", [T("Tell me about the surprise party", "The party is at Lakeview "
                                                       "cabin on June 3rd.")], private=True)
    library.save_conversation("c3", "Today", [T("hi", "hello")])
    text, srcs, note = library.recall("what colours did we pick for the logo teal?", exclude="c3")
    assert "teal #0f766e" in text and srcs[0]["kind"] == "conversation" and "Logo work" in srcs[0]["title"]
    assert library.recall("surprise party lakeview cabin", exclude="c3", force=True)[0] == ""  # private: never used
    assert library.recall("teal logo colours coral", exclude="c1")[0] == ""  # the conversation itself is excluded
    library.delete_conversation("c1")
    assert library.recall("logo teal coral colours", exclude="c3", force=True)[0] == ""


def test_library_folder_and_threshold(home):
    (library.lib_dir() / "manuals").mkdir()
    (library.lib_dir() / "manuals" / "boiler.md").write_text("Boiler manual.\n\nTo reset the boiler, hold the red "
                                                            "button for ten seconds until the pressure light blinks.")
    (library.lib_dir() / "photo.jpg").write_bytes(b"\xff\xd8not text")
    library.index_soon()
    assert library.status()["files"] == 1
    text, srcs, _ = library.recall("how do I reset the boiler pressure?")
    assert "hold the red button" in text and srcs[0]["kind"] == "library"
    assert library.recall("what's the capital of France?") == ("", [], None)  # unrelated: nothing padded in
    library.set_memory(False)
    assert library.recall("reset the boiler", force=True)[0] == ""


def test_handoff_without_model_keeps_the_end(home):
    turns = [T(f"question {i}", f"answer {i}") for i in range(10)]
    brief = library.handoff("Big project", turns, llm=None)
    assert "question 9" in brief and "question 2" not in brief


def test_handoff_with_model(home):
    class LLM:
        def available(self):
            return True

        def generate(self, prompt, system="", **k):
            assert "hand-off brief" in system and "question 0" in prompt
            return "## Goal\nFinish the novel.\n## Where we left off\nChapter 3 draft done, chapter 4 next."
    assert "Chapter 3" in library.handoff("Novel", [T("question 0", "a")], LLM())


def test_recall_injected_into_chat(home, monkeypatch):
    from oracle.core import Oracle
    library.save_conversation("old", "Garden", [T("When should I plant tomatoes?", "Plant tomatoes after the last "
                                                  "frost, around mid-May in your area.")])
    o = Oracle.__new__(Oracle)
    o._conv = {"id": "new"}
    text, srcs, note = o._recall("when do I plant the tomatoes after frost?")
    assert "mid-May" in text and "Garden" in note


def test_temporary_conversations_dont_use_memory(home):
    from oracle.core import Oracle
    library.save_conversation("old", "Garden", [T("When should I plant tomatoes?", "Plant tomatoes after the last "
                                                  "frost, around mid-May in your area.")])
    o = Oracle.__new__(Oracle)
    o._conv = {"id": "tmp", "temporary": True}
    assert o._recall("when do I plant the tomatoes after frost?", force=True) == ("", [], None)
