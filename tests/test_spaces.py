import pytest

from oracle import conversation, library, setup, spaces


@pytest.fixture
def data(monkeypatch, tmp_path):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(library, "index_soon", lambda: None)
    monkeypatch.setitem(conversation.REQUEST, "space", None)
    return tmp_path


def test_save_list_delete(data):
    s = spaces.save(None, "  Novel   draft ", "Use British English.")
    assert s["name"] == "Novel draft" and s["id"].startswith("p")
    spaces.save(s["id"], "Novel", "Use British English. Mara is the hero.")
    assert [x["name"] for x in spaces.listing()] == ["Novel"]
    assert "Mara" in spaces.instructions(s["id"])
    with pytest.raises(ValueError):
        spaces.save(None, "  ", "x")
    assert spaces.delete(s["id"]) and spaces.listing() == []
    assert not spaces.delete(s["id"])


def test_instructions_open_every_chat(data):
    s = spaces.save(None, "Novel", "Always answer in British English.")
    hist = [{"question": f"q{i}", "answer": "a" * 3000} for i in range(40)]
    assert not any("British" in m["content"] for m in conversation.messages(hist, 20000))
    conversation.REQUEST["space"] = s["id"]
    msgs = conversation.messages(hist, 20000)
    assert "Always answer in British English." in msgs[0]["content"] and msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"


def test_memory_stays_inside_projects(data):
    turns = [{"question": "q", "answer": "a"}]
    library.save_conversation("plain", "Plain", turns)
    library.save_conversation("inA", "In A", turns, space="pA")
    library.save_conversation("inB", "In B", turns, space="pB")
    names = lambda sp: sorted(p.stem for p, _, k in library.sources(space=sp) if k == "conversation")
    assert names(None) == ["plain"]
    assert names("pA") == ["inA"]
    assert {c["id"]: c["space"] for c in library.list_conversations()} == {"plain": None, "inA": "pA", "inB": "pB"}
