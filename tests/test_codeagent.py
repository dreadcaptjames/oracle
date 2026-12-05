import json
import sys
import threading

import pytest

from oracle import codeagent as ca, codespace as cs, jobs, setup


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path / "data")
    (tmp_path / "data").mkdir()
    proj = tmp_path / "proj"
    (proj / "src").mkdir(parents=True)
    (proj / "src" / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (proj / "test_calc.py").write_text("from src.calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    (proj / "src" / "__init__.py").write_text("")
    return cs.open_local(str(proj))["id"]


class ScriptedLLM:
    """Plays back a list of tool calls, recording what it was shown."""
    def __init__(self, actions):
        self.actions, self.seen = list(actions), []

    def chat(self, msgs, system="", **k):
        self.seen.append(msgs[-1]["content"])
        a = self.actions.pop(0)
        return a if isinstance(a, str) else "Sure.\n```json\n" + json.dumps(a) + "\n```"


def test_parse_action():
    assert ca.parse_action('{"tool": "read", "path": "a.py"}')["path"] == "a.py"
    assert ca.parse_action('I will look.\n```json\n{"tool":"list","path":"src"}\n```')["tool"] == "list"
    assert ca.parse_action('{"tool":"edit","path":"x","old":"a {b}","new":"c \\"}\\" d"}')["new"] == 'c "}" d'
    assert ca.parse_action("no json here") is None


@pytest.mark.skipif(sys.platform == "win32", reason="uses a POSIX python command line")
def test_fix_a_bug_end_to_end(ws, monkeypatch):
    ca.set_settings(ws, auto_run=True)
    events = []
    llm = ScriptedLLM([
        {"tool": "search", "pattern": "def add"},
        {"tool": "read", "path": "src/calc.py"},
        {"tool": "edit", "path": "src/calc.py", "old": "return a - b", "new": "return a + b"},
        {"tool": "run", "command": f"{sys.executable} -c \"from src.calc import add; print(add(2, 3))\""},
        {"tool": "done", "summary": "Fixed `add` (it subtracted)."}])
    jobs.begin()
    try:
        res = ca.run(ws, "fix add", llm, "m", lambda k, d: events.append((k, d)))
    finally:
        jobs.end()
    assert res["summary"].startswith("Fixed") and res["changed"] == ["src/calc.py"] and res["steps"] == 5
    assert "src/calc.py:1" in llm.seen[1] and "return a - b" in llm.seen[2] and "exit code 0\n5" in llm.seen[4]
    ch = ca.changes(ws)
    assert ch[0]["status"] == "modified" and ch[0]["plus"] == 1 and ch[0]["minus"] == 1
    assert ca.runs(ws)[-1]["code"] == 0
    ca.undo(ws, "src/calc.py")
    assert "a - b" in (cs.safe_path(cs.get(ws), "src/calc.py")).read_text() and ca.changes(ws) == []


def test_new_file_keep_and_undo(ws):
    t = ca.Tools(ws, lambda *a: None)
    assert t.write("src/new.py", "x = 1\n").startswith("wrote")
    assert ca.changes(ws)[0]["status"] == "added"
    ca.undo(ws)
    assert not (cs.safe_path(cs.get(ws), "src/new.py")).exists()
    t.write("src/new.py", "x = 2\n")
    ca.keep(ws)
    assert ca.changes(ws) == [] and (cs.safe_path(cs.get(ws), "src/new.py")).read_text() == "x = 2\n"


def test_edits_must_match_and_stay_inside(ws):
    t = ca.Tools(ws, lambda *a: None)
    assert "wasn't found" in t.edit("src/calc.py", "return a * b", "x")
    assert t.edit("src/calc.py", "", "x").startswith("error")
    with pytest.raises(cs.CodeError):
        t.write("../escape.py", "bad")
    with pytest.raises(cs.CodeError):
        t.write(".git/config", "bad")
    assert ca.changes(ws) == []


@pytest.mark.skipif(sys.platform == "win32", reason="uses a POSIX command")
def test_commands_wait_for_approval(ws):
    got = []

    def emit(kind, data):
        got.append((kind, data))
        if kind == "approve":  # the user answers from the page
            threading.Timer(0.2, ca.answer_approval, [data["id"], False]).start()
    t = ca.Tools(ws, emit)
    jobs.begin()
    try:
        out = t.run("echo should-not-run")
    finally:
        jobs.end()
    assert "declined" in out and got[0][0] == "approve" and not ca.runs(ws)

    def emit2(kind, data):
        if kind == "approve":
            threading.Timer(0.1, ca.answer_approval, [data["id"], True, True]).start()
    jobs.begin()
    try:
        assert "hello" in ca.Tools(ws, emit2).run("echo hello")
    finally:
        jobs.end()
    assert ca.settings(ws)["auto_run"] is True  # "always allow" remembered for this project


def test_gives_up_on_unparseable_replies(ws):
    llm = ScriptedLLM(["blah", "still prose", "no tools"])
    res = ca.run(ws, "do it", llm, "m", lambda *a: None)
    assert "tool format" in res["summary"] and res["steps"] == 0


def test_new_projects_from_a_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path / "data")
    (tmp_path / "data").mkdir()
    assert cs.name_for("Can you make me a browser snake game?") == "browser-snake-game"
    assert cs.name_for("build a Python script that renames photos by date") == "python-script-renames"
    a = cs.new_project("snake")
    (cs.safe_path(a, "") / "x.txt").write_text("1")
    b = cs.new_project("snake")
    assert b["name"] == "snake-2" and a["path"] != b["path"]  # never reuses a project that has files
    assert ca.is_empty(b["id"])
    llm = ScriptedLLM([{"tool": "write", "path": "index.html", "content": "<h1>hi</h1>"},
                       {"tool": "done", "summary": "built"}])
    systems = []
    orig = llm.chat
    llm.chat = lambda msgs, system="", **k: systems.append(system) or orig(msgs, system, **k)
    res = ca.run(b["id"], "make a page", llm, "m", lambda *x: None)
    assert "NEW (OR EMPTY) PROJECT" in systems[0] and res["changed"] == ["index.html"]
    llm2 = ScriptedLLM([{"tool": "done", "summary": "ok"}])
    systems.clear()
    orig2 = llm2.chat
    llm2.chat = lambda msgs, system="", **k: systems.append(system) or orig2(msgs, system, **k)
    ca.run(b["id"], "tweak it", llm2, "m", lambda *x: None)
    assert "NEW (OR EMPTY) PROJECT" not in systems[0]  # an existing project gets the careful-edit instructions
    assert cs.preview_entry(b["id"]) == "index.html"
    data, ctype = cs.raw(b["id"], "index.html")
    assert data == b"<h1>hi</h1>" and ctype == "text/html"
    with pytest.raises(cs.CodeError):
        cs.raw(b["id"], "../../secret")
