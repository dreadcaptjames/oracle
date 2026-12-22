import json
import sys
import threading

import pytest

from oracle import codeagent as ca, codespace as cs, jobs, setup


@pytest.fixture(autouse=True)
def no_browser(monkeypatch):
    from oracle import codecheck
    monkeypatch.setattr(codecheck, "browser", lambda base, entry, progress=None: ([], None))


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


def test_plain_words_are_a_reply_to_the_user(ws):
    llm = ScriptedLLM(["Sure! Do you want it in Python or JavaScript?"])
    res = ca.run(ws, "make a game", llm, "m", lambda *a: None)
    assert res["reply"] and "Python or JavaScript" in res["summary"] and res["changed"] == []


def test_the_agent_talks_while_it_works_and_writes_a_reply(ws):
    events = []
    llm = ScriptedLLM([{"tool": "write", "path": "notes.txt", "content": "hi", "say": "I'll start with a notes file."},
                       {"tool": "done", "summary": "wrote notes"}])
    res = ca.run(ws, "make notes", llm, "m", lambda *e: events.append(e))
    assert ("say", "I'll start with a notes file.") in events and res["said"] == ["I'll start with a notes file."]
    llm2 = ScriptedLLM(["I made a notes file for you.\n\n**What's in it**\n- notes.txt: your notes\n"
                        "NEXT: Add dates | Sort the notes | Add a search box"])
    out = ca.compose(llm2, "m", "make notes", res)
    assert out["text"].startswith("I made a notes file") and "NEXT" not in out["text"]
    assert out["suggestions"] == ["Add dates", "Sort the notes", "Add a search box"]
    broken = ScriptedLLM([""])
    assert ca.compose(broken, "m", "make notes", res)["text"] == res["summary"]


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
    res = ca.run(b["id"], "make a page", llm, "m", lambda *x: None, effort="instant")
    assert "NEW (OR EMPTY) PROJECT" in systems[0] and res["changed"] == ["css/base.css", "index.html"]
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


def test_done_is_refused_until_the_checks_pass(tmp_path, monkeypatch):
    from oracle import codecheck
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path / "data")
    (tmp_path / "data").mkdir()
    b = cs.new_project("page")
    tried = []
    monkeypatch.setattr(codecheck, "browser", lambda base, entry, progress=None: tried.append(entry) or (
        ["index.html in the browser: uncaught ReferenceError: boom is not defined"]
        if "boom()" in (base / "index.html").read_text() else [], None))
    llm = ScriptedLLM([
        {"tool": "write", "path": "index.html", "content": "<h1>hi</h1><script src=app.js></script><script>boom()</script>"},
        {"tool": "write", "path": "m.py", "content": "def f(:\n    pass\n"},
        {"tool": "done", "summary": "built"},
        {"tool": "write", "path": "app.js", "content": "console.log(1)"},
        {"tool": "write", "path": "m.py", "content": "def f():\n    return 1\n"},
        {"tool": "edit", "path": "index.html", "old": "<script>boom()</script>", "new": ""},
        {"tool": "done", "summary": "built, for real"}])
    res = ca.run(b["id"], "make a page", llm, "m", lambda *x: None, effort="instant")
    problems = llm.seen[3]
    assert "app.js" in problems and "m.py:1" in problems and "boom is not defined" in problems
    assert res["summary"].startswith("built, for real") and "**Checked:**" in res["summary"] and res["checks"]["ok"]
    assert tried == ["index.html", "index.html"]


def test_static_checks_catch_placeholders_and_bad_json(tmp_path):
    from oracle import codecheck
    (tmp_path / "a.py").write_text("def go():\n    # TODO: implement\n    pass\n")
    (tmp_path / "c.json").write_text("{bad")
    (tmp_path / "s.css").write_text("body{background:url('bg.png')}")
    out = codecheck.static(tmp_path, ["a.py", "c.json", "s.css"])
    assert any("a.py:2: unfinished" in i for i in out) and any("c.json" in i for i in out)
    assert any("bg.png" in i for i in out)


def test_projects_are_tested_and_fixed(tmp_path, monkeypatch):
    from oracle import codecheck, projects
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path / "data")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(codecheck, "browser", lambda base, entry, progress=None: (
        ["index.html in the browser: uncaught TypeError: x is null"] if "BUG" in (base / "index.html").read_text() else [], None))

    class LLM:
        n = 0
        def generate(self, prompt, **k):
            LLM.n += 1
            body = "<h1>game BUG</h1>" if LLM.n == 1 else "<h1>game</h1>"
            return f"index.html\n```html\n{body}\n```"
    ps = projects.ProjectSolver(LLM(), "m")
    pid = projects.save({"index.html": "<h1>game BUG</h1>"})["id"]
    new, res, notes = ps.verify(pid, "make a game")
    assert res["ok"] and new != pid and "BUG" not in projects.load(new)["index.html"] and notes
