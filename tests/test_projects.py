"""Project mode: multi-file HTML5 projects and games with bundled libraries."""
import zipfile

import pytest

from oracle import projects, setup

REPLY = '''Here you go.
```html
<!-- file: index.html -->
<!DOCTYPE html><html lang="en"><head><title>Snake</title><link rel="stylesheet" href="css/style.css">
<script src="vendor/phaser/phaser.min.js"></script></head><body><h1>Snake</h1><script type="module" src="js/game.js"></script></body></html>
```
```css
/* file: css/style.css */
body{margin:0}
```
**js/game.js**
```js
export const speed = 3;
```
```js
// file: ../../etc/passwd.js
evil()
```
- Arcade look
'''


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(projects, "export_dir", lambda: tmp_path / "out")
    (tmp_path / "out").mkdir()
    return tmp_path


def test_parses_named_files_and_refuses_escapes():
    files = projects.parse_files(REPLY)
    assert {"index.html", "css/style.css", "js/game.js"} <= set(files)
    assert all(".." not in p and not p.startswith("/") for p in files)  # a path like ../../x stays inside the project
    assert files["js/game.js"].startswith("export const speed")
    assert projects.safe_path("vendor/three/x.js") is None and projects.safe_path("a/b.exe") is None


def test_routing():
    for q in ("make a snake game", "build a 3d scene with three.js", "create a multi-file portfolio project",
              "make a platformer in phaser"):
        assert projects.wants_project(q), q
    for q in ("write a python snake game", "design a landing page", "explain what a game loop is"):
        assert not projects.wants_project(q), q
    assert projects.libs_for("a 3d racing game") == ["three"] and "chartjs" in projects.libs_for("sales dashboard")


def test_save_serve_and_export_with_libraries(home):
    files = projects.parse_files(REPLY)
    info = projects.save(files)
    assert info["libs"] == ["phaser"] and {f["path"] for f in info["files"]} >= {"index.html", "js/game.js"}
    assert projects.resolve(info["id"], "js/game.js").read_text().startswith("export")
    assert projects.resolve(info["id"], "vendor/phaser/phaser.min.js").stat().st_size > 100_000
    assert projects.resolve(info["id"], "../../secrets.json") is None
    assert projects.resolve(info["id"], ".oracle-project.json") is None
    z = projects.export_zip(info["id"])
    names = zipfile.ZipFile(z).namelist()
    assert any(n.endswith("/vendor/phaser/phaser.min.js") for n in names) and any(n.endswith("/js/game.js") for n in names)


class FakeLLM:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def available(self):
        return True

    def generate(self, prompt, system=None, model=None, temperature=0.2, on_token=None, **kw):
        self.prompts.append((system or "") + "\n" + prompt)
        return self.replies.pop(0)


def test_solve_then_change_keeps_history(home, monkeypatch):
    from oracle import creative
    monkeypatch.setattr(creative, "direct", lambda *a, **k: None)
    llm = FakeLLM([REPLY, "```js\n// file: js/game.js\nexport const speed = 5;\n```\n- faster"])
    s = projects.ProjectSolver(llm, "coder")
    a = s.solve("make a snake game with phaser")
    assert a.format == "design" and a.meta["project"]["libs"] == ["phaser"] and "Phaser 3" in llm.prompts[0]
    pid = a.meta["project"]["id"]
    out = s.change(pid, "Change requested: make it faster")
    assert out["changed"] == ["js/game.js"] and out["project"]["id"] != pid
    assert projects.load(out["project"]["id"])["js/game.js"].strip().endswith("speed = 5;")
    assert projects.load(pid)["js/game.js"].strip().endswith("speed = 3;")  # the earlier version is kept
