import io
import json
import os
import sys
import zipfile

import pytest

from oracle import codespace as cs, connections, setup


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path / "data")
    (tmp_path / "data").mkdir()
    return tmp_path


def make_project(p):
    (p / "src").mkdir(parents=True)
    (p / "src" / "app.py").write_text("print('hi')\n")
    (p / "README.md").write_text("# Demo\n")
    (p / "node_modules" / "x").mkdir(parents=True)
    (p / "node_modules" / "x" / "big.js").write_text("junk")
    (p / "logo.png").write_bytes(b"\x89PNG\0\0\0binary")
    return p


def test_local_project_tree_and_files(home):
    proj = make_project(home / "work" / "demo")
    w = cs.open_local(str(proj))
    t = cs.tree(w["id"])
    paths = [f["path"] for f in t["files"]]
    assert "src/app.py" in paths and "README.md" in paths and not any("node_modules" in p for p in paths)
    assert cs.read(w["id"], "src/app.py")["lang"] == "python"
    assert cs.read(w["id"], "logo.png")["binary"] is True
    assert [x["id"] for x in cs.workspaces()] == [w["id"]]


def test_nothing_outside_the_project_can_be_read(home):
    proj = make_project(home / "work" / "demo")
    (home / "secret.txt").write_text("password")
    w = cs.open_local(str(proj))
    for bad in ("../../secret.txt", "/etc/passwd", "src/../../../secret.txt"):
        with pytest.raises(cs.CodeError):
            cs.read(w["id"], bad)
    if sys.platform != "win32":
        os.symlink(home / "secret.txt", proj / "link.txt")
        with pytest.raises(cs.CodeError):
            cs.read(w["id"], "link.txt")
        assert "link.txt" not in [f["path"] for f in cs.tree(w["id"])["files"]]


def test_refuses_home_and_drives(home, monkeypatch):
    with pytest.raises(cs.CodeError):
        cs.open_local("/")
    with pytest.raises(cs.CodeError):
        cs.open_local(str(home / "nope"))


def test_new_project_and_close(home):
    w = cs.new_project("My Game!")
    assert w["name"] == "My-Game" and os.path.isdir(w["path"])
    cs.close(w["id"], delete=True)
    assert not os.path.isdir(w["path"]) and cs.workspaces() == []


def test_github_without_git_uses_the_api(home, monkeypatch):
    monkeypatch.setattr(cs, "git", lambda: None)
    monkeypatch.setattr(connections, "gh_token", lambda: "tok")
    calls = []

    def fake_gh(method, path, payload=None):
        calls.append(path)
        if path == "/repos/me/site":
            return {"default_branch": "main", "private": True}
        if path.startswith("/repos/me/site/commits/"):
            return {"sha": "abc123"}
        raise AssertionError(path)
    monkeypatch.setattr(connections, "_gh", fake_gh)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("me-site-abc123/index.html", "<h1>hi</h1>")
        z.writestr("me-site-abc123/js/app.js", "console.log(1)")
        z.writestr("me-site-abc123/../evil.txt", "no")

    class Resp:
        def read(self):
            return buf.getvalue()
    seen = {}
    monkeypatch.setattr(cs.urllib.request, "urlopen", lambda req, timeout=0: seen.update(h=req.headers) or Resp())
    w = cs.open_github("me/site")
    assert w["mode"] == "api" and w["base"] == "abc123" and w["private"] is True
    files = [f["path"] for f in cs.tree(w["id"])["files"]]
    assert sorted(files) == ["index.html", "js/app.js"]
    assert seen["h"]["Authorization"] == "Bearer tok"
    assert not (home / "data" / "code" / "github" / "me" / "evil.txt").exists()


def test_repo_names_are_checked(home, monkeypatch):
    monkeypatch.setattr(connections, "gh_token", lambda: "tok")
    for bad in ("me", "me/site; rm -rf /", "../x/y"):
        with pytest.raises(cs.CodeError):
            cs.open_github(bad)
