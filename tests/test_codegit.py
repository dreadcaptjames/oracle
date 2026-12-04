import json
import shutil
import subprocess
from pathlib import Path

import pytest

from oracle import codegit, codespace as cs, connections, setup

needs_git = pytest.mark.skipif(not shutil.which("git"), reason="needs git")


def g(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "no-global-gitconfig"))  # this machine's git identity
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path / "data")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(connections, "gh_token", lambda: "tok")
    return tmp_path


@needs_git
def test_git_commit_push_and_pull_request(home, monkeypatch):
    origin = home / "origin.git"
    g("init", "--bare", "-q", "-b", "main", str(origin))
    seed = home / "seed"
    g("clone", "-q", str(origin), str(seed))
    (seed / "app.py").write_text("print('v1')\n")
    g("-c", "user.name=t", "-c", "user.email=t@t", "add", "-A", cwd=seed)
    g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init", cwd=seed)
    g("push", "-q", "origin", "HEAD:main", cwd=seed)
    work = home / "data" / "code" / "github" / "me" / "app"
    g("clone", "-q", str(origin), str(work))
    w = cs._register("gh-me-app", kind="github", repo="me/app", branch="main", path=str(work), mode="git", base="",
                     name="me/app")
    (work / "app.py").write_text("print('v2')\n")
    (work / "new.py").write_text("x = 1\n")
    st = codegit.status(w["id"])
    assert {f["path"]: f["status"] for f in st["files"]} == {"app.py": "modified", "new.py": "added"}
    prs = []

    def fake_gh(method, path, payload=None):
        if path == "/user":
            return {"login": "me", "id": 7, "name": "Me"}
        if method == "POST" and path == "/repos/me/app/pulls":
            prs.append(payload)
            return {"number": 3, "html_url": "https://github.com/me/app/pull/3"}
        raise AssertionError(path)
    monkeypatch.setattr(connections, "_gh", fake_gh)
    with pytest.raises(cs.CodeError):
        codegit.publish(w["id"], "main", "nope")  # never the main branch
    out = codegit.publish(w["id"], "oracle/v2", "Print v2\n\nBody", pr=True, title="Print v2", body="Why")
    assert out["pr_number"] == 3 and out["branch"] == "oracle/v2" and out["files"] == 2
    assert "oracle/v2" in g("branch", "--list", cwd=origin)
    assert "Print v2" in g("log", "-1", "--format=%B", "oracle/v2", cwd=origin)
    assert g("log", "-1", "--format=%ae", "oracle/v2", cwd=origin).strip() == "7+me@users.noreply.github.com"
    assert prs[0]["head"] == "oracle/v2" and prs[0]["base"] == "main" and "Why" in prs[0]["body"]
    assert "tok" not in (work / ".git" / "config").read_text()  # the token is never stored
    assert codegit.status(w["id"])["files"] == []


def test_api_commit_without_git(home, monkeypatch):
    work = home / "data" / "code" / "github" / "me" / "site"
    work.mkdir(parents=True)
    (work / "index.html").write_text("<h1>v1</h1>")
    (work / "old.css").write_text("a{}")
    w = cs._register("gh-me-site", kind="github", repo="me/site", branch="main", path=str(work), mode="api",
                     base="base1", name="me/site")
    codegit.save_manifest(w, "base1", "main")
    (work / "index.html").write_text("<h1>v2</h1>")
    (work / "old.css").unlink()
    (work / "js").mkdir()
    (work / "js" / "app.js").write_text("1")
    st = codegit.status(w["id"])
    assert {f["path"]: f["status"] for f in st["files"]} == {"index.html": "modified", "js/app.js": "added",
                                                             "old.css": "deleted"}
    calls = []

    def fake_gh(method, path, payload=None):
        calls.append((method, path, payload))
        if path.startswith("/repos/me/site/git/ref/heads/"):
            raise connections.ConnectionError_("Not Found (HTTP 404)")
        if path == "/repos/me/site/git/commits/base1":
            return {"tree": {"sha": "tree1"}}
        if path == "/repos/me/site/git/blobs":
            return {"sha": f"blob{len(calls)}"}
        if path == "/repos/me/site/git/trees":
            return {"sha": "tree2"}
        if path == "/repos/me/site/git/commits":
            return {"sha": "commit2abcdef"}
        if path in ("/repos/me/site/git/refs", "/repos/me/site/pulls"):
            return {"number": 9, "html_url": "u"}
        raise AssertionError(path)
    monkeypatch.setattr(connections, "_gh", fake_gh)
    out = codegit.publish(w["id"], "oracle/site-v2", "Site v2", pr=True)
    tree = next(p for m, path, p in calls if path.endswith("/git/trees"))
    assert tree["base_tree"] == "tree1" and {e["path"]: e["sha"] is None for e in tree["tree"]} == \
        {"index.html": False, "js/app.js": False, "old.css": True}
    commit = next(p for m, path, p in calls if path == "/repos/me/site/git/commits")
    assert commit["parents"] == ["base1"]
    ref = next(p for m, path, p in calls if path == "/repos/me/site/git/refs")
    assert ref == {"ref": "refs/heads/oracle/site-v2", "sha": "commit2abcdef"}
    assert out["commit"] == "commit2" and out["pr_number"] == 9
    assert codegit.status(w["id"])["files"] == []  # the pushed state is the new starting point


@needs_git
def test_local_folder_commits_only(home, monkeypatch):
    proj = home / "proj"
    proj.mkdir()
    g("init", "-q", cwd=proj)
    (proj / "a.txt").write_text("hi")
    w = cs.open_local(str(proj))
    monkeypatch.setattr(connections, "_gh", lambda *a, **k: {"login": "me", "id": 7})
    out = codegit.publish(w["id"], "", "Add a.txt")
    assert out["files"] == 1 and "Add a.txt" in g("log", "-1", "--format=%s", cwd=proj)


def test_draft_and_issues(home, monkeypatch):
    work = home / "data" / "code" / "github" / "me" / "x"
    work.mkdir(parents=True)
    (work / "a.py").write_text("1")
    w = cs._register("gh-me-x", kind="github", repo="me/x", branch="main", path=str(work), mode="api", base="b",
                     name="me/x")
    codegit.save_manifest(w, "b", "main")
    (work / "a.py").write_text("2")
    d = codegit.draft(w["id"], None, None, {"number": 12, "title": "Login fails on Safari"})
    assert d["branch"] == "oracle/login-fails-on-safari" and "Closes #12" in d["body"] and "#12" in d["title"]
    monkeypatch.setattr(connections, "_gh", lambda m, p, payload=None: [
        {"number": 1, "title": "Bug", "body": "x", "labels": [{"name": "bug"}], "html_url": "u"},
        {"number": 2, "title": "A PR", "pull_request": {}, "labels": []}])
    assert [i["number"] for i in codegit.issues(w["id"])] == [1]


def test_branch_names_are_checked(home):
    w = cs._register("gh-me-y", kind="github", repo="me/y", branch="develop", path=str(home), mode="api", base="b", name="me/y")
    for bad in ("develop", "main", "bad name", "../x", "x.lock", "a..b"):
        with pytest.raises(cs.CodeError):
            codegit._check_branch(w, bad)
    assert codegit._check_branch(w, "oracle/fix-1") == "oracle/fix-1"


@needs_git
def test_clutter_is_never_committed(home, monkeypatch):
    proj = home / "proj2"
    (proj / "src" / "__pycache__").mkdir(parents=True)
    g("init", "-q", cwd=proj)
    (proj / "src" / "calc.py").write_text("x = 1\n")
    (proj / "src" / "__pycache__" / "calc.cpython-313.pyc").write_bytes(b"\0junk")
    (proj / "node_modules").mkdir()
    (proj / "node_modules" / "lib.js").write_text("junk")
    w = cs.open_local(str(proj))
    assert [f["path"] for f in codegit.status(w["id"])["files"]] == ["src/calc.py"]
    monkeypatch.setattr(connections, "_gh", lambda *a, **k: {"login": "me", "id": 7})
    codegit.publish(w["id"], "", "Add calc")
    assert g("show", "--name-only", "--format=", "HEAD", cwd=proj).split() == ["src/calc.py"]
