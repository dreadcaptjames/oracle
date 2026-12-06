import pytest
from pathlib import Path
from oracle import codespace as cs


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "root", lambda: tmp_path / "code")
    (tmp_path / "code").mkdir()
    return tmp_path


def test_new_project_can_be_deleted(home):
    w = cs.new_project("demo")
    (Path(w["path"]) / "a.txt").write_text("x")
    assert [x for x in cs.workspaces() if x["id"] == w["id"]][0]["deletable"]
    cs.delete_project(w["id"])
    assert not Path(w["path"]).exists()
    assert all(x["id"] != w["id"] for x in cs.workspaces())


def test_local_folder_with_remote_is_kept(home):
    f = home / "mine" / "proj"
    (f / ".git").mkdir(parents=True)
    (f / ".git" / "config").write_text('[core]\n[remote "origin"]\n\turl = https://github.com/a/b.git\n')
    w = cs.open_local(str(f))
    assert not cs.deletable(w)
    with pytest.raises(cs.CodeError):
        cs.delete_project(w["id"])
    assert f.exists()


def test_local_folder_without_remote_deletes(home):
    f = home / "mine" / "plain"
    f.mkdir(parents=True)
    (f / "x.py").write_text("1")
    w = cs.open_local(str(f))
    assert cs.deletable(w)
    cs.delete_project(w["id"])
    assert not f.exists()


def test_github_project_never_deletable(home):
    assert not cs.deletable({"kind": "github", "repo": "a/b", "path": str(home)})
