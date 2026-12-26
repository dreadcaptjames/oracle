"""ORACLE keeping itself and its models up to date."""
import json
import stat
import sys
from pathlib import Path

import pytest

from oracle import imagegen, imagemodels, setup, updates


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(updates, "version", lambda: "0.12.1")
    monkeypatch.setattr(updates, "gpu_busy", lambda: 0)
    return tmp_path


def release(tag, names=("ORACLE-Setup.exe", "ORACLE-macOS.zip", "ORACLE-Windows-portable.zip",
                        "oracle-engine-0.13.0-1-x86_64.pkg.tar.zst")):
    return {"tag_name": tag, "html_url": f"https://github.com/x/releases/{tag}", "body": "notes",
            "assets": [{"name": n, "browser_download_url": f"https://dl/{n}", "size": 10} for n in names]}


def test_versions_compare_numerically():
    assert updates.parse_version("v0.12.1") < updates.parse_version("v0.12.10") < updates.parse_version("1.0")
    assert updates.parse_version("0.0.0+source") == (0, 0, 0)


def test_finds_a_newer_release_and_the_right_file(home, monkeypatch):
    monkeypatch.setattr(updates, "_get_json", lambda url, headers=None, timeout=20: release("v0.13.0"))
    monkeypatch.setattr(updates, "install_kind", lambda: "windows-installer")
    a = updates.check_app()
    assert a["latest"] == "v0.13.0" and a["asset"]["name"] == "ORACLE-Setup.exe" and a["can_install"]
    monkeypatch.setattr(updates, "install_kind", lambda: "pacman")
    assert updates.check_app()["asset"]["name"].endswith(".pkg.tar.zst")
    monkeypatch.setattr(updates, "install_kind", lambda: "source")
    assert not updates.check_app()["can_install"]  # running from source: tell, don't touch
    monkeypatch.setattr(updates, "_get_json", lambda url, headers=None, timeout=20: release("v0.12.1"))
    assert updates.check_app() is None


def test_language_models_update_only_when_the_registry_changed(home, monkeypatch):
    monkeypatch.setattr(updates, "_local_models", lambda: [{"name": "qwen2.5:14b", "digest": "aaa"},
                                                           {"name": "qwen2.5:3b", "digest": "bbb"}])
    monkeypatch.setattr(updates, "_registry_digest", lambda m: {"qwen2.5:14b": "zzz", "qwen2.5:3b": "bbb"}[m])
    found = updates.check_models()
    assert [x["name"] for x in found] == ["qwen2.5:14b"]
    pulled = []
    monkeypatch.setattr(setup, "pull_model", lambda name, progress=None: pulled.append(name))
    st = updates._state(); st["available"] = found; updates._save(st)
    updates.apply("llm:qwen2.5:14b")
    assert pulled == ["qwen2.5:14b"] and updates.check_models() == []  # remembered; not offered again


FAKE_SD = "#!%s\nimport sys\nprint(%r)\n"


def fake_install(ok=True):
    def install(rel, dest, progress=None):
        b = dest / "bin" / "sd"
        b.parent.mkdir(parents=True, exist_ok=True)
        b.write_text(FAKE_SD % (sys.executable, "--prompt --steps --cfg-scale" if ok else "error: missing libs"))
        b.chmod(b.stat().st_mode | stat.S_IEXEC)
        (dest / "oracle-version.json").write_text(json.dumps({"tag": rel["tag_name"]}))
        return b
    return install


@pytest.mark.skipif(sys.platform == "win32", reason="stand-in engine is a script")
def test_engine_update_is_tested_before_switching_and_can_roll_back(home, monkeypatch):
    fake_install()({"tag_name": "old-1"}, imagegen.root() / "runtime")
    monkeypatch.setattr(imagegen, "latest_runtime_release", lambda: {"tag_name": "new-2"})
    monkeypatch.setattr(imagegen, "install_runtime", fake_install(ok=False))
    with pytest.raises(updates.UpdateError):
        updates.update_engine()
    assert imagegen.runtime_tag() == "old-1"  # a broken build never replaces the working one
    monkeypatch.setattr(imagegen, "install_runtime", fake_install(ok=True))
    updates.update_engine()
    assert imagegen.runtime_tag() == "new-2"
    updates.roll_back_engine()
    assert imagegen.runtime_tag() == "old-1"


def test_your_civitai_models_are_offered_not_forced(home, monkeypatch):
    d = imagemodels.models_dir()
    (d / "wai_v14.safetensors").write_bytes(b"x")
    reg = imagemodels._load()
    reg["models"]["wai"] = {"id": "wai", "name": "WAI", "file": "wai_v14.safetensors", "arch": "sdxl",
                            "preset": "illustrious", "source": "https://civitai.com/models/827184?modelVersionId=1"}
    imagemodels._save(reg)
    monkeypatch.setattr(imagemodels, "_api", lambda url, token="": {"modelVersions": [
        {"id": 2, "name": "v15", "files": [{"name": "wai_v15.safetensors", "primary": True, "sizeKB": 6_800_000}]}]})
    found = updates.check_own()
    assert found and found[0]["detail"].startswith("new version: v15") and "modelVersionId=2" in found[0]["url"]
    st = updates._state(); st["available"] = found; updates._save(st)
    updates.set_settings({"models": "auto"})
    assert updates.run_automatic() == []  # never installed automatically


def test_automatic_waits_for_idle(home, monkeypatch):
    st = updates._state()
    st["available"] = [{"kind": "model", "id": "llm:x:1", "name": "x:1"}]
    updates._save(st)
    pulled = []
    monkeypatch.setattr(setup, "pull_model", lambda name, progress=None: pulled.append(name))
    monkeypatch.setattr(updates, "_registry_digest", lambda m: "d")
    assert updates.run_automatic(busy_check=lambda: True) == [] and not pulled
    monkeypatch.setattr(updates, "gpu_busy", lambda: 95)  # a game is running
    assert updates.run_automatic() == [] and not pulled
    monkeypatch.setattr(updates, "gpu_busy", lambda: 3)
    assert updates.run_automatic() and pulled == ["x:1"]
    updates.set_settings({"models": "ask"})
    st = updates._state(); st["available"] = [{"kind": "model", "id": "llm:y:1", "name": "y:1"}]; updates._save(st)
    assert updates.run_automatic() == []


def test_app_update_is_staged_then_installed_on_close(home, monkeypatch):
    monkeypatch.setattr(updates, "install_kind", lambda: "pacman")
    item = {"kind": "app", "id": "app", "name": "ORACLE v0.13.0", "latest": "v0.13.0", "install": "pacman",
            "can_install": True, "asset": {"name": "oracle-engine-0.13.0-1-x86_64.pkg.tar.zst", "url": "u", "size": 3}}
    monkeypatch.setattr(imagegen, "download", lambda url, dest, progress=None, label="": dest.write_bytes(b"pkg"))
    st = updates._state(); st["available"] = [item]; updates._save(st)
    updates.apply("app")
    assert updates.status()["staged"]["version"] == "v0.13.0"
    started = []
    monkeypatch.setattr(updates.subprocess, "Popen", lambda cmd, **kw: started.append(cmd))
    assert updates.install_staged(relaunch=False)
    assert "pkexec pacman -U" in started[0][-1] and updates.status()["staged"] is None
    assert updates._state()["previous_version"] == "0.12.1"
    assert not updates.install_staged()  # nothing left to install


def test_settings_are_validated(home):
    s = updates.set_settings({"app": "sometimes", "models": "off", "idle_only": 0})
    assert s["app"] == "auto" and s["models"] == "off" and s["idle_only"] is False


def test_private_releases_explain_the_token(home, monkeypatch):
    import urllib.error
    def nope(url, headers=None, timeout=20):
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
    monkeypatch.setattr(updates, "_get_json", nope)
    with pytest.raises(updates.UpdateError, match="access token"):
        updates.check_app()


def test_token_is_sent_to_the_api_and_kept_private(home, monkeypatch):
    updates.set_github_token("ghp_example")
    sent = {}
    class R:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return b"{}"
    monkeypatch.setattr(updates.urllib.request, "urlopen", lambda req, timeout=20: sent.update(req.headers) or R())
    updates._get_json(updates.API + "x/y/releases/latest")
    assert sent.get("Authorization") == "Bearer ghp_example"
    assert updates.status()["github_token"] is True and "ghp_example" not in json.dumps(updates.status())


def test_the_windows_restart_does_not_open_backslashes(home, monkeypatch):
    """A one-line `cmd /c ... start "" "exe"` had its quotes escaped as \\" and Windows tried to open "\\\\"."""
    import subprocess
    import sys
    from oracle import patching
    got = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "executable", r"C:\Program Files\ORACLE\ORACLE.exe")
    monkeypatch.setattr(subprocess, "Popen", lambda args, **k: got.append(args))
    patching.relaunch()
    assert got[0][:2] == ["cmd", "/c"] and '"' not in got[0][2] and got[0][2].endswith("restart.cmd")
    text = (patching.folder() / "restart.cmd").read_text()
    assert 'start "" "C:\\Program Files\\ORACLE\\ORACLE.exe"' in text
