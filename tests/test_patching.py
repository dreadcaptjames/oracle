import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from oracle import patching, setup, updates

ROOT = Path(__file__).resolve().parents[1]


def _boot(folder, built="1.0.0", base="B"):
    code = ("import sys; sys.path.insert(0, %r); import patchboot; "
            "v = patchboot.activate(%r, %r, folder=%r, log=lambda m: None); import oracle; "
            "print(v, getattr(oracle, 'MARK', 'builtin'))") % (str(ROOT / "packaging"), built, base, str(folder))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT),
                          timeout=60).stdout.strip()


def _fake_patch(folder, ver="1.0.1", base="B"):
    d = folder / ver / "oracle"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("MARK = 'patched'\nfrom . import sub\n")
    (d / "sub.py").write_text("X = 1\n")
    (folder / "state.json").write_text(json.dumps({"version": ver, "base": base, "dir": str(folder / ver)}))


def test_boot_loads_patch_then_drops_it_after_a_crash(tmp_path):
    _fake_patch(tmp_path)
    assert _boot(tmp_path) == "1.0.1 patched"
    # that start never confirmed (as if it crashed): the next start uses the built-in code
    assert _boot(tmp_path) == "None builtin"
    st = json.loads((tmp_path / "state.json").read_text())
    assert st["failed"] == "1.0.1" and not st["version"]


def test_boot_ignores_patch_for_other_build_or_older(tmp_path):
    _fake_patch(tmp_path)
    assert _boot(tmp_path, base="OTHER") == "None builtin"
    assert _boot(tmp_path, built="1.0.1") == "None builtin"


def test_make_and_install(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path / "data")
    man = patching.make(ROOT, "v9.0.0", tmp_path / "out")
    z = zipfile.ZipFile(tmp_path / "out" / patching.ZIP_NAME)
    names = z.namelist()
    assert "oracle/web/index.html" in names and "oracle/_release.py" in names
    assert not any("__pycache__" in n for n in names)
    assert f'BASE = "{man["base"]}"' in z.read("oracle/_release.py").decode()
    z.close()
    dest = Path(patching.install(tmp_path / "out" / patching.ZIP_NAME, man))
    assert (dest / "oracle" / "__init__.py").is_file()
    assert patching._state()["version"] == "9.0.0"


def test_install_refuses_bad_checksum_and_odd_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path / "data")
    zp = tmp_path / "p.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("../evil.py", "x")
    with pytest.raises(patching.PatchError):
        patching.install(zp, {"version": "1", "base": "B", "sha256": "0"})
    import hashlib
    with pytest.raises(patching.PatchError):
        patching.install(zp, {"version": "1", "base": "B", "sha256": hashlib.sha256(zp.read_bytes()).hexdigest()})
    assert not (tmp_path / "evil.py").exists()


def test_base_ignores_line_endings(tmp_path):
    for rel in patching.BASE_FILES:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"a\nb\n")
    a = patching.base_fingerprint(tmp_path)
    (tmp_path / "pyproject.toml").write_bytes(b"a\r\nb\r\n")
    assert patching.base_fingerprint(tmp_path) == a
    (tmp_path / "pyproject.toml").write_bytes(b"changed\n")
    assert patching.base_fingerprint(tmp_path) != a


def test_check_app_prefers_a_fitting_patch(monkeypatch):
    rel = {"tag_name": "v2.0.0", "assets": [
        {"name": "ORACLE-Setup.exe", "browser_download_url": "u1", "url": "a1", "size": 9},
        {"name": patching.MANIFEST_NAME, "browser_download_url": "u2", "url": "a2"},
        {"name": patching.ZIP_NAME, "browser_download_url": "u3", "url": "a3", "size": 5}]}
    man = {"version": "2.0.0", "base": "B", "sha256": "x"}
    monkeypatch.setattr(updates, "version", lambda: "1.0.0")
    monkeypatch.setattr(updates, "install_kind", lambda: "windows-portable")
    monkeypatch.setattr(updates, "github_token", lambda: "")
    monkeypatch.setattr(updates, "_get_json", lambda url, h=None: rel if "releases" in url else man)
    monkeypatch.setattr(patching, "fits", lambda m: m["base"] == "B")
    item = updates.check_app()
    assert item["can_install"] and item["patch"]["asset"]["url"] == "u3"
    monkeypatch.setattr(patching, "fits", lambda m: False)
    item = updates.check_app()
    assert "patch" not in item and not item["can_install"]
