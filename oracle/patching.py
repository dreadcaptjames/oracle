"""Patch updates: small releases that carry only ORACLE's own code.

Most releases change only ORACLE's Python code and its web page. Those ship as a patch
(ORACLE-patch.zip, a few MB, with ORACLE-patch.json beside it) instead of a full installer.
The app downloads it, checks its SHA-256, and unpacks it under the data folder. On the next
start, packaging/patchboot.py loads ORACLE's code from there. The restart takes seconds and
nothing is reinstalled.

A patch only applies to the app build it was made for: its "base" fingerprints everything
that needs a real install (dependencies and packaging). When the base differs, the full
installer is used as before. If ORACLE fails to start with a patch, the next start drops it
(see patchboot.py). "Turn off patch" in Updates goes back to the built-in code.

Make one with:  python -m oracle.patching make v1.2.3 OUTDIR
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

ZIP_NAME, MANIFEST_NAME = "ORACLE-patch.zip", "ORACLE-patch.json"
# Files whose change means the app itself must be rebuilt and reinstalled.
BASE_FILES = ("pyproject.toml", "packaging/launch.py", "packaging/patchboot.py", "packaging/oracle.spec",
              "packaging/linux/PKGBUILD", "packaging/windows/oracle.iss")
_SKIP_PARTS = {"__pycache__"}


def base_fingerprint(root: Path) -> str:
    h = hashlib.sha256()
    for rel in BASE_FILES:
        p = Path(root) / rel
        data = p.read_bytes().replace(b"\r\n", b"\n") if p.is_file() else b"<missing>"
        h.update(rel.encode() + b"\0" + hashlib.sha256(data).digest())
    return h.hexdigest()[:20]


def _files(pkg: Path):
    for p in sorted(pkg.rglob("*")):
        rel = p.relative_to(pkg.parent)
        if p.is_file() and not (_SKIP_PARTS & set(rel.parts)) and p.suffix not in (".pyc", ".pyo") \
                and p.name != "_release.py":
            yield p, rel.as_posix()


def make(root: Path, version: str, out_dir: Path) -> dict:
    """Build ORACLE-patch.zip and ORACLE-patch.json for `version` from the source tree at root."""
    root, out_dir = Path(root), Path(out_dir)
    version = version.lstrip("v")
    base = base_fingerprint(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    zp = out_dir / ZIP_NAME
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p, rel in _files(root / "oracle"):
            data = p.read_bytes()
            if p.suffix in (".py", ".html", ".js", ".css", ".json", ".md", ".txt"):
                data = data.replace(b"\r\n", b"\n")
            z.writestr(zipfile.ZipInfo(rel, (2020, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("oracle/_release.py", (2020, 1, 1, 0, 0, 0)),
                   f'VERSION = "{version}"\nBASE = "{base}"\n')
    man = {"version": version, "base": base, "sha256": hashlib.sha256(zp.read_bytes()).hexdigest(),
           "size": zp.stat().st_size, "made": int(time.time())}
    (out_dir / MANIFEST_NAME).write_text(json.dumps(man, indent=1))
    return man


# ---------------------------------------------------------------- in the app

def folder() -> Path:
    from . import setup
    d = setup.data_dir() / "updates" / "patch"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _state() -> dict:
    try:
        return json.loads((folder() / "state.json").read_text())
    except Exception:
        return {}


def _save(st: dict):
    p = folder() / "state.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st))
    os.replace(tmp, p)


def built_base() -> str:
    """The base of the app build that is running (None when running from source)."""
    try:
        import _build  # top-level module written by packaging/oracle.spec
        return _build.BASE
    except Exception:
        return ""


def built_version() -> str:
    try:
        import _build
        return _build.VERSION
    except Exception:
        return ""


def running() -> str:
    """The patch version this process runs on, or ''."""
    f = Path(__file__).resolve()
    try:
        return f.parents[1].name if folder().resolve() in f.parents else ""
    except Exception:
        return ""


def fits(manifest: dict) -> bool:
    b = built_base()
    return bool(b) and manifest.get("base") == b and getattr(sys, "frozen", False)


class PatchError(RuntimeError):
    pass


def install(zip_path: Path, manifest: dict) -> str:
    """Check and unpack a downloaded patch; it's used from the next start. Returns its folder."""
    zip_path = Path(zip_path)
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    if digest != manifest.get("sha256"):
        raise PatchError("the patch download didn't match its checksum; it will be tried again")
    ver = str(manifest["version"]).lstrip("v")
    dest = folder() / ver
    tmp = folder() / (ver + ".unpacking")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            if name.startswith(("/", "\\")) or ".." in Path(name).parts or not name.startswith("oracle/"):
                raise PatchError("the patch has an unexpected file in it; not installed")
        z.extractall(tmp)
    if not (tmp / "oracle" / "__init__.py").is_file():
        shutil.rmtree(tmp, ignore_errors=True)
        raise PatchError("the patch is incomplete; not installed")
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    st = _state()
    keep = {st.get("dir"), str(dest)}  # the one running now stays until the restart
    for old in folder().iterdir():
        if old.is_dir() and str(old) not in keep:
            shutil.rmtree(old, ignore_errors=True)
    st.update(version=ver, base=manifest["base"], dir=str(dest), unconfirmed=0, installed_at=time.time())
    st.pop("failed", None)
    _save(st)
    zip_path.unlink(missing_ok=True)
    return str(dest)


def confirm():
    """ORACLE started fine on its patch: keep using it."""
    if not running():
        return
    st = _state()
    if st.get("unconfirmed"):
        st["unconfirmed"] = 0
        _save(st)


def turn_off() -> bool:
    st = _state()
    if not st.get("version"):
        return False
    st.update(version=None, dir=None, unconfirmed=0)
    _save(st)
    return True


def status() -> dict:
    st = _state()
    return {"running": running(), "installed": st.get("version") or "", "failed": st.get("failed") or "",
            "built": built_version()}


def restart_script(exe: str) -> Path:
    """The Windows script that waits for this ORACLE to close, then starts it again."""
    script = folder() / "restart.cmd"
    script.write_text("\r\n".join(["@echo off", "ping -n 3 127.0.0.1 >nul", f'start "" "{exe}"']) + "\r\n")
    return script


def relaunch():
    """Start ORACLE again (a new process picks up the patch); the caller then exits."""
    import subprocess
    exe = sys.executable
    if sys.platform == "darwin" and ".app/Contents/MacOS/" in exe:
        subprocess.Popen(["sh", "-c", f"sleep 2; open '{Path(exe).parents[2]}'"], start_new_session=True)
    elif sys.platform == "win32":
        # A script, not one command line: Python would escape the quotes as \" (which cmd doesn't understand), and
        # Windows then tried to open "\\" instead of ORACLE.
        script = restart_script(exe)
        subprocess.Popen(["cmd", "/c", str(script)], creationflags=0x08000000 | 0x00000008, close_fds=True)
    else:
        subprocess.Popen(["sh", "-c", f"sleep 2; setsid '{exe}' >/dev/null 2>&1 &"], start_new_session=True)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "make":
        print(json.dumps(make(Path(__file__).resolve().parents[1], sys.argv[2], Path(sys.argv[3]))))
    else:
        print("usage: python -m oracle.patching make vX.Y.Z OUTDIR")
        sys.exit(2)
