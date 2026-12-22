"""Patch updates: load ORACLE's code from a downloaded patch instead of the copy built into the app.

A patch is ORACLE's own code (the `oracle` package: Python, the web page, fonts, bundled libraries) for a
newer version, unpacked under the data folder by oracle/patching.py. It is only used when:
  - it was built for this exact app build (same "base": dependencies and packaging unchanged),
  - it is newer than the version built into the app, and
  - the last start with it got far enough to confirm it worked.
If a start with a patch never confirms (it crashed), the next start turns the patch off and uses the
built-in code. This file must not import `oracle`: it decides which `oracle` gets imported.
"""
import importlib.machinery
import json
import os
import re
import sys
import time


def data_dir():
    if sys.platform == "win32":
        base = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local"),
                            "ORACLE")
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Application Support/ORACLE")
    else:
        base = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "oracle")
    return os.path.join(base, "updates", "patch")


def parse_version(v):
    nums = re.findall(r"\d+", str(v).split("-")[0].split("+")[0])
    return tuple(int(n) for n in nums[:4]) if nums else (0,)


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


class PatchFinder:
    """Finds `oracle` and its submodules in the patch folder, ahead of the app's built-in copy."""

    def __init__(self, root):
        self.root = root

    def find_spec(self, name, path=None, target=None):
        if name == "oracle":
            return importlib.machinery.PathFinder.find_spec(name, [self.root])
        if name.startswith("oracle."):
            parent = sys.modules.get(name.rpartition(".")[0])
            where = list(getattr(parent, "__path__", None) or [])
            if where and all(os.path.abspath(p).startswith(os.path.abspath(self.root)) for p in where):
                return importlib.machinery.PathFinder.find_spec(name, where)
        return None


def activate(built_version, built_base, folder=None, log=print):
    """Install the patch finder if a good patch is there. Returns the patch's version, or None."""
    folder = folder or data_dir()
    state_path = os.path.join(folder, "state.json")
    st = _read(state_path)
    ver, root = st.get("version"), st.get("dir")
    if not ver or not root:
        return None
    if st.get("base") != built_base or parse_version(ver) <= parse_version(built_version):
        return None  # made for another build, or the app itself is already as new: built-in code
    if not os.path.isfile(os.path.join(root, "oracle", "__init__.py")):
        return None
    if st.get("unconfirmed", 0) >= 1:  # the last start with this patch never confirmed: it's broken
        log(f"patch {ver} didn't start last time; using the built-in ORACLE {built_version}")
        st.update(failed=ver, version=None, dir=None, unconfirmed=0, failed_at=time.time())
        try:
            _write(state_path, st)
        except OSError:
            pass
        return None
    st["unconfirmed"] = st.get("unconfirmed", 0) + 1
    try:
        _write(state_path, st)
    except OSError:
        return None  # can't record the attempt, so can't guard against a crash: don't risk it
    for k in [k for k in sys.modules if k == "oracle" or k.startswith("oracle.")]:
        del sys.modules[k]
    sys.meta_path.insert(0, PatchFinder(root))
    log(f"running patch {ver} (app build {built_version})")
    return ver


def boot(log=print):
    """Called by launch.py: reads the build's version and base, then activates a patch if there is one."""
    try:
        import _build  # written by packaging/oracle.spec
        return activate(_build.VERSION, _build.BASE, log=log)
    except Exception as e:
        log(f"patch check skipped: {e}")
        return None
