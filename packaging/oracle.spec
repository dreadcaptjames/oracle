# PyInstaller spec: builds ORACLE.app (macOS), ORACLE.exe (Windows), ORACLE (Linux).
# Build from the repo root:  pyinstaller packaging/oracle.spec --noconfirm
import os
import re
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

# Standard-library modules that generated code may import inside the sandbox.
_SKIP = {"tkinter", "turtle", "turtledemo", "idlelib", "test", "lib2to3", "ensurepip", "venv", "pydoc_data",
         "distutils", "msilib", "nis", "spwd", "crypt", "ossaudiodev", "antigravity", "this", "__phello__",
         "_tkinter", "xxsubtype", "_testcapi", "_testinternalcapi", "_testbuffer", "_testimportmultiple",
         "_testmultiphase", "_xxtestfuzz", "_ctypes_test", "_testclinic", "_testsinglephase", "_xxinterpchannels"}
STDLIB = sorted(m for m in getattr(sys, "stdlib_module_names", ()) if m not in _SKIP and not m.startswith("_test"))

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
icon = os.path.join(SPECPATH, {"darwin": "icon.icns", "win32": "icon.ico"}.get(sys.platform, "icon.png"))

LINUX = sys.platform.startswith("linux")
# On Linux the window uses the system's WebKitGTK through PyGObject (pacman: webkit2gtk-4.1,
# python-gobject's C libraries). Only the Python side of gi is bundled; GTK/WebKit and the other
# system libraries come from the distribution so they stay patched and match WebKit's helper processes.
GTK_IMPORTS = ["gi", "gi.repository.Gtk", "gi.repository.Gdk", "gi.repository.GLib", "gi.repository.GObject",
               "gi.repository.Gio", "gi.repository.WebKit2", "webview.platforms.gtk"] if LINUX else []

# The release version (from the workflow) is baked in, so the app can tell when it's out of date.
_ver = os.environ.get("ORACLE_VERSION", "").lstrip("v")
if re.fullmatch(r"\d+(\.\d+)*", _ver or ""):
    with open(os.path.join(ROOT, "oracle", "_release.py"), "w") as _f:
        _f.write(f'VERSION = "{_ver}"\n')

# What the patch updater needs to know about this build (packaging/patchboot.py): its version and its
# "base", the fingerprint of everything a patch can't change. Only release builds take patches.
import importlib.util as _ilu
_sp = _ilu.spec_from_file_location("_patching", os.path.join(ROOT, "oracle", "patching.py"))
_pm = _ilu.module_from_spec(_sp)
_sp.loader.exec_module(_pm)
with open(os.path.join(SPECPATH, "_build.py"), "w") as _f:
    _ok = bool(re.fullmatch(r"\d+(\.\d+)*", _ver or ""))
    _f.write(f'VERSION = "{_ver if _ok else "0.0.0"}"\nBASE = "{_pm.base_fingerprint(ROOT) if _ok else ""}"\n')

a = Analysis(
    [os.path.join(SPECPATH, "launch.py")],
    pathex=[ROOT],
    datas=[(os.path.join(ROOT, "oracle", "web", "index.html"), "oracle/web"),
           (os.path.join(ROOT, "oracle", "web", "icon.png"), "oracle/web"),
           (os.path.join(ROOT, "oracle", "fonts"), "oracle/fonts"),
           (os.path.join(ROOT, "oracle", "vendor"), "oracle/vendor")]
          + ([] if sys.platform.startswith("linux") else collect_data_files("imageio_ffmpeg", subdir="binaries")),
    hiddenimports=["_build", "patchboot"] + collect_submodules("oracle") + collect_submodules("yt_dlp") + ["webview", "tinysoundfont", "pypdf", "xlrd", "numpy", "PIL.Image", "PIL.ImageDraw", "PIL.ImageFont", "PIL.ImageFilter", "PIL.ImageStat"] + ([] if LINUX else ["imageio_ffmpeg"]) + GTK_IMPORTS + STDLIB,
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "numpy.testing", "test", "idlelib"]
             # Linux: Qt isn't used (system WebKitGTK is); ffmpeg comes from the system package
             + (["PyQt5", "PyQt6", "PySide2", "PySide6", "qtpy", "imageio_ffmpeg", "cryptography"] if LINUX else []),
    hooksconfig={"gi": {"module-versions": {"Gtk": "3.0", "WebKit2": "4.1"}, "icons": [], "themes": [], "languages": []}},
)
if LINUX:
    def _bundled(src):
        src = str(src)
        return ("libpython" in src or "/python3" in src or "/site-packages/" in src
                or not src.startswith(("/usr/lib", "/lib", "/usr/share", "/usr/local/lib/lib")))
    a.binaries = [b for b in a.binaries if _bundled(b[1])]
    a.datas = [d for d in a.datas if _bundled(d[1]) and not d[0].endswith(".typelib") and "gi_typelibs" not in d[0]]

pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="oracle" if LINUX else "ORACLE", icon=icon,
          console=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="oracle" if LINUX else "ORACLE", upx=False)

if sys.platform == "darwin":
    app = BUNDLE(coll, name="ORACLE.app", icon=icon, bundle_identifier="local.oracle.engine",
                 info_plist={"NSHighResolutionCapable": True, "CFBundleShortVersionString": "0.1.0",
                             "LSApplicationCategoryType": "public.app-category.education"})
