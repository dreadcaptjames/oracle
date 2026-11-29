# PyInstaller spec: builds ORACLE.app (macOS), ORACLE.exe (Windows), ORACLE (Linux).
# Build from the repo root:  pyinstaller packaging/oracle.spec --noconfirm
import os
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

a = Analysis(
    [os.path.join(SPECPATH, "launch.py")],
    pathex=[ROOT],
    datas=[(os.path.join(ROOT, "oracle", "web", "index.html"), "oracle/web")]
          + collect_data_files("imageio_ffmpeg", subdir="binaries"),  # ffmpeg for video
    hiddenimports=collect_submodules("oracle") + ["webview", "imageio_ffmpeg", "tinysoundfont", "pypdf"] + STDLIB,
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "numpy.testing", "test", "idlelib"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ORACLE", icon=icon,
          console=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="ORACLE", upx=False)

if sys.platform == "darwin":
    app = BUNDLE(coll, name="ORACLE.app", icon=icon, bundle_identifier="local.oracle.engine",
                 info_plist={"NSHighResolutionCapable": True, "CFBundleShortVersionString": "0.1.0",
                             "LSApplicationCategoryType": "public.app-category.education"})
