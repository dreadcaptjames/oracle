# PyInstaller spec: builds ORACLE.app (macOS), ORACLE.exe (Windows), ORACLE (Linux).
# Build from the repo root:  pyinstaller packaging/oracle.spec --noconfirm
import os
import sys

from PyInstaller.utils.hooks import collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
icon = os.path.join(SPECPATH, {"darwin": "icon.icns", "win32": "icon.ico"}.get(sys.platform, "icon.png"))

a = Analysis(
    [os.path.join(SPECPATH, "launch.py")],
    pathex=[ROOT],
    datas=[(os.path.join(ROOT, "oracle", "web", "index.html"), "oracle/web")],
    hiddenimports=collect_submodules("oracle") + ["webview"],
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "numpy.testing"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ORACLE", icon=icon,
          console=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="ORACLE", upx=False)

if sys.platform == "darwin":
    app = BUNDLE(coll, name="ORACLE.app", icon=icon, bundle_identifier="local.oracle.engine",
                 info_plist={"NSHighResolutionCapable": True, "CFBundleShortVersionString": "0.1.0",
                             "LSApplicationCategoryType": "public.app-category.education"})
