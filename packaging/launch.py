"""Entry point for the bundled desktop app.

Windowed builds have no console: sys.stdout/stderr are None, so any print would
crash. Route all output to a log file first, and turn any startup failure into a
visible message instead of a silent exit.
"""
import os
import sys
import traceback

# Linux: the bundle uses the system's GTK/WebKit. Undo the bundler's library and data-path
# overrides so those system libraries (and WebKit's helper processes, and the engines ORACLE
# starts) find their own files instead of the bundle's.
if sys.platform.startswith("linux") and getattr(sys, "frozen", False):
    if "LD_LIBRARY_PATH_ORIG" in os.environ:
        os.environ["LD_LIBRARY_PATH"] = os.environ.pop("LD_LIBRARY_PATH_ORIG")
    else:
        os.environ.pop("LD_LIBRARY_PATH", None)
    for var in ("GI_TYPELIB_PATH", "GDK_PIXBUF_MODULE_FILE", "GDK_PIXBUF_MODULEDIR", "GTK_DATA_PREFIX",
                "GTK_EXE_PREFIX", "GTK_PATH", "GSETTINGS_SCHEMA_DIR", "GTK_IM_MODULE_FILE", "GIO_MODULE_DIR"):
        os.environ.pop(var, None)
    os.environ.setdefault("PYWEBVIEW_GUI", "gtk")

# The bundled app has no separate Python, so the code sandbox runs this same
# executable in sandbox mode. Handle that first, before any logging setup.
if len(sys.argv) >= 3 and sys.argv[1] == "--oracle-sandbox":
    import runpy
    sys.argv = sys.argv[2:]
    runpy.run_path(sys.argv[0], run_name="__main__")
    sys.exit(0)

# Self-test used by CI: proves the sandbox works inside the packaged app.
if len(sys.argv) >= 2 and sys.argv[1] == "--oracle-selftest":
    from oracle.sandbox import run_python
    r = run_python("import heapq, statistics, fractions, decimal, json, re, collections, itertools\n"
                   "def top(xs, k):\n    return heapq.nlargest(k, xs)\n",
                   "def test_top():\n    assert top([3, 1, 4, 1, 5], 2) == [5, 4]\n"
                   "def test_blocked():\n    import socket\n    try:\n        socket.create_connection(('example.com', 80))\n"
                   "        assert False\n    except PermissionError:\n        pass\n")
    ok = r.get("passed") == 2 and not r.get("load_error")
    try:  # the bundled ffmpeg (video) must run inside the packaged app too
        import subprocess
        from oracle.videogen import ffmpeg
        v = subprocess.run([ffmpeg(), "-version"], capture_output=True, text=True, timeout=30).stdout.splitlines()[:1]
        r["ffmpeg"] = v[0] if v else "no output"
        ok = ok and bool(v) and v[0].startswith("ffmpeg")
    except Exception as e:
        r["ffmpeg"] = f"failed: {e}"
        ok = False
    try:  # the instrument player (music) must load inside the packaged app
        import tinysoundfont
        tinysoundfont.Synth(samplerate=44100)
        r["tinysoundfont"] = "ok"
    except Exception as e:
        r["tinysoundfont"] = f"failed: {e}"
        ok = False
    try:  # graphics: bundled fonts and the text renderer must work inside the packaged app
        import tempfile
        from pathlib import Path
        from PIL import Image
        from oracle import graphics
        d = Path(tempfile.mkdtemp())
        Image.new("RGB", (1344, 768), (40, 60, 120)).save(d / "bg.png")
        graphics.render(d / "bg.png", {"format": "youtube", "headline": "Self test", "style": "comic"}, d / "t.png")
        r["graphics"] = "ok" if Image.open(d / "t.png").size == (1280, 720) else "wrong size"
        ok = ok and r["graphics"] == "ok"
    except Exception as e:
        r["graphics"] = f"failed: {e}"
        ok = False
    try:  # project mode: the bundled libraries must ship inside the app
        from oracle import projects
        missing = [rel for lib in projects.LIBS.values() for rel in lib["files"] if not (projects.vendor_dir() / rel).is_file()]
        r["vendor"] = "ok" if not missing else "missing: " + ", ".join(missing)
        ok = ok and not missing
    except Exception as e:
        r["vendor"] = f"failed: {e}"
        ok = False
    out = os.environ.get("ORACLE_SELFTEST_OUT")
    if out:
        with open(out, "w") as f:
            f.write(repr(r))
    sys.exit(0 if ok else 3)


def _log_path():
    if sys.platform == "win32":
        base = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "ORACLE")
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Logs/ORACLE")
    else:
        base = os.path.join(os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"), "oracle")
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, "oracle.log")


LOG = _log_path()

# Patch updates: newer ORACLE code downloaded as a small patch is loaded instead of the built-in copy.
if getattr(sys, "frozen", False) and os.environ.get("ORACLE_NO_PATCH") != "1":
    try:
        import patchboot
        _notes = []
        patchboot.boot(log=_notes.append)
    except Exception as _e:
        _notes = [f"patch check failed: {_e}"]
else:
    _notes = []
# Terminal mode (Linux's /usr/bin/oracle sets ORACLE_CLI=1): the command-line ORACLE, output on screen.
CLI = os.environ.get("ORACLE_CLI") == "1" and sys.stdout is not None
if CLI:
    from oracle.cli import main as cli_main
    try:
        sys.exit(cli_main(sys.argv[1:]))
    except KeyboardInterrupt:
        sys.exit(130)
if sys.stdout is None or sys.stderr is None or getattr(sys, "frozen", False):
    _f = open(LOG, "a", encoding="utf-8", buffering=1)
    if sys.stdout is None or getattr(sys, "frozen", False):
        sys.stdout = _f
    if sys.stderr is None or getattr(sys, "frozen", False):
        sys.stderr = _f
print(f"\n=== ORACLE starting ({sys.platform}, python {sys.version.split()[0]}) ===", flush=True)
for _n in _notes:
    print(_n, flush=True)


def _alert(text):
    try:
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text, "ORACLE", 0x10)
        elif sys.platform == "darwin":
            import subprocess
            subprocess.run(["osascript", "-e", f'display alert "ORACLE" message {text!r} as critical'])
    except Exception:
        pass


try:
    from oracle.app import main
    code = main(sys.argv[1:])
except SystemExit as e:
    code = e.code
except BaseException:
    tb = traceback.format_exc()
    print(tb, flush=True)
    _alert("ORACLE could not start.\n\n" + tb.strip().splitlines()[-1] +
           f"\n\nDetails were saved to:\n{LOG}")
    code = 1
sys.exit(code)
