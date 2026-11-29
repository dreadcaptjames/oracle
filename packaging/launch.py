"""Entry point for the bundled desktop app.

Windowed builds have no console: sys.stdout/stderr are None, so any print would
crash. Route all output to a log file first, and turn any startup failure into a
visible message instead of a silent exit.
"""
import os
import sys
import traceback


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
if sys.stdout is None or sys.stderr is None or getattr(sys, "frozen", False):
    _f = open(LOG, "a", encoding="utf-8", buffering=1)
    if sys.stdout is None or getattr(sys, "frozen", False):
        sys.stdout = _f
    if sys.stderr is None or getattr(sys, "frozen", False):
        sys.stderr = _f
print(f"\n=== ORACLE starting ({sys.platform}, python {sys.version.split()[0]}) ===", flush=True)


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
