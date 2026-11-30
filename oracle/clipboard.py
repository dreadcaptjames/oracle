"""Reading the system clipboard for the window's right-click Paste.

The desktop window's web view doesn't always let the page read the clipboard, so the
page asks ORACLE instead. Text only; nothing is sent anywhere.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import threading


def _win() -> str:
    import ctypes
    from ctypes import wintypes
    u, k = ctypes.windll.user32, ctypes.windll.kernel32
    u.GetClipboardData.restype = wintypes.HANDLE
    k.GlobalLock.restype = ctypes.c_void_p
    k.GlobalLock.argtypes = [wintypes.HGLOBAL]
    k.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    for _ in range(10):  # another app may hold it for a moment
        if u.OpenClipboard(None):
            break
        __import__("time").sleep(0.03)
    else:
        return ""
    try:
        h = u.GetClipboardData(13)  # CF_UNICODETEXT
        if not h:
            return ""
        p = k.GlobalLock(h)
        try:
            return ctypes.wstring_at(p) if p else ""
        finally:
            k.GlobalUnlock(h)
    finally:
        u.CloseClipboard()


def _gtk() -> str:
    """From the window's own GTK main loop (Linux without wl-paste/xclip)."""
    import gi
    gi.require_version("Gtk", "3.0")
    from gi.repository import Gdk, GLib, Gtk
    out, done = {"text": ""}, threading.Event()

    def read():
        try:
            out["text"] = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD).wait_for_text() or ""
        finally:
            done.set()
        return False
    GLib.idle_add(read)
    done.wait(3)
    return out["text"]


def read_text() -> str:
    try:
        if sys.platform == "win32":
            return _win()
        if sys.platform == "darwin":
            return subprocess.run(["pbpaste"], capture_output=True, text=True, timeout=3).stdout
        for cmd in (["wl-paste", "--no-newline", "--type", "text"], ["xclip", "-o", "-selection", "clipboard"],
                    ["xsel", "--clipboard", "--output"]):
            if shutil.which(cmd[0]):
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
                if r.returncode == 0:
                    return r.stdout
        return _gtk()
    except Exception:
        return ""
