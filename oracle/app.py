"""ORACLE as a native desktop window (no browser).

Anything missing is fetched automatically:
- pywebview (and, on Linux, a Qt web backend) when running from source
- Microsoft's WebView2 runtime on Windows machines that lack it
- the local reasoning runtime and model (in the background, with progress in the window)
If a native window still can't be shown, ORACLE opens in the default browser
rather than failing.
"""
import argparse
import os
import socket
import subprocess
import sys
import threading
import webbrowser
from http.server import ThreadingHTTPServer

from . import setup
from .core import Oracle
from .server import make_handler, start_setup

APP_PORT = 47777  # fixed so the window's saved history persists between launches
WEBVIEW2_BOOTSTRAPPER = "https://go.microsoft.com/fwlink/p/?LinkId=2124703"


def _port():
    for port in (APP_PORT, 0):
        with socket.socket() as s:
            if sys.platform != "win32":
                # connections from the last run linger in TIME_WAIT for a minute; that doesn't make the port
                # busy (the server itself reuses it), and moving ports would hide the window's saved history
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue


def _log(m):
    stream = sys.stderr or sys.stdout
    if stream is not None:  # windowed apps can have neither
        try:
            print(f"✧ {m}", file=stream, flush=True)
        except Exception:
            pass


def ensure_window_toolkit() -> bool:
    """Make `import webview` work and give it a GUI backend."""
    if not setup.ensure_packages({"webview": "pywebview>=5"}, _log):
        return False
    if sys.platform.startswith("linux") and not getattr(sys, "frozen", False):
        has_gtk = setup._importable("gi")
        has_qt = setup._importable("qtpy") and (setup._importable("PyQt6.QtWebEngineWidgets")
                                               or setup._importable("PyQt5.QtWebEngineWidgets"))
        if not (has_gtk or has_qt):
            setup.ensure_packages({"qtpy": "qtpy", "PyQt6.QtWebEngineWidgets": "PyQt6-WebEngine",
                                   "PyQt6": "PyQt6"}, _log)
    return True


def _webview2_installed() -> bool:
    import winreg
    guid = r"{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    keys = [(winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{guid}"),
            (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{guid}"),
            (winreg.HKEY_CURRENT_USER, rf"Software\Microsoft\EdgeUpdate\Clients\{guid}")]
    for root, path in keys:
        try:
            with winreg.OpenKey(root, path) as k:
                v, _ = winreg.QueryValueEx(k, "pv")
                if v and v != "0.0.0.0":
                    return True
        except OSError:
            continue
    return False


def ensure_webview2():
    """Windows only: install Microsoft's WebView2 runtime silently if it's missing."""
    if sys.platform != "win32" or not setup.enabled():
        return
    try:
        if _webview2_installed():
            return
        _log("installing Microsoft WebView2 runtime (one time)")
        exe = setup.data_dir() / "MicrosoftEdgeWebview2Setup.exe"
        setup.download(WEBVIEW2_BOOTSTRAPPER, exe, _log, "downloading WebView2")
        subprocess.run([str(exe), "/silent", "/install"], timeout=600)
        exe.unlink(missing_ok=True)
    except Exception as e:
        _log(f"WebView2 install failed ({e}); will fall back to the browser if needed")


def _geometry_file():
    return setup.data_dir() / "window.json"


def load_geometry():
    """Last window size/position, if it still fits a reasonable screen."""
    import json
    try:
        g = json.loads(_geometry_file().read_text())
        w, h = int(g["width"]), int(g["height"])
        if 520 <= w <= 10000 and 560 <= h <= 10000:
            out = {"width": w, "height": h}
            if "x" in g and "y" in g and -200 <= int(g["x"]) <= 8000 and -50 <= int(g["y"]) <= 8000:
                out.update(x=int(g["x"]), y=int(g["y"]))
            return out
    except Exception:
        pass
    return {"width": 1100, "height": 820}


def remember_geometry(window):
    """Keep the window's size and position for next time.

    The numbers come with the "resized" and "moved" events, so nothing has to ask the window for them. On
    Linux (GTK), asking the window anything from inside its "closing" event deadlocks: the closing handler
    runs on the window's own thread, and the question waits for that same thread. That froze ORACLE on
    close. So "closing" only writes down what's already known."""
    import json
    g = dict(load_geometry())

    def write():
        try:
            if all(isinstance(g.get(k), int) for k in ("width", "height")):
                _geometry_file().write_text(json.dumps(g))
        except Exception:
            pass

    num = lambda v: int(round(v)) if isinstance(v, (int, float)) else None  # macOS reports floats

    def resized(width=None, height=None, *_):
        w, h = num(width), num(height)
        if w and h:
            g.update(width=w, height=h)

    def moved(x=None, y=None, *_):
        if num(x) is not None and num(y) is not None:
            g.update(x=num(x), y=num(y))

    def closing():
        write()  # never touches the window: see above

    for ev, fn in (("resized", resized), ("moved", moved), ("closing", closing)):
        try:
            getattr(window.events, ev).__iadd__(fn)
        except Exception:
            pass
    return g


def _quit_on_signals_in_gtk():
    """Linux/GTK: the window's main loop runs in C, so Python signal handlers never get to run and a
    plain `kill` (logout, shutdown, task manager) would be ignored. Let GLib deliver them instead."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import signal
        from gi.repository import GLib

        def quit_now(*_):
            setup.stop_started()
            os._exit(0)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            GLib.unix_signal_add(GLib.PRIORITY_HIGH, sig, quit_now)
    except Exception:
        pass


def main(argv=None):
    p = argparse.ArgumentParser(prog="oracle app", description="ORACLE desktop window")
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("-m", "--model")
    a = p.parse_args(argv)

    setup.install_exit_handlers()
    oracle = Oracle(use_llm=not a.no_llm, llm_model=a.model)
    port = _port()
    handler = make_handler(oracle)
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler)
    try:  # other devices (Settings -> Remote access), sharing this window's job queue
        from . import remote
        remote.start(oracle, handler.lock)
    except Exception as e:
        _log(f"remote access not started: {e}")
    try:  # other computers on the network (Settings -> Other computers)
        from . import peers
        peers.start(handler.lock)
    except Exception as e:
        _log(f"sharing not started: {e}")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    start_setup(oracle)  # fetch the reasoning runtime/model in the background
    try:  # got this far on a patch: it works, keep it
        from . import patching
        patching.confirm()
    except Exception as e:
        _log(f"patch confirm skipped: {e}")
    url = f"http://127.0.0.1:{port}"

    try:
        shown = False
        if ensure_window_toolkit():
            ensure_webview2()
            try:
                import webview
                try:  # source links open in the normal browser, not inside ORACLE's window
                    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
                except Exception:
                    pass
                win = webview.create_window("ORACLE", url, min_size=(520, 560), background_color="#07060D",
                                            text_select=True, **load_geometry())
                remember_geometry(win)
                _quit_on_signals_in_gtk()
                # Not private: history and appearance settings must survive restarts (in private mode
                # WebKitGTK has no localStorage at all, and other engines forget it on exit).
                store = setup.data_dir() / "window-storage"
                store.mkdir(parents=True, exist_ok=True)
                try:
                    webview.start(private_mode=False, storage_path=str(store))
                except TypeError:  # older pywebview
                    webview.start()
                shown = True
            except Exception as e:
                _log(f"native window unavailable ({e})")
        if not shown:
            _log(f"opening ORACLE in your browser instead: {url}  (Ctrl-C to quit)")
            webbrowser.open(url)
            threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        try:
            from . import remote
            remote.stop()
        except Exception:
            pass
        setup.stop_started()
        try:  # a downloaded update installs now that ORACLE is closing
            from . import updates
            if updates.settings()["app"] != "off":
                updates.install_staged(relaunch=False)
        except Exception as e:
            _log(f"update install skipped: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
