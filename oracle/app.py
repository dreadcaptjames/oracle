"""ORACLE as a native desktop window (no browser).

Runs the local server on a private port in the background and shows the
interface in its own window via pywebview (WebKit on macOS, WebView2 on
Windows, GTK/Qt on Linux).
"""
import argparse
import socket
import sys
import threading
from http.server import ThreadingHTTPServer

from .core import Oracle
from .server import make_handler


APP_PORT = 47777  # fixed so the window's saved history persists between launches


def _port():
    for port in (APP_PORT, 0):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue


def main(argv=None):
    p = argparse.ArgumentParser(prog="oracle app", description="ORACLE desktop window")
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("-m", "--model")
    a = p.parse_args(argv)
    try:
        import webview
    except ImportError:
        print("The desktop window needs pywebview:\n\n    pip install 'oracle-engine[app]'\n\n"
              "(or: pip install pywebview)", file=sys.stderr)
        return 1
    oracle = Oracle(use_llm=not a.no_llm, llm_model=a.model)
    port = _port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(oracle))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    webview.create_window("ORACLE", f"http://127.0.0.1:{port}", width=1100, height=820,
                          min_size=(520, 560), background_color="#07060D", text_select=True)
    try:
        webview.start()
    finally:
        srv.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
