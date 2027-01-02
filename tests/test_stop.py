"""Stop: stops work from any window, at once, even while waiting in line or for another program's first word."""
import http.server
import threading
import time
import urllib.request

import pytest

from oracle import activity, jobs


def _in_job(fn, out):
    def run():
        jobs.begin()
        try:
            out.append(fn())
        except jobs.Cancelled:
            out.append("stopped")
        except Exception as e:
            out.append(e)
        finally:
            jobs.end()
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def test_stop_leaves_the_queue():
    lock = activity.TrackedLock()
    lock.acquire()  # something else is busy
    try:
        out = []
        t = _in_job(lambda: lock.acquire(), out)
        time.sleep(0.3)
        assert t.is_alive()
        assert jobs.cancel() >= 1
        t.join(2)
        assert out == ["stopped"]
    finally:
        lock.release()
    assert not lock.locked()


def test_stop_cuts_a_reply_that_hasnt_started():
    release = threading.Event()

    class Slow(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.flush()
            release.wait(10)  # still "thinking"

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        out = []

        def read():
            with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/", timeout=30) as r, \
                    jobs.abortable(r):
                return r.readline()

        t = _in_job(read, out)
        time.sleep(0.4)
        t0 = time.time()
        jobs.cancel()
        t.join(3)
        assert out == ["stopped"] and time.time() - t0 < 2
    finally:
        release.set()
        srv.shutdown()


def test_hooks_run_once_and_not_after_undo():
    seen = []
    out = []

    def work():
        undo = jobs.on_cancel(lambda: seen.append("a"))
        jobs.on_cancel(lambda: seen.append("b"))
        undo()
        while True:
            jobs.check()
            time.sleep(0.05)

    t = _in_job(work, out)
    time.sleep(0.2)
    jobs.cancel()
    jobs.cancel()
    t.join(2)
    time.sleep(0.2)
    assert out == ["stopped"] and seen == ["b"]


def test_threads_without_a_job_are_never_stopped():
    lock = activity.TrackedLock()
    jobs.cancel()
    assert lock.acquire()
    lock.release()


def test_a_cut_reply_is_stopped_even_when_it_looks_like_a_normal_end():
    class Ends:  # the cut arrives as a clean end of the reply: no error, just no more lines
        def close(self):
            pass

    out = []

    def work():
        with jobs.abortable(Ends()):
            jobs.current().event.set()
        return "finished"

    _in_job(work, out).join(2)
    assert out == ["stopped"]
