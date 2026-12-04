"""A question keeps running when the page's connection drops, and the page can reconnect and get the answer."""
import http.client
import json
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

from oracle import Oracle, jobs
from oracle.core import Answer
from oracle.server import make_handler


def events(raw: str) -> list:
    out = []
    for blk in raw.split("\n\n"):
        ev = [l[7:] for l in blk.splitlines() if l.startswith("event: ")]
        data = [l[6:] for l in blk.splitlines() if l.startswith("data: ")]
        if ev:
            out.append((ev[0], json.loads(data[0]) if data else None))
    return out


def server(monkeypatch, slow):
    o = Oracle(use_llm=False, web=False)
    monkeypatch.setattr(Oracle, "ask", lambda self, q, **k: slow(q, k))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(o))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_drop_then_reconnect_gets_the_answer(monkeypatch):
    finished = threading.Event()

    def slow(q, k):
        for i in range(6):
            k["on_status"](f"step {i}")
            time.sleep(0.25)
            jobs.check()
        finished.set()
        return Answer("42", "test", 0.9, [])
    srv = server(monkeypatch, slow)
    try:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
        c.request("POST", "/api/stream", json.dumps({"question": "life?"}), {"Content-Type": "application/json"})
        r = c.getresponse()
        first = r.read1(4096).decode()
        while "step 0" not in first:
            first += r.read1(4096).decode()
        job_id = [d for e, d in events(first) if e == "job"][0]
        got = len([e for e, _ in events(first) if e != "job"])
        c.close()  # the phone switched apps: the connection is gone
        assert finished.wait(5), "the question stopped when the connection dropped"
        raw = urllib.request.urlopen(f"http://127.0.0.1:{srv.server_port}/api/stream/{job_id}?from={got}").read().decode()
        evs = events(raw)
        assert evs[-1][0] == "answer" and evs[-1][1]["answer"] == "42"
        assert [d for e, d in evs if e == "status"][0] == f"step {got}"  # carries on from where it left off
        assert urllib.request.urlopen(f"http://127.0.0.1:{srv.server_port}/api/stream/{job_id}?from=0").status == 200
    finally:
        srv.shutdown()


def test_stop_still_stops(monkeypatch):
    def slow(q, k):
        for i in range(100):
            k["on_status"](f"step {i}")
            time.sleep(0.05)
            jobs.check()
        return Answer("never", "test", 0.9, [])
    srv = server(monkeypatch, slow)
    try:
        base = f"http://127.0.0.1:{srv.server_port}"
        def stop_soon():
            time.sleep(0.4)
            urllib.request.urlopen(urllib.request.Request(base + "/api/cancel", b"{}")).read()
        threading.Thread(target=stop_soon).start()
        req = urllib.request.Request(base + "/api/stream", json.dumps({"question": "x"}).encode(),
                                     {"Content-Type": "application/json"})
        evs = events(urllib.request.urlopen(req, timeout=10).read().decode())
        assert evs[-1][0] == "stopped" and not any(e == "answer" for e, _ in evs)
    finally:
        srv.shutdown()


def test_unknown_job(monkeypatch):
    srv = server(monkeypatch, lambda q, k: Answer("x", "t", 1, []))
    try:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{srv.server_port}/api/stream/nope?from=0")
            assert False
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        srv.shutdown()
