"""Stoppable work.

Stop works the same from every window and device (they all share one server), and it reaches other computers:
work sent to a paired computer is stopped there too.

A request's thread calls begin(); anything slow then calls check() between steps
(every progress message and every streamed token already does) and registers the
programs it starts with track(). cancel() — from the Stop button — marks every active
job cancelled and kills their programs, so check() raises Cancelled in the worker.
Threads without a job (e.g. background setup) are never affected.
"""
from __future__ import annotations

import subprocess
import sys
import threading


class Cancelled(BaseException):
    """BaseException (like KeyboardInterrupt) so generic `except Exception` handlers don't swallow a Stop."""


class Job:
    def __init__(self):
        self.event = threading.Event()
        self.procs: set = set()
        self.hooks: list = []  # run once on Stop: close a network reply, tell another computer, ...
        self.lock = threading.Lock()


_local = threading.local()
_active: set = set()
_active_lock = threading.Lock()


def begin() -> Job:
    job = Job()
    _local.job = job
    with _active_lock:
        _active.add(job)
    return job


def end():
    job = getattr(_local, "job", None)
    if job:
        with _active_lock:
            _active.discard(job)
    _local.job = None


def any_active() -> bool:
    """Is any request working right now (in any thread)?"""
    with _active_lock:
        return bool(_active)


def current() -> Job | None:
    return getattr(_local, "job", None)


def cancelled() -> bool:
    job = current()
    return bool(job and job.event.is_set())


def check():
    if cancelled():
        raise Cancelled("stopped")


def track(proc):
    job = current()
    if job:
        with job.lock:
            job.procs.add(proc)
        if job.event.is_set():
            _kill(proc)
    return proc


def on_cancel(fn):
    """Run fn() when this thread's job is stopped (right away if it already was). Returns a function that undoes it."""
    job = current()
    if job is None:
        return lambda: None
    with job.lock:
        job.hooks.append(fn)
    if job.event.is_set():
        _run(fn)

    def undo():
        with job.lock:
            if fn in job.hooks:
                job.hooks.remove(fn)
    return undo


def _run(fn):
    try:
        fn()
    except Exception:
        pass


def _shut(resp):
    """Cut a network reply so a thread waiting on it wakes up now, not when the next word arrives."""
    import socket
    sock = None
    try:
        sock = resp.fp.raw._sock
    except Exception:
        sock = getattr(resp, "sock", None)
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
    try:
        resp.close()
    except Exception:
        pass


class abortable:
    """with urlopen(...) as r, jobs.abortable(r): ... Stop cuts the reply at once (even while the other end is
    still thinking before its first word), and the reading thread gets Cancelled instead of a broken pipe."""

    def __init__(self, resp):
        self.resp = resp
        self.undo = None

    def __enter__(self):
        self.undo = on_cancel(lambda: _shut(self.resp))
        return self.resp

    def __exit__(self, kind, exc, tb):
        self.undo()
        # a cut reply can also look like a normal end (no error, just no more lines): that's still a Stop
        if cancelled() and not (kind and issubclass(kind, Cancelled)):
            raise Cancelled("stopped") from exc
        return False


def _kill(p):
    try:
        if p.poll() is None:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True,
                               creationflags=0x08000000)
            else:
                import os
                import signal
                try:
                    os.killpg(p.pid, signal.SIGKILL)  # whole process group when it has one
                except Exception:
                    p.kill()
    except Exception:
        pass


def cancel_one(job: Job):
    """Stop one job (e.g. a picture another computer asked for) and the programs it started."""
    job.event.set()
    with job.lock:
        procs, hooks = list(job.procs), list(job.hooks)
        job.hooks.clear()
    for p in procs:
        _kill(p)
    for fn in hooks:
        threading.Thread(target=_run, args=(fn,), daemon=True).start()


def cancel() -> int:
    """Stop everything in progress. Returns how many jobs were stopped."""
    with _active_lock:
        jobs = list(_active)
    for job in jobs:
        cancel_one(job)
    return len(jobs)
