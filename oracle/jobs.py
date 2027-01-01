"""Stoppable work.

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
        for p in list(job.procs):
            _kill(p)


def cancel() -> int:
    """Stop everything in progress. Returns how many jobs were stopped."""
    with _active_lock:
        jobs = list(_active)
    for job in jobs:
        cancel_one(job)
    return len(jobs)
