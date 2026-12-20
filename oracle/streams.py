"""Questions that keep running when the browser looks away.

A question asked from the window (or a phone) runs as a job of its own, not tied to the connection that started
it. Every event it produces (status, tokens, the answer) is kept, numbered, for 30 minutes after it finishes.
The page reads them live; if its connection drops (a phone switching apps, a screen lock, a page reload, a
signal blip) it reconnects with the number of events it already has and carries on from there. Only the Stop
button (/api/cancel) stops a job; a dropped connection never does.
"""
from __future__ import annotations

import secrets
import threading
import time

from . import jobs

KEEP = 30 * 60
_jobs: dict = {}
_lock = threading.Lock()


class StreamJob:
    def __init__(self):
        self.id = secrets.token_urlsafe(12)
        self.events: list = []
        self.done = False
        self.finished_at = 0.0
        self.cond = threading.Condition()

    def emit(self, kind: str, data):
        if kind == "status":
            from . import activity
            activity.status(data)
        with self.cond:
            self.events.append((kind, data))
            self.cond.notify_all()

    def finish(self):
        with self.cond:
            self.done = True
            self.finished_at = time.time()
            self.cond.notify_all()

    def read(self, start: int, timeout: float = 15.0):
        """Events from index `start` (waits up to `timeout` for new ones). Returns (events, done)."""
        with self.cond:
            if start >= len(self.events) and not self.done:
                self.cond.wait(timeout)
            return self.events[start:], self.done


def _prune():
    now = time.time()
    with _lock:
        for k in [k for k, j in _jobs.items() if j.done and now - j.finished_at > KEEP]:
            _jobs.pop(k, None)


def start(work, lock=None) -> StreamJob:
    """Run work(emit) in its own thread, as a stoppable job. work raises jobs.Cancelled when stopped."""
    _prune()
    job = StreamJob()
    with _lock:
        _jobs[job.id] = job

    from . import activity
    task, device = getattr(activity._local, "task", ""), getattr(activity._local, "device", "")

    def run():
        activity.set_task(task, device)
        jobs.begin()
        try:
            if lock is not None:
                with lock:
                    work(job.emit)
            else:
                work(job.emit)
        except jobs.Cancelled:
            job.emit("stopped", {"message": "Stopped."})
        except Exception as e:  # never leave the page waiting
            job.emit("error", str(e)[:500])
        finally:
            jobs.end()
            job.finish()
    threading.Thread(target=run, daemon=True, name=f"oracle-ask-{job.id[:6]}").start()
    return job


def get(job_id: str) -> StreamJob | None:
    with _lock:
        return _jobs.get(str(job_id))
