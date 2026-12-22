import json
import time
from datetime import datetime

import pytest

from oracle import schedules, setup, library
from oracle.core import Answer


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(library, "index_soon", lambda: None)
    monkeypatch.setattr(schedules, "wake", lambda: None)
    return tmp_path


@pytest.mark.parametrize("text,when,what", [
    ("every morning at 8 summarise the news", {"kind": "daily", "time": "08:00", "days": list(range(7))}, "summarise the news"),
    ("every evening at 6:30 check my shows", {"kind": "daily", "time": "18:30", "days": list(range(7))}, "check my shows"),
    ("every monday at 9am plan my week", {"kind": "daily", "time": "09:00", "days": [0]}, "plan my week"),
    ("every weekday at 7:15 traffic", {"kind": "daily", "time": "07:15", "days": [0, 1, 2, 3, 4]}, "traffic"),
    ("every day at noon lunch ideas", {"kind": "daily", "time": "12:00", "days": list(range(7))}, "lunch ideas"),
    ("every 3 hours check the price", {"kind": "every", "minutes": 180}, "check the price"),
    ("every minute spam", {"kind": "every", "minutes": 15}, "spam"),
])
def test_parse(text, when, what):
    assert schedules.parse(text) == (when, what)


def test_parse_needs_when():
    assert schedules.parse("summarise the news")[0] is None


def test_next_run_daily_and_weekdays():
    fri_9 = datetime(2026, 12, 18, 9, 0).timestamp()  # a Friday
    nxt = datetime.fromtimestamp(schedules.next_run({"kind": "daily", "time": "08:00", "days": [0, 1, 2, 3, 4]}, fri_9))
    assert (nxt.weekday(), nxt.hour) == (0, 8)
    same_day = datetime.fromtimestamp(schedules.next_run({"kind": "daily", "time": "10:00", "days": list(range(7))}, fri_9))
    assert (same_day.day, same_day.hour) == (18, 10)


def test_describe():
    assert schedules.describe({"kind": "daily", "time": "08:00", "days": list(range(5))}) == "weekdays at 8 am"
    assert schedules.describe({"kind": "every", "minutes": 180}) == "every 3 hours"


class FakeOracle:
    def __init__(self):
        self.asked = []

    def ask(self, q, web=None):
        self.asked.append(q)
        return Answer("Here is the news.", "llm", 0.9)


class NoLock:
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def locked(self): return False


def test_due_task_runs_and_lands_in_a_conversation():
    t, _ = schedules.from_text("schedule", "every morning at 8 summarise the news")
    o = FakeOracle()
    assert schedules._tick(o, NoLock(), now=t["next"] - 10) == 0
    assert schedules._tick(o, NoLock(), now=t["next"] + 1) == 1
    assert "summarise the news" in o.asked[0]
    c = library.get_conversation(schedules.conv_id(t))
    assert c["title"].startswith("⏰") and c["turns"][-1]["raw"] == "Here is the news."
    st = schedules.listing()[0]
    assert st["runs"] == 1 and st["next"] > t["next"] and st["last_note"].startswith("Done")


def test_watch_tells_only_on_change(monkeypatch):
    pages = iter(["a\nb\nprice 10", "a\nb\nprice 10", "a\nb\nprice 8"])
    monkeypatch.setattr(schedules, "_page_text", lambda url: next(pages))
    t, _ = schedules.from_text("watch", "https://shop.example/item tell me if the price drops")
    o = FakeOracle()
    for i in range(3):
        schedules._tick(o, NoLock(), now=time.time() + 1e6 * (i + 1))
    assert len(o.asked) == 1 and "+price 8" in o.asked[0] and "-price 10" in o.asked[0]


def test_pause_delete_and_hint():
    t, _ = schedules.from_text("schedule", "every 2 hours x")
    schedules.update(t["id"], enabled=False)
    assert schedules._tick(FakeOracle(), NoLock(), now=time.time() + 1e7) == 0
    assert schedules.delete(t["id"]) and schedules.listing() == []
    assert schedules.from_text("schedule", "summarise the news")[0] is None
    assert schedules.from_text("watch", "nothing here")[0] is None
