import threading
from oracle import activity


def test_lock_tracks_task_and_progress():
    lk = activity.TrackedLock()
    activity.set_task("Painting a picture", "this PC")
    with lk:
        activity.status("sampling step 5/20")
        s = activity.snapshot()
        assert s["busy"] and s["task"] == "Painting a picture" and s["percent"] == 25.0 and "5/20" in s["step"]
        activity.status("downloading 80%")
        assert activity.snapshot()["percent"] == 80.0
    assert not activity.snapshot()["busy"] and lk.locked() is False


def test_label_for_path():
    assert activity.label_for_path("/api/image/paint") == "Painting a picture"
    assert activity.label_for_path("/api/video/render") == "Making a video"
