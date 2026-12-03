import json
import threading

from oracle import app


class Ev:
    def __init__(self):
        self.items = []

    def __iadd__(self, f):
        self.items.append(f)
        return self

    def set(self, *a):
        for f in self.items:
            f(*a)


class Window:
    """Like the GTK window: asking for its size during "closing" would never return."""
    def __init__(self):
        class E:
            pass
        self.events = E()
        for n in ("resized", "moved", "closing"):
            setattr(self.events, n, Ev())

    def __getattr__(self, name):
        if name in ("width", "height", "x", "y"):
            threading.Event().wait()  # deadlock, as on Linux
        raise AttributeError(name)


def test_close_never_asks_the_window(tmp_path, monkeypatch):
    f = tmp_path / "geometry.json"
    monkeypatch.setattr(app, "_geometry_file", lambda: f)
    w = Window()
    app.remember_geometry(w)
    w.events.resized.set(1300.0, 900)  # floats, as macOS sends
    w.events.moved.set(40, 60)
    t = threading.Thread(target=w.events.closing.set, daemon=True)
    t.start()
    t.join(2)
    assert not t.is_alive(), "closing hung"
    assert json.loads(f.read_text()) == {"width": 1300, "height": 900, "x": 40, "y": 60}
