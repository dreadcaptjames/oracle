from oracle import desktop


def test_risky_steps_need_ok_and_ordinary_ones_dont():
    assert desktop.needs_ok({"tool": "click", "x": 1, "y": 1, "thought": "open the File menu"}) == ""
    assert desktop.needs_ok({"tool": "key", "keys": "ctrl+s", "thought": "save the project"}) == ""
    assert desktop.needs_ok({"tool": "click", "thought": "click Send on the email"})
    assert desktop.needs_ok({"tool": "key", "keys": "shift+delete"})
    assert desktop.needs_ok({"tool": "click", "confirm": "upload the video to YouTube"})
    assert desktop.needs_ok({"tool": "open_app", "name": "DaVinci Resolve"}) == ""


def test_worker_compiles_and_has_the_failsafe():
    compile(desktop.WORKER, "worker", "exec")
    assert "FAILSAFE = True" in desktop.WORKER and "corner" in desktop.WORKER
