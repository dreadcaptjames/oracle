from oracle.solvers import video
from oracle.solvers.video import keep_names, VideoSolver


def test_keep_names_restores_model_numbers():
    assert keep_names("make a video of the SR-71 taking off", "a black jet").startswith("SR-71")
    assert keep_names("the SR-71 taking off", "The SR-71 Blackbird") == "The SR-71 Blackbird"


def test_render_paints_first_frame_then_animates(monkeypatch, tmp_path):
    s = VideoSolver(None)
    seen = {}
    monkeypatch.setattr(s, "keyframe", lambda st, on_status=None: str(tmp_path / "k.png"))

    def gen(*a, **k):
        seen.update(k)
        raise RuntimeError("stop")
    monkeypatch.setattr(video.videogen, "generate", gen)
    st = {"prompt": "SR-71 takes off", "keyframe": True, "init_image": None, "first_frame": "SR-71 on runway",
          "model_id": "wan22-5b", "shape": "landscape", "width": 832, "height": 480, "seconds": 3, "fps": 16,
          "steps": 20, "cfg": 5, "flow_shift": 3, "seed": None, "negative": "", "expanded": True, "question": "q"}
    try:
        s.render(st)
    except Exception:
        pass
    assert seen.get("init_image") == str(tmp_path / "k.png")
