"""Video engine: detection, frame ordering, MP4 encoding, slideshows, seekable serving."""
import json
import subprocess
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from oracle import Oracle, imagegen, videogen
from oracle.server import make_handler
from oracle.solvers import video as video_solver
from oracle.solvers.video import length_of, mode_of, shape_of, wants_video


def _ffmpeg_ok():
    try:
        return subprocess.run([videogen.ffmpeg(), "-version"], capture_output=True).returncode == 0
    except Exception:
        return False


needs_ffmpeg = pytest.mark.skipif(not _ffmpeg_ok(), reason="ffmpeg not available")


def _png(path, color="red", size="320x240"):
    subprocess.run([videogen.ffmpeg(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c={color}:s={size}",
                    "-frames:v", "1", str(path)], check=True)
    return str(path)


@pytest.mark.parametrize("q", ["make a video of a drone shot over a forest", "generate a short clip of waves",
                               "create a slideshow of an autumn cabin", "animate a candle flickering",
                               "render a timelapse of clouds over mountains"])
def test_detects_video_requests(q):
    assert wants_video(q)


@pytest.mark.parametrize("q", ["write a python script to trim a video", "what movie won best picture in 2020",
                               "convert this video to mp4", "make a video player in html", "generate an image of a cat"])
def test_leaves_other_requests_alone(q):
    assert not wants_video(q)


def test_mode_shape_length():
    assert mode_of("make a slideshow of the sea") == "slides" and mode_of("make a video of the sea") == "text"
    assert shape_of("a vertical video for tiktok") == "portrait"
    assert length_of("make a longer clip of rain") == "long" and length_of("a short clip of rain") == "short"


def test_frames_sort_numerically():
    names = [Path(f"clip_{i}.png") for i in (10, 2, 0, 1, 64)]
    assert [p.name for p in sorted(names, key=videogen._frame_number)] == \
        ["clip_0.png", "clip_1.png", "clip_2.png", "clip_10.png", "clip_64.png"]


@needs_ffmpeg
def test_frames_become_a_playable_mp4(tmp_path):
    for i, c in enumerate(["red", "green", "blue"] * 8):
        _png(tmp_path / f"frame_{i:05d}.png", c)
    out = videogen.to_mp4(tmp_path / "frame_%05d.png", tmp_path / "clip.mp4", fps=24)
    info = videogen.probe(out)
    assert info["width"] == 320 and info["height"] == 240 and 0.9 <= info["seconds"] <= 1.1
    assert videogen.thumbnail(out).exists()


@needs_ffmpeg
def test_slideshow_length_and_size(tmp_path, monkeypatch):
    monkeypatch.setattr(imagegen.setup, "data_dir", lambda: tmp_path)
    colors = iter(["red", "green", "blue"])
    monkeypatch.setattr(imagegen, "generate",
                        lambda *a, **k: {"path": _png(tmp_path / f"s{next(colors)}.png", size="1216x832")})
    v = videogen.slideshow(["a", "b", "c"], "landscape", seconds_per_shot=2.0)
    assert (v["width"], v["height"]) == (1280, 720)
    assert abs(v["duration"] - (3 * 2.0 - 2 * 0.8)) < 0.2  # three shots minus two crossfades


def test_video_engine_is_updated_when_it_cannot_film(tmp_path, monkeypatch):
    monkeypatch.setattr(imagegen.setup, "data_dir", lambda: tmp_path)
    old = tmp_path / "image" / "runtime" / "sd"
    old.parent.mkdir(parents=True); old.write_text("x")
    monkeypatch.setattr(imagegen, "_supported", lambda b: "--vae")  # image-only build
    fetched = []
    monkeypatch.setattr(imagegen, "gpu", lambda: {"vendor": None})

    def fake_urlopen(*a, **k):
        fetched.append(True)
        raise OSError("offline")
    monkeypatch.setattr(imagegen.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(OSError):
        imagegen.ensure_runtime(need_video=True)
    assert fetched and not old.exists()  # the old engine was removed and a new one requested


def test_failures_are_reported_not_raised(monkeypatch):
    def boom(*a, **k):
        raise imagegen.ImageError("the GPU ran out of memory")
    monkeypatch.setattr(video_solver.videogen, "generate", boom)
    a = Oracle(use_llm=False).ask("make a video of waves at sunset")
    assert a.solver == "video" and "ran out of memory" in a.answer


def test_video_served_with_ranges(tmp_path, monkeypatch):
    monkeypatch.setattr(videogen, "videos_dir", lambda: tmp_path)
    (tmp_path / "x.mp4").write_bytes(bytes(range(256)) * 4)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Oracle(use_llm=False)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/api/video/file/x.mp4", headers={"Range": "bytes=10-19"})
        r = urllib.request.urlopen(req)
        assert r.status == 206 and r.headers["Content-Range"] == "bytes 10-19/1024" and r.read() == bytes(range(10, 20))
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"http://127.0.0.1:{srv.server_port}/api/video/file/..%2Fsecret.mp4")
    finally:
        srv.shutdown()


def test_choosing_a_default_keeps_other_video_settings(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(imagegen.setup, "data_dir", lambda: tmp_path)
    p = imagegen.root() / "video-settings.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"keyframe": False}))
    videogen.set_default("wan22-5b")
    assert json.loads(p.read_text()) == {"keyframe": False, "default": "wan22-5b"}
    assert videogen.default_id() == "wan22-5b"
    p.write_text("not json")
    videogen.set_default("wan21-1.3b")
    assert videogen.default_id() == "wan21-1.3b"
