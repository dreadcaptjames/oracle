import json, subprocess
from pathlib import Path
import pytest
from oracle import videoedit, videogen


def test_options_read_plain_words():
    o = videoedit.options("make a tiktok under 8 MB")
    assert o["vertical"] and o["max_mb"] == 8 and o["target"] == 60
    assert videoedit.options("for discord, 2 minutes")["max_mb"] == 10
    assert videoedit.options("a 90 second highlight")["target"] == 90


def test_clean_merges_and_clamps():
    s = videoedit.clean([{"start": 5, "end": 7}, {"start": 0, "end": 2}, {"start": 6.5, "end": 30}, {"start": "x"}], 20)
    assert [(a["start"], a["end"]) for a in s] == [(0.0, 2.15), (4.85, 20)]


def test_dead_air_and_captions():
    tr = [(1.0, 2.0, "hi"), (2.5, 3.0, "there"), (8.0, 9.0, "later")]
    segs = videoedit.dead_air(tr, 10)
    assert len(segs) == 2
    assert "hi" in videoedit.srt(segs, tr) and "TITLE" in videoedit.edl(segs, Path("a.mp4"), "t")


class FakeLLM:
    def generate(self, ask, system=None, **k):
        return json.dumps({"title": "Best bits", "segments": [{"start": 0.5, "end": 1.5, "why": "a"},
                                                              {"start": 3, "end": 4, "why": "b"}]})


def test_edit_cuts_a_real_clip(tmp_path, monkeypatch):
    try:
        ff = videogen.ffmpeg()
    except Exception:
        pytest.skip("no ffmpeg")
    src = tmp_path / "in.mp4"
    subprocess.run([ff, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=30:duration=5",
                    "-f", "lavfi", "-i", "sine=duration=5", "-shortest", "-pix_fmt", "yuv420p", str(src)], check=True)
    monkeypatch.setattr(videogen, "videos_dir", lambda: tmp_path)
    monkeypatch.setattr(videoedit, "look", lambda *a, **k: [])
    import oracle.transcribe as t
    monkeypatch.setattr(t, "transcribe", lambda *a, **k: {"segments": [[0.6, 1.4, "hello"]]})
    r = videoedit.edit(FakeLLM(), src, "shorts")
    assert len(r["segments"]) == 2 and (r["width"], r["height"]) == (1080, 1920)
    assert 2 <= r["duration"] <= 3 and Path(r["path"]).with_suffix(".edl").exists()
