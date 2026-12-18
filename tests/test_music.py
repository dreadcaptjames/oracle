"""Music: theory, arranging, MIDI files, rendering, request routing, and the song-engine worker."""
import json
import os
import struct
import sys
import textwrap
from pathlib import Path

import pytest

from oracle import Oracle, music, songgen
from oracle.solvers import music as music_solver
from oracle.solvers.music import mode_of, user_lyrics, wants_music

SF2 = os.environ.get("ORACLE_TEST_SF2", "/usr/share/sounds/sf2/FluidR3_GM.sf2")


def test_chords_and_keys():
    assert music.parse_chord("F#m7") == (6, (0, 3, 7, 10))
    assert music.parse_chord("Bbmaj7") == (10, (0, 4, 7, 11))
    assert music.parse_chord("C/E")[0] == 0 and music.parse_chord("Gsus4")[1] == (0, 5, 7)
    root, scale, mode = music.parse_key("D minor")
    assert root == 2 and mode == "minor" and scale == music.SCALES["minor"]
    with pytest.raises(ValueError):
        music.parse_chord("H7")


def test_plans_are_cleaned_up():
    p = music.normalise({"tempo": 999, "style": "nonsense", "instruments": {"lead": "kazoo"},
                         "sections": [{"name": "a", "bars": 500, "chords": ["Am", "zzz"]}]}, "a lo-fi beat")
    assert p["tempo"] == 180 and p["style"] == "lofi" and p["lead_inst"] in music.GM
    assert p["sections"] == [] or all(s["bars"] <= 32 for s in p["sections"])
    assert sum(s["bars"] for s in music.normalise({}, "")["sections"]) > 0


def test_arrangement_ranges():
    p = music.normalise({"style": "pop", "key": "G major", "seed": 7}, "")
    tracks, length = music.arrange(p)
    assert length > 0 and all(tracks[k] for k in ("chords", "bass", "lead", "drums"))
    assert all(0 <= n <= 127 and 1 <= v <= 127 and d > 0 for t in tracks.values() for _, d, n, v in t)
    assert max(n for *_, n, _ in tracks["bass"]) < min(n for *_, n, _ in tracks["lead"])  # bass under melody
    assert music.arrange(p)[0] == tracks  # same seed, same piece


def test_midi_file_is_valid(tmp_path):
    p = music.normalise({"style": "jazz", "seed": 3}, "")
    tracks, _ = music.arrange(p)
    f = tmp_path / "x.mid"
    music.write_midi(f, p, tracks)
    data = f.read_bytes()
    assert data[:4] == b"MThd"
    fmt, ntrk, ppq = struct.unpack(">HHH", data[8:14])
    assert fmt == 1 and ntrk == 1 + sum(1 for t in tracks.values() if t) and ppq == 480
    pos, seen = 14, 0
    while pos < len(data):
        assert data[pos:pos + 4] == b"MTrk"
        size = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        assert data[pos + 8 + size - 3:pos + 8 + size] == b"\xff\x2f\x00"  # every track ends properly
        pos += 8 + size; seen += 1
    assert seen == ntrk


@pytest.mark.skipif(not Path(SF2).exists(), reason="no General MIDI SoundFont on this machine")
def test_compose_renders_audio(tmp_path, monkeypatch):
    pytest.importorskip("tinysoundfont")
    monkeypatch.setattr(music.setup, "data_dir", lambda: tmp_path)
    monkeypatch.setenv("ORACLE_SOUNDFONT", SF2)
    r = music.compose({"style": "lofi", "sections": [{"name": "a", "bars": 4, "chords": ["Am7", "Dm7"]}]})
    base = tmp_path / "music" / r["base"]
    assert all(base.with_suffix(x).exists() for x in (".mid", ".wav", ".mp3"))
    assert 8 < r["duration"] < 30 and len(r["peaks"]) > 50 and max(r["peaks"]) > 0.1


@pytest.mark.parametrize("q", ["write a lo-fi hip-hop track about coding", "make a song about summer with female vocals",
                               "compose a calm piano piece", "generate an 8-bit chiptune", "make me a lullaby"])
def test_detects_music_requests(q):
    assert wants_music(q)


@pytest.mark.parametrize("q", ["who sang Bohemian Rhapsody", "write lyrics for a song about rain", "make a playlist",
                               "write a python script to play music", "recommend some jazz albums"])
def test_leaves_other_requests_alone(q):
    assert not wants_music(q)


def test_modes_and_lyrics():
    assert mode_of("compose a melody") == "compose" and mode_of("make a pop song") == "song"
    assert user_lyrics("make a song with lyrics: under neon rain we run, chasing echoes of the sun") \
        == "under neon rain we run, chasing echoes of the sun"


@pytest.mark.parametrize("platform, arch, want", [
    ("win32", "amd64", "cpython-3.11.14+20260101-x86_64-pc-windows-msvc-install_only.tar.gz"),
    ("linux", "amd64", "cpython-3.11.14+20260101-x86_64-unknown-linux-gnu-install_only.tar.gz"),
    ("darwin", "arm64", "cpython-3.11.14+20260101-aarch64-apple-darwin-install_only.tar.gz"),
])
def test_picks_portable_python(monkeypatch, platform, arch, want):
    names = [f"cpython-3.11.{p}+20260101-{t}-install_only.tar.gz" for p in (9, 14)
             for t in ("x86_64-pc-windows-msvc", "x86_64-unknown-linux-gnu", "aarch64-apple-darwin")]
    names += ["cpython-3.12.1+20260101-x86_64-pc-windows-msvc-install_only.tar.gz",
              "cpython-3.11.14+20260101-x86_64-pc-windows-msvc-debug-full.tar.zst"]
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(songgen.setup, "_arch", lambda: arch)
    assert songgen._pick_python([{"name": n} for n in names], "3.11")["name"] == want


FAKE_ACESTEP = '''
import os, struct, sys, wave
class ACEStepPipeline:
    def __init__(self, checkpoint_dir=None, dtype="bfloat16", cpu_offload=False):
        self.args = (dtype, cpu_offload)
    def __call__(self, audio_duration=60.0, prompt="", lyrics="", infer_step=60, manual_seeds=None, save_path=None, format="wav"):
        for i in (10, 30, 60):
            sys.stderr.write(f"\\r{i}/60 [00:01, 30.0it/s]"); sys.stderr.flush()
        with wave.open(os.path.join(save_path, "out.wav"), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050)
            w.writeframes(b"".join(struct.pack("<h", (i * 97) % 20000 - 10000) for i in range(22050)))
        with open(os.path.join(save_path, "..", "seen.json"), "w") as f:
            import json; json.dump({"prompt": prompt, "lyrics": lyrics, "seeds": manual_seeds, "args": self.args}, f)
'''


def test_song_worker_end_to_end(tmp_path, monkeypatch):
    pkg = tmp_path / "pkg" / "acestep"; pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(""); (pkg / "pipeline_ace_step.py").write_text(FAKE_ACESTEP)
    monkeypatch.setattr(music.setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(songgen, "ensure_packages", lambda progress=None: Path(sys.executable))
    monkeypatch.setattr(songgen.imagegen, "free_gpu_memory", lambda **k: None)
    monkeypatch.setattr(songgen.imagegen, "gpu", lambda: {"vendor": "nvidia", "name": "RTX"})
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "pkg"))
    notes = []
    r = songgen.generate("indie pop, female vocal", "[verse]\nhello", 30, seed=5, progress=notes.append)
    seen = json.loads((tmp_path / "music" / "seen.json").read_text())
    assert seen == {"prompt": "indie pop, female vocal", "lyrics": "[verse]\nhello", "seeds": [5], "args": ["bfloat16", True]}
    assert (tmp_path / "music" / (r["base"] + ".mp3")).exists() and abs(r["duration"] - 1.0) < 0.1
    assert "composing: 100%" in notes and "loading the song model" in " ".join(notes) or "downloading the song model" in " ".join(notes)


def test_failures_are_reported_not_raised(monkeypatch):
    def boom(*a, **k):
        raise songgen.ImageError("installing the song engine failed: no network")
    monkeypatch.setattr(music_solver.songgen, "generate", boom)
    a = Oracle(use_llm=False).ask("make a song about the sea")
    assert a.solver == "music" and "no network" in a.answer


def test_capitalised_instrument_names_are_understood():
    p = music.normalise({"instruments": {"chords": "Electric Piano", "bass": "Fingered  Bass", "lead": "Banjo"}}, "lofi beat")
    assert (p["chords_inst"], p["bass_inst"]) == ("electric piano", "fingered bass")
    assert p["lead_inst"] in music.GM  # unknown names fall back to the style's own


LYRICS = """# Highway Home
**Verse 1:**
Am        F
I left the city lights behind
A coffee cup and a worried mind

Chorus
[Am]Take me down the highway home
Where the tall pines grow

Verse 2:
Rusty truck and a radio
Singing songs I used to know

(Chorus x2)

## Chords
Verse: Am F C G"""


def test_lyrics_are_read_into_sections():
    from oracle.writing import singable, looks_like_lyrics
    s = singable(LYRICS)
    assert s.count("[chorus]") == 3 and s.count("[verse]") == 2
    assert "Am" not in s and "Chords" not in s and "Highway Home" not in s.split("\n")[0]
    assert looks_like_lyrics(LYRICS)


def test_from_lyrics_records_a_song_and_never_falls_back_to_midi(monkeypatch):
    seen = {}

    class LLM:
        def available(self): return True
        def generate(self, prompt, system="", temperature=0.5):
            seen["prompt"] = prompt
            return '{"title": "Highway Home", "genre": "americana, folk rock", "bpm": 92, "vocal": "warm male vocal", ' \
                   '"instruments": "acoustic guitar, pedal steel", "mood": "nostalgic", "production": "warm analog"}'

    def fake(tags, lyrics, dur, progress=None, steps=None, quality=None):
        seen.update(tags=tags, lyrics=lyrics, dur=dur, steps=steps)
        return {"base": "x", "duration": dur, "render_seconds": 1, "peaks": [], "seed": 1}
    monkeypatch.setattr(music_solver.songgen, "generate", fake)
    a = music_solver.MusicSolver(LLM()).from_lyrics(LYRICS, vocal="female", quality="studio")
    assert a.format == "audio" and a.meta["title"] == "Highway Home"
    assert "female lead vocal" in seen["tags"] and "real instruments" in seen["tags"] and "92 bpm" in seen["tags"]
    assert seen["steps"] == 100 and seen["lyrics"].count("[chorus]") == 3 and 30 <= seen["dur"] <= 240
    assert "take me down the highway home" in seen["prompt"].lower()

    def boom(*a, **k):
        raise RuntimeError("no GPU")
    monkeypatch.setattr(music_solver.songgen, "generate", boom)
    a = music_solver.MusicSolver(LLM()).from_lyrics(LYRICS)
    assert a.meta["kind"] == "unknown" and "no GPU" in a.answer


def test_song_engine_repairs_mismatched_packages_once(monkeypatch):
    monkeypatch.setenv("ORACLE_SONG_ENGINE", "torch")
    from oracle import songgen
    calls = []

    def gen(*a):
        calls.append("gen")
        if len(calls) == 1:
            raise songgen.ImageError("the song engine failed: operator torchvision::nms does not exist")
        return {"ok": True}
    monkeypatch.setattr(songgen, "_generate", gen)
    monkeypatch.setattr(songgen, "repair", lambda progress=None: calls.append("repair"))
    assert songgen.generate("pop", "[verse]\nhi") == {"ok": True}
    assert calls == ["gen", "repair", "gen"]


def test_gpu_setup_tries_settings_until_one_runs(monkeypatch, tmp_path):
    from oracle import songgen, imagegen, enhance
    monkeypatch.setattr(songgen, "env_dir", lambda: tmp_path)
    monkeypatch.setattr(songgen, "ensure_python", lambda progress=None: tmp_path / "py")
    monkeypatch.setattr(imagegen, "gpu", lambda: {"vendor": "amd", "vram_mb": 24000})
    monkeypatch.setattr(enhance, "amd_env", lambda: {})
    tried = []

    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "10.3.0")  # a stray global setting
    monkeypatch.setattr(songgen, "torch_lib_dir", lambda: None)

    def probe(py, env):
        tried.append((env.get("ROCR_VISIBLE_DEVICES"), env.get("HSA_OVERRIDE_GFX_VERSION")))
        ok = env.get("ROCR_VISIBLE_DEVICES") == "0" and "HSA_OVERRIDE_GFX_VERSION" not in env
        return {"float32": "ok" if ok else "HIP error: invalid device function", "bfloat16": "nope", "float16": "ok"}
    monkeypatch.setattr(songgen, "_probe", probe)
    cfg = songgen.gpu_setup(force=True)
    assert cfg["env"]["ROCR_VISIBLE_DEVICES"] == "0" and cfg["env"]["HSA_OVERRIDE_GFX_VERSION"] is None
    assert cfg["dtype"] == "float16" and tried[:3] == [(None, "10.3.0"), (None, None), ("0", None)]
    env = songgen.apply_env({"HSA_OVERRIDE_GFX_VERSION": "10.3.0", "PATH": "x"}, cfg["env"])
    assert env == {"PATH": "x", "ROCR_VISIBLE_DEVICES": "0"}


def test_gpu_report_is_readable(monkeypatch):
    from oracle import songgen
    r = songgen._gpu_report([{"env": {"ROCR_VISIBLE_DEVICES": "0"}, "clean": True, "torch": "2.8.0+rocm6.4", "hip": "6.4",
                              "arches": ["gfx1100"], "devices": [{"name": "AMD Radeon RX 7900 XTX", "arch": "gfx1100"}],
                              "float32": "HIP error: invalid device function"}])
    assert "PyTorch 2.8.0+rocm6.4" in r and "RX 7900 XTX (gfx1100)" in r and "system settings removed" in r


def test_device_error_triggers_gpu_test_and_retry(monkeypatch):
    monkeypatch.setenv("ORACLE_SONG_ENGINE", "torch")
    from oracle import songgen
    calls = []

    def gen(*a):
        calls.append("gen")
        if len(calls) == 1:
            raise songgen.ImageError("the song engine failed: HIP error: invalid device function")
        return {"ok": True}
    monkeypatch.setattr(songgen, "_generate", gen)
    monkeypatch.setattr(songgen, "gpu_setup", lambda progress=None, force=False: calls.append("probe") or {"env": {}})
    assert songgen.generate("pop", "[verse]\nhi") == {"ok": True} and calls == ["gen", "probe", "gen"]


def test_gpu_setup_puts_pytorchs_own_libraries_first(monkeypatch, tmp_path):
    from oracle import songgen, imagegen, enhance
    lib = tmp_path / "python" / "lib" / "python3.11" / "site-packages" / "torch" / "lib"
    lib.mkdir(parents=True)
    monkeypatch.setattr(songgen, "env_dir", lambda: tmp_path)
    monkeypatch.setattr(songgen, "ensure_python", lambda progress=None: tmp_path / "py")
    monkeypatch.setattr(imagegen, "gpu", lambda: {"vendor": "amd", "vram_mb": 24000})
    monkeypatch.setattr(enhance, "amd_env", lambda: {})
    monkeypatch.setenv("ROCM_PATH", "/opt/rocm")
    seen = []

    def probe(py, env):
        seen.append(env.get("LD_LIBRARY_PATH"))
        ok = env.get("LD_LIBRARY_PATH") == str(lib) and "ROCM_PATH" not in env
        return {"float32": "ok" if ok else "HIP error: invalid device function", "bfloat16": "ok"}
    monkeypatch.setattr(songgen, "_probe", probe)
    cfg = songgen.gpu_setup(force=True)
    assert cfg["env"]["LD_LIBRARY_PATH"] == str(lib) and cfg["dtype"] == "bfloat16" and len(seen) == 2


def test_amd_moves_to_newest_rocm_pytorch_when_nothing_runs(monkeypatch, tmp_path):
    from oracle import songgen, imagegen, enhance, music
    monkeypatch.setattr(music, "music_dir", lambda: tmp_path)
    monkeypatch.setattr(songgen, "env_dir", lambda: tmp_path)
    monkeypatch.setattr(songgen, "ensure_python", lambda progress=None: tmp_path / "py")
    monkeypatch.setattr(songgen, "torch_lib_dir", lambda: None)
    monkeypatch.setattr(imagegen, "gpu", lambda: {"vendor": "amd", "vram_mb": 24000})
    monkeypatch.setattr(enhance, "amd_env", lambda: {})
    monkeypatch.setattr(songgen.sys, "platform", "linux")
    monkeypatch.setattr(songgen, "rocm_indexes", lambda: ["rocm10.1", "rocm7.1", "rocm6.4"])
    monkeypatch.setattr(songgen, "_has_wheels", lambda tag, pyver="cp311": tag != "rocm10.1")  # empty folder
    pips = []
    monkeypatch.setattr(songgen, "_pip", lambda py, args, progress, label: pips.append(args))
    monkeypatch.setattr(songgen.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "2.10.0\n"})())
    upgraded = {"done": False}

    def probe(py, env):
        return {"float32": "ok" if upgraded["done"] else "HIP error: invalid device function", "bfloat16": "ok"}
    monkeypatch.setattr(songgen, "_probe", probe)
    real = songgen._upgrade_rocm

    def up(progress=None):
        r = real(progress); upgraded["done"] = r; return r
    monkeypatch.setattr(songgen, "_upgrade_rocm", up)
    cfg = songgen.gpu_setup(force=True)
    assert cfg["dtype"] == "bfloat16" and "https://download.pytorch.org/whl/rocm7.1" in pips[0]
    e = songgen.engine()
    assert e["torch_index_amd"].endswith("rocm7.1") and e["torch"] == ["torch==2.10.0"] and e["rocm_upgraded"] == "rocm7.1"
    assert songgen._upgrade_rocm() is False  # only once


def test_cpp_song_engine_runs_lm_then_synth(monkeypatch, tmp_path):
    from oracle import songcpp, songgen, music, imagegen
    monkeypatch.setattr(music, "music_dir", lambda: tmp_path)
    monkeypatch.setattr(songcpp, "home", lambda: tmp_path / "eng")
    (tmp_path / "eng").mkdir()
    monkeypatch.setattr(songcpp, "ensure_programs", lambda progress=None: tmp_path / "eng" / "bin")
    monkeypatch.setattr(songcpp, "ensure_models", lambda progress=None, dit="turbo": tmp_path / "eng" / "models")
    monkeypatch.setattr(imagegen, "free_gpu_memory", lambda **k: None)
    monkeypatch.setattr(music, "to_mp3", lambda wav, mp3, level=True: mp3.write_bytes(b"x"))
    monkeypatch.setattr(music, "peaks", lambda wav: [0.1])
    import wave
    calls = []

    def run(args, cwd, progress, phase):
        calls.append(Path(args[0]).stem)
        if "ace-lm" in args[0]:
            req = json.loads((cwd / "request.json").read_text())
            assert req["lyrics"].startswith("[verse]") and req["caption"] == "sea shanty" and req["duration"] == 95
            assert req["inference_steps"] == 60 and req["synth_model"] == "acestep-v15-sft-Q8_0.gguf" and "MIDI" in req["lm_negative_prompt"]
            (cwd / "request0.json").write_text(json.dumps(req))
        else:
            with wave.open(str(cwd / "request00.wav"), "wb") as w:
                w.setnchannels(2); w.setsampwidth(2); w.setframerate(44100); w.writeframes(b"\0" * 44100 * 4)
        return []
    monkeypatch.setattr(songcpp, "_run", run)
    monkeypatch.setattr(songcpp.subprocess, "run", lambda a, **k: __import__("shutil").copy(a[a.index("-i") + 1], a[-1]))
    r = songcpp.generate("sea shanty", "[verse]\nheave away", 95, seed=7, steps=60)
    assert calls == ["ace-lm", "ace-synth"] and r["duration"] == 1.0 and r["seed"] == 7
    assert not any(p.name.startswith("work-") for p in tmp_path.iterdir())  # cleaned up


def test_song_engine_prefers_cpp(monkeypatch):
    from oracle import songcpp, songgen
    monkeypatch.delenv("ORACLE_SONG_ENGINE", raising=False)
    monkeypatch.setattr(songcpp, "available", lambda: True)
    monkeypatch.setattr(songcpp, "generate", lambda *a, **k: {"engine": "cpp"})
    monkeypatch.setattr(songgen, "_generate", lambda *a, **k: {"engine": "torch"})
    assert songgen.generate("pop", "[verse]\nhi") == {"engine": "cpp"}
    assert songgen.engine_name() == "ACE-Step 1.5"


def test_song_quality_picks_the_recording_model(monkeypatch):
    from oracle import songcpp
    monkeypatch.setattr(songcpp.imagegen, "gpu", lambda: {"vram_mb": 24000})
    assert [songcpp.dit_for(q) for q in ("draft", "standard", "studio")] == ["turbo", "xl-sft", "xl-sft"]
    monkeypatch.setattr(songcpp.imagegen, "gpu", lambda: {"vram_mb": 8000})
    assert songcpp.dit_for("studio") == "sft"


def test_extract_stems_runs_one_pass_per_new_track(monkeypatch, tmp_path):
    import json as _j
    import wave
    from oracle import music, songcpp
    monkeypatch.setattr(music, "music_dir", lambda: tmp_path)
    with wave.open(str(tmp_path / "s1.wav"), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(48000); w.writeframes(b"\0" * 48000 * 4)
    (tmp_path / "s1.stem-bass.wav").write_bytes(b"x")  # already made: reused
    monkeypatch.setattr(songcpp, "ensure_programs", lambda p=None: tmp_path)
    monkeypatch.setattr(songcpp, "ensure_models", lambda p=None, dit="turbo": tmp_path)
    monkeypatch.setattr(songcpp.imagegen, "free_gpu_memory", lambda **k: None)
    reqs = []

    def run(args, cwd, progress, phase):
        reqs.append(_j.loads((cwd / "request.json").read_text()))
        (cwd / "out.wav").write_bytes(b"w")
    monkeypatch.setattr(songcpp, "_run", run)
    monkeypatch.setattr(songcpp.subprocess, "run", lambda a, **k: Path(a[-1]).write_bytes(b"s"))
    out = songcpp.extract_stems("s1", ["vocals", "bass", "nonsense"])
    assert out == {"bass": "s1.stem-bass.wav", "vocals": "s1.stem-vocals.wav"}
    assert [r["track"] for r in reqs] == ["vocals"] and reqs[0]["task_type"] == "extract"
    assert "sft" in reqs[0]["synth_model"] and not list(tmp_path.glob("work-*"))


def test_mixdown_saves_the_rendered_wav_as_a_new_song(monkeypatch, tmp_path):
    import io
    import threading
    import urllib.request
    import wave
    from http.server import ThreadingHTTPServer
    from oracle import music, server
    from oracle.core import Oracle
    monkeypatch.setattr(music, "music_dir", lambda: tmp_path)
    monkeypatch.setattr(music, "to_mp3", lambda w, m, level=True: Path(m).write_bytes(b"mp3"))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(48000); w.writeframes(b"\0" * 48000 * 4 * 2)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(Oracle(use_llm=False, web=False)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        u = f"http://127.0.0.1:{srv.server_port}/api/audio/mixdown?base=song-1.mix-old"
        o = json.loads(urllib.request.urlopen(urllib.request.Request(u, data=buf.getvalue(), method="POST",
                                                                     headers={"Content-Type": "audio/wav"})).read())
        assert o["base"].startswith("song-1.mix-") and o["base"] != "song-1.mix-old" and o["duration"] == 2.0
        assert (tmp_path / f"{o['base']}.wav").exists() and (tmp_path / f"{o['base']}.mp3").exists()
        bad = urllib.request.Request(u, data=b"not a wav" * 10, method="POST", headers={"Content-Type": "audio/wav"})
        try:
            urllib.request.urlopen(bad)
            assert False
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        srv.shutdown()


def test_lyrics_with_a_chord_chart_first_can_still_be_sung():
    from oracle.writing import song_sections
    t = "# Salt\n## Chords\nVerse: Am G Am\nChorus: C G\n\n## Lyrics\n[Verse 1]\nOh the wind cuts cold\n[Chorus]\nHeave away\n"
    assert song_sections(t) == [("[verse]", ["Oh the wind cuts cold"]), ("[chorus]", ["Heave away"])]
    assert song_sections("[Verse]\nla la\n\n## Chords\nAm G") == [("[verse]", ["la la"])]
