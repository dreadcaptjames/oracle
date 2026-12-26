"""Video models and the video studio, video export, and editing existing photos."""
import json
import shutil
import stat
import subprocess
import sys

import pytest

from oracle import imageedit, imagegen, videogen
from oracle.solvers.image import EditSolver, wants_edit
from oracle.solvers.video import VideoSolver

FAKE_SD = r'''#!%s
import sys, json, os
a = sys.argv[1:]
if "--help" in a:
    print("  -M vid_gen\n  --video-frames\n  --flow-shift\n  --sampling-method\n  --high-noise-diffusion-model\n"
          "  --high-noise-steps\n  --t5xxl\n  --ref-image\n  --guidance\n  --mask\n  --strength\n  --vae\n  --diffusion-fa\n"
          "  --offload-to-cpu\n  --vae-tiling\n  --clip-on-cpu"); sys.exit(0)
o = {a[i]: a[i+1] for i in range(len(a) - 1) if a[i].startswith("-")}
open(os.environ["ARGS_OUT"], "w").write(json.dumps(a))
if "vid_gen" in a:
    for i in range(3):
        open(os.path.join(os.getcwd(), f"clip_{i}.png"), "wb").write(b"x")
else:
    open(o["-o"], "wb").write(b"\x89PNG\r\n\x1a\n" + b"0" * 100)
'''

needs_posix = pytest.mark.skipif(sys.platform == "win32", reason="stand-in engine is a script")


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(imagegen.setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(imagegen, "free_gpu_memory", lambda **k: None)
    monkeypatch.setattr(imagegen, "gpu", lambda: {"vendor": "nvidia", "name": "RTX 3070 Ti", "vram_mb": 8192})
    sd = tmp_path / "image" / "runtime" / "bin" / "sd"
    sd.parent.mkdir(parents=True)
    sd.write_text(FAKE_SD % sys.executable); sd.chmod(sd.stat().st_mode | stat.S_IEXEC)
    args = tmp_path / "args.json"
    monkeypatch.setenv("ARGS_OUT", str(args))
    models = tmp_path / "image" / "models"; models.mkdir(parents=True)
    return {"root": tmp_path, "models": models, "args": lambda: json.loads(args.read_text())}


def touch_files(models, files):
    for name, *_ in files.values():
        (models / name).write_bytes(b"x")


def test_frame_counts_are_4k_plus_1():
    assert videogen.frames_for(4, 16) == 65 and videogen.frames_for(5, 24) == 121
    assert all((videogen.frames_for(s, 16) - 1) % 4 == 0 for s in (1, 2.5, 3, 7, 30))


def test_video_models_listing_and_default(engine):
    lst = videogen.listing()
    assert {m["id"] for m in lst["models"]} == set(videogen.MODELS) and lst["default"] == "wan22-5b"
    videogen.set_default("wan22-14b")
    assert videogen.model()["id"] == "wan22-14b"
    with pytest.raises(imagegen.ImageError):
        videogen.set_default("nope")


@needs_posix
def test_14b_uses_both_experts_and_chosen_settings(engine, monkeypatch):
    m = videogen.model("wan22-14b")
    touch_files(engine["models"], m["files"])
    monkeypatch.setattr(videogen, "to_mp4", lambda src, dest, fps=None: dest.write_bytes(b"mp4") or dest)
    monkeypatch.setattr(videogen, "probe", lambda p: {"seconds": 4.0, "width": 832, "height": 480})
    monkeypatch.setattr(videogen, "thumbnail", lambda p: p.with_suffix(".jpg"))
    v = videogen.generate("a fox runs", model_id="wan22-14b", seconds=4, fps=16, steps=12, cfg=4, seed=5)
    a = " ".join(engine["args"]())
    assert "--high-noise-diffusion-model" in a and "HighNoise" in a and "--steps 12" in a and "--cfg-scale 4" in a
    assert "--video-frames 65" in a and v["settings"]["model_id"] == "wan22-14b" and v["seed"] == 5


@needs_posix
def test_text_only_model_hands_photos_to_the_all_rounder(engine, monkeypatch):
    touch_files(engine["models"], videogen.model("wan22-5b")["files"])
    monkeypatch.setattr(videogen, "to_mp4", lambda src, dest, fps=None: dest.write_bytes(b"mp4") or dest)
    monkeypatch.setattr(videogen, "probe", lambda p: {"seconds": 2.0, "width": 832, "height": 480})
    monkeypatch.setattr(videogen, "thumbnail", lambda p: p.with_suffix(".jpg"))
    photo = engine["root"] / "p.png"; photo.write_bytes(b"x")
    v = videogen.generate("waves", model_id="wan21-1.3b", init_image=str(photo))
    assert v["settings"]["model_id"] == "wan22-5b" and "-i" in engine["args"]()


def test_video_plan_keeps_an_earlier_clips_settings(engine):
    st = VideoSolver(None).plan("make a video of a lighthouse in a storm", model_id="wan21-1.3b")
    assert st["model_id"] == "wan21-1.3b" and st["fps"] == 16 and (st["width"], st["height"]) == (832, 480)
    again = VideoSolver(None).plan("now at sunrise", base=dict(st, steps=30, seconds=6))
    assert again["model_id"] == "wan21-1.3b" and again["steps"] == 30 and again["seconds"] == 6


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_export_formats(engine):
    clip = videogen.videos_dir() / "oracle-test.mp4"
    subprocess.run([videogen.ffmpeg(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=s=160x96:d=1:r=8",
                    "-pix_fmt", "yuv420p", str(clip)], check=True)
    assert videogen.export(clip, "h264") == clip
    for fmt in ("gif", "webm", "frames"):
        out = videogen.export(clip, fmt)
        assert out.exists() and out.stat().st_size > 0
    with pytest.raises(imagegen.ImageError):
        videogen.export(clip, "avi")


def test_edit_requests_are_recognised():
    for q in ("change the background to a beach", "put her in a red leather jacket", "remove the car",
              "make him wear a tuxedo", "give her blue hair", "replace the sky with a sunset"):
        assert wants_edit(q), q
    for q in ("turn this into a watercolor painting", "what is in this photo?", "make it look like an anime"):
        assert not wants_edit(q), q


@needs_posix
def test_kontext_edit_command(engine, monkeypatch):
    monkeypatch.setattr(imageedit, "_size_for", lambda p, mp: (832, 1216))
    k = imageedit.kontext()
    for role, (name, *_) in k["files"].items():
        (engine["models"] / name).write_bytes(b"x")
    photo = engine["root"] / "me.png"; photo.write_bytes(b"x")
    a = EditSolver(None).solve("change the background to a snowy forest", photo)
    args = engine["args"]()
    j = " ".join(args)
    assert a.format == "image" and a.meta["edit"]["mode"] == "describe"
    assert "--ref-image" in j and "--cfg-scale 1.0" in j and "--guidance 2.5" in j and "Q4_K_S" in j  # 8 GB card
    assert "--offload-to-cpu" in j and "snowy forest" in j and "Keep the person" not in j


@needs_posix
def test_masked_repaint_passes_the_mask(engine, monkeypatch):
    monkeypatch.setattr(imageedit, "_size_for", lambda p, mp: (1024, 1024))
    monkeypatch.setattr(imageedit, "fit", lambda src, w, h, dest, gray=False: shutil.copy(src, dest) and dest)
    (engine["models"] / imagegen.MODEL["file"]).write_bytes(b"x"); (engine["models"] / imagegen.MODEL["vae_file"]).write_bytes(b"x")
    photo = engine["root"] / "me.png"; photo.write_bytes(b"x")
    mask = imageedit.save_mask("data:image/png;base64," + __import__("base64").b64encode(b"\x89PNG....").decode())
    a = EditSolver(None).masked({"prompt": "a red leather jacket", "strength": 1.0}, photo, mask)
    j = " ".join(engine["args"]())
    assert a.meta["edit"]["mode"] == "mask" and "--mask" in j and "--strength 1.00" in j
    with pytest.raises(imagegen.ImageError):
        imageedit.save_mask("data:image/png;base64,bm90IGEgcG5n")


def test_attached_photo_edit_routes_to_the_editor(monkeypatch, tmp_path):
    from oracle import attachments as att, core
    monkeypatch.setattr(att.setup, "data_dir", lambda: tmp_path)
    got = {}
    monkeypatch.setattr(core.Oracle, "_edit", lambda self, q, on_status, image, base=None:
                        got.setdefault("edit", (q, image)) and core.Answer("e", "image-edit", 1, []))
    o = core.Oracle()
    o.llm = type("L", (), {"available": lambda self: True, "model": "x"})()
    import io
    info = att.save("me.png", io.BytesIO(b"\x89PNG"), 4)
    o.ask("change the background to a beach", attachments=[info["id"]])
    assert got["edit"][0] == "change the background to a beach" and got["edit"][1].endswith("me.png")


def test_clipboard_read_never_raises(monkeypatch):
    from oracle import clipboard
    monkeypatch.setattr(clipboard.shutil, "which", lambda c: None)
    monkeypatch.setattr(clipboard, "_gtk", lambda: (_ for _ in ()).throw(RuntimeError("no display")))
    assert clipboard.read_text() == "" or sys.platform in ("win32", "darwin")


def test_edit_reference_is_turned_upright(tmp_path):
    from PIL import Image
    im = Image.new("RGB", (400, 200), "red")
    ex = im.getexif(); ex[0x0112] = 6  # stored sideways: "rotate 90° to view"
    src = tmp_path / "phone.jpg"; im.save(src, exif=ex)
    assert imageedit._upright_size(src) == (200, 400)
    out = imageedit.upright_ref(src, 128, 256, tmp_path / "r.png")
    assert Image.open(out).size == (128, 256)
    assert imageedit.changed(out, out) == 0


def test_video_default_follows_the_card(tmp_path, monkeypatch):
    from oracle import imagegen, videogen
    monkeypatch.setattr(imagegen, "root", lambda: tmp_path)
    monkeypatch.setattr(imagegen, "gpu", lambda: {"vendor": "amd", "vram_mb": 24560})
    assert videogen.default_id() == "ltx25"
    monkeypatch.setattr(imagegen, "gpu", lambda: {"vendor": "nvidia", "vram_mb": 8192})
    assert videogen.default_id() == "wan22-5b"
    videogen.set_default("wan21-1.3b")
    assert videogen.default_id() == "wan21-1.3b"


def test_ltx25_is_listed_and_picked_on_big_cards(monkeypatch, tmp_path):
    from oracle import videogen, imagegen
    monkeypatch.setattr(imagegen, "root", lambda: tmp_path)
    m = videogen.MODELS["ltx25"]
    assert m["family"] == "ltx" and {"llm", "audio_vae", "vae", "diffusion"} <= set(m["files"])
    monkeypatch.setattr(imagegen, "gpu", lambda: {"vram_mb": 24560})
    assert videogen.default_id() == "ltx25"
    monkeypatch.setattr(imagegen, "gpu", lambda: {"vram_mb": 16384})
    assert videogen.default_id() == "wan22-14b"
    assert videogen.frames_for(4, 24, 8) % 8 == 1


def test_moved_model_file_is_found_by_name():
    from oracle.videogen import _closest
    files = ["README.md", "LowNoise/Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf", "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf"]
    assert _closest("Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf", files) == files[1]
    assert _closest("ltx-2.5-22b-dev-transformer-Q8_0.gguf", ["ltx-2.5-22b-dev-Q8_0.gguf", "x.md"]) == "ltx-2.5-22b-dev-Q8_0.gguf"
    assert _closest("thing.gguf", ["other.safetensors"]) is None


def _fake_outputs(monkeypatch):
    monkeypatch.setattr(videogen, "to_mp4", lambda src, dest, fps=None, **k: dest.write_bytes(b"mp4") or dest)
    monkeypatch.setattr(videogen, "probe", lambda p: {"seconds": 2.0, "width": 1280, "height": 704})
    monkeypatch.setattr(videogen, "thumbnail", lambda p: p.with_suffix(".jpg"))


def _with_sigmas(engine):
    sd = engine["root"] / "image" / "runtime" / "bin" / "sd"
    sd.write_text(sd.read_text().replace('"  --offload-to-cpu', '"  --sigmas\\n  --offload-to-cpu'))
    imagegen._HELP_CACHE.clear()


@needs_posix
def test_fastwan_uses_the_documented_three_step_preset(engine, monkeypatch):
    _with_sigmas(engine)
    touch_files(engine["models"], videogen.model("wan22-5b-fast")["files"])
    _fake_outputs(monkeypatch)
    v = videogen.generate("waves", model_id="wan22-5b-fast")
    a = engine["args"](); o = {a[i]: a[i + 1] for i in range(len(a) - 1)}
    assert o["--steps"] == "3" and o["--cfg-scale"] == "1" and o["--sampling-method"] == "lcm"
    assert o["--sigmas"] == "1,0.757,0.522,0" and "--flow-shift" not in a
    assert v["settings"]["model_id"] == "wan22-5b-fast"
    videogen.generate("waves", model_id="wan22-5b-fast", steps=6)  # other step counts: no fixed 4-value schedule
    assert "--sigmas" not in engine["args"]()


@needs_posix
def test_fastwan_needs_an_engine_with_sigmas(engine, monkeypatch):
    imagegen._HELP_CACHE.clear()
    touch_files(engine["models"], videogen.model("wan22-5b-fast")["files"])
    with pytest.raises(imagegen.ImageError, match="newer|can't run"):
        videogen.generate("waves", model_id="wan22-5b-fast")
    m = {x["id"]: x for x in videogen.listing()["models"]}
    assert m["wan22-5b-fast"]["ready"] is False and "newer image engine" in m["wan22-5b-fast"]["note"]
    assert m["wan22-5b"]["ready"] is True


@needs_posix
def test_fastwan_photo_goes_to_the_all_rounder_with_its_own_settings(engine, monkeypatch):
    _with_sigmas(engine)
    touch_files(engine["models"], videogen.model("wan22-5b")["files"])
    _fake_outputs(monkeypatch)
    photo = engine["root"] / "p.png"; photo.write_bytes(b"x")
    v = videogen.generate("waves", model_id="wan22-5b-fast", init_image=str(photo), steps=3, cfg=1.0)
    a = engine["args"](); o = {a[i]: a[i + 1] for i in range(len(a) - 1)}
    assert v["settings"]["model_id"] == "wan22-5b" and o["--steps"] == "30" and o["--cfg-scale"] == "5"
    assert "--sigmas" not in a and o["--sampling-method"] == "euler"


def test_fastwan_plan_skips_the_painted_first_frame(engine, monkeypatch):
    monkeypatch.setattr(VideoSolver, "_json", lambda self, *a, **k: {"prompt": "waves rolling in at dusk, slow pan"})
    st = VideoSolver(None).plan("make a video of waves", model_id="wan22-5b-fast")
    assert st["model_id"] == "wan22-5b-fast" and st["keyframe"] is False and st["steps"] == 3


def test_speed_test_advises_fastwan():
    from oracle import benchmark
    tips = benchmark.advice({"gpu": {"vendor": "nvidia", "vram_mb": 8192}, "ram_gb": 32,
                             "video": [{"model_id": "wan22-5b", "seconds": 300}]})
    assert any("5B Fast" in t for t in tips)
    tips = benchmark.advice({"gpu": {"vendor": "nvidia", "vram_mb": 8192}, "ram_gb": 32,
                             "video": [{"model_id": "wan22-5b-fast", "seconds": 40}, {"model_id": "wan22-5b", "seconds": 300}]})
    assert any("7.5× quicker" in t for t in tips)


def _with_cache(engine):
    sd = engine["root"] / "image" / "runtime" / "bin" / "sd"
    sd.write_text(sd.read_text().replace('"  --offload-to-cpu', '"  --cache-mode\\n  --sigmas\\n  --offload-to-cpu'))
    imagegen._HELP_CACHE.clear()


@needs_posix
def test_video_uses_step_caching_by_default_but_not_on_three_step_models(engine, monkeypatch):
    _with_cache(engine)
    _fake_outputs(monkeypatch)
    for mid in ("wan22-5b", "wan22-5b-fast"):
        touch_files(engine["models"], videogen.model(mid)["files"])
    v = videogen.generate("waves", model_id="wan22-5b")
    a = engine["args"](); o = {a[i]: a[i + 1] for i in range(len(a) - 1)}
    assert o["--cache-mode"] == "easycache" and v["settings"]["step_cache"] is True
    v = videogen.generate("waves", model_id="wan22-5b-fast")
    assert "--cache-mode" not in engine["args"]() and v["settings"]["step_cache"] is False
    imagegen.set_step_cache("video", False)
    videogen.generate("waves", model_id="wan22-5b")
    assert "--cache-mode" not in engine["args"]()
    assert videogen.listing()["step_cache"] == {"video": False, "pictures": False}


def test_step_cache_picks_the_method_for_the_model_kind(engine):
    help_ = "  --cache-mode\n  --steps\n"
    assert imagegen.cache_args(help_, 30, "pictures", "sdxl") == []  # pictures: off until switched on
    imagegen.set_step_cache("pictures", True)
    assert imagegen.cache_args(help_, 30, "pictures", "sdxl") == ["--cache-mode", "ucache"]
    assert imagegen.cache_args(help_, 30, "pictures", "flux") == ["--cache-mode", "easycache"]
    assert imagegen.cache_args(help_, 8, "pictures", "sdxl") == []  # Lightning: too few steps to skip any
    assert imagegen.cache_args("  --steps\n", 30, "pictures", "sdxl") == []  # older engine
    with pytest.raises(imagegen.ImageError):
        imagegen.set_step_cache("music", True)


def test_kept_loaded_server_gets_step_caching_through_the_prompt():
    from oracle import sdserver
    start, pic = sdserver.split(["sd", "-m", "x.safetensors", "-p", "a cat", "--steps", "30", "--cache-mode", "ucache"])
    assert "--cache-mode" not in start and "ucache" not in start
    body = sdserver.request_body(pic)
    assert body["prompt"] == 'a cat<sd_cpp_extra_args>{"cache_mode": "ucache"}</sd_cpp_extra_args>'
