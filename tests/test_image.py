"""Image engine: request detection, picking the right build, resumable downloads, painting (stand-in engine)."""
import json
import os
import stat
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from oracle import Oracle, imagegen
from oracle.solvers import image as image_solver
from oracle.solvers.image import plain_prompt, shape_of, wants_image

ASSETS = [{"name": n, "browser_download_url": "http://x/" + n} for n in [
    "sd-master-abc-bin-win-cuda12-x64.zip", "cudart-sd-bin-win-cu12-x64.zip", "sd-master-abc-bin-win-avx2-x64.zip",
    "sd-master-abc-bin-win-vulkan-x64.zip", "sd-master-abc-bin-Darwin-macOS-15.7-arm64.zip",
    "sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64.zip", "sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64-rocm.zip"]]


@pytest.mark.parametrize("q", ["generate an image of a lighthouse at dusk", "draw a cat wearing a spacesuit",
                               "paint a misty forest", "create a phone wallpaper of the northern lights",
                               "an illustration of a fox reading a book"])
def test_detects_image_requests(q):
    assert wants_image(q)


@pytest.mark.parametrize("q", ["write a python function to resize an image", "create a logo for ORACLE",
                               "design a landing page", "convert this image to grayscale with opencv",
                               "Who painted the Mona Lisa?", "explain how image generation works"])
def test_leaves_other_requests_alone(q):
    assert not wants_image(q)


def test_shapes_and_plain_prompt():
    assert shape_of("a phone wallpaper of stars") == "portrait"
    assert shape_of("desktop wallpaper of a forest") == "wide"
    assert plain_prompt("generate an image of a red fox") == "a red fox"


@pytest.mark.parametrize("platform, vendor, want", [
    ("win32", "nvidia", ["sd-master-abc-bin-win-cuda12-x64.zip", "cudart-sd-bin-win-cu12-x64.zip"]),
    ("win32", None, ["sd-master-abc-bin-win-avx2-x64.zip"]),
    ("darwin", "apple", ["sd-master-abc-bin-Darwin-macOS-15.7-arm64.zip"]),
    ("linux", None, ["sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64.zip"]),
])
def test_picks_the_right_build(monkeypatch, platform, vendor, want):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(imagegen.setup, "_arch", lambda: "arm64" if platform == "darwin" else "amd64")
    assert [a["name"] for a in imagegen._pick_asset(ASSETS, {"vendor": vendor})] == want


def test_download_resumes(tmp_path, monkeypatch):
    data = os.urandom(300_000)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            rng = self.headers.get("Range")
            start = int(rng.split("=")[1].split("-")[0]) if rng else 0
            self.send_response(206 if rng else 200)
            self.send_header("Content-Length", str(len(data) - start)); self.end_headers()
            self.wfile.write(data[start:])
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    dest = tmp_path / "m.bin"
    (tmp_path / "m.bin.part").write_bytes(data[:120_000])  # an earlier, interrupted download
    try:
        imagegen.download(f"http://127.0.0.1:{srv.server_port}/m", dest)
        assert dest.read_bytes() == data and not (tmp_path / "m.bin.part").exists()
    finally:
        srv.shutdown()


FAKE_SD = r'''#!%s
import sys
a = sys.argv[1:]
if "--help" in a:
    print("  --vae [VAE]\n  --sampling-method\n  --vae-tiling"); sys.exit(0)
o = {a[i]: a[i+1] for i in range(len(a) - 1) if a[i].startswith("-")}
for i in (1, 2, 3, 4):
    print(f"  |=====>   | {i}/4 - 0.2s/it", flush=True)
open(o["-o"], "wb").write(b"\x89PNG\r\n\x1a\n" + b"0" * 100)
'''


@pytest.mark.skipif(sys.platform == "win32", reason="stand-in engine is a script")
def test_paints_with_progress(tmp_path, monkeypatch):
    monkeypatch.setattr(imagegen.setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(imagegen, "free_gpu_memory", lambda **k: None)
    sd = tmp_path / "image" / "runtime" / "bin" / "sd"
    sd.parent.mkdir(parents=True)
    sd.write_text(FAKE_SD % sys.executable); sd.chmod(sd.stat().st_mode | stat.S_IEXEC)
    models = tmp_path / "image" / "models"; models.mkdir(parents=True)
    (models / imagegen.MODEL["file"]).write_bytes(b"x"); (models / imagegen.MODEL["vae_file"]).write_bytes(b"x")
    notes = []
    out = imagegen.generate("a red fox", width=832, height=1216, seed=7, progress=notes.append)
    assert out["seed"] == 7 and open(out["path"], "rb").read(4) == b"\x89PNG"
    assert "painting: step 4 of 4 (100%)" in notes


def test_routes_and_reports_failures_without_crashing(monkeypatch):
    def boom(*a, **k):
        raise imagegen.ImageError("the GPU ran out of memory")
    monkeypatch.setattr(image_solver.imagegen, "generate", boom)
    monkeypatch.setattr(image_solver.imagegen, "gpu", lambda: {"vendor": "nvidia", "name": "RTX 3070 Ti"})
    a = Oracle(use_llm=False).ask("draw a cat wearing a spacesuit")
    assert a.solver == "image" and "ran out of memory" in a.answer and a.confidence == 0


def test_amd_gpu_picks_the_discrete_card(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    for card, vendor, vram, name in (("card0", "0x1002", 512 * 2**20, "Raphael iGPU"),
                                     ("card1", "0x1002", 24 * 2**30, "AMD Radeon RX 7900 XTX"),
                                     ("card2", "0x8086", 8 * 2**30, "Intel")):
        d = tmp_path / card / "device"; d.mkdir(parents=True)
        (d / "vendor").write_text(vendor + "\n"); (d / "mem_info_vram_total").write_text(str(vram))
        (d / "product_name").write_text(name); (d / "device").write_text("0x744c")
    g = imagegen.amd_gpu(str(tmp_path))
    assert g["vendor"] == "amd" and g["vram_mb"] == 24576 and "7900 XTX" in g["name"]


def test_linux_amd_gets_the_vulkan_build(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(imagegen.setup, "_arch", lambda: "amd64")
    assets = ASSETS + [{"name": "sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip", "browser_download_url": "x"}]
    assert [a["name"] for a in imagegen._pick_asset(assets, {"vendor": "amd"})] == \
        ["sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip"]
    assert [a["name"] for a in imagegen._pick_asset(ASSETS, {"vendor": "amd"})] == \
        ["sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64-rocm.zip"]  # no Vulkan build: ROCm
    assert [a["name"] for a in imagegen._pick_asset(ASSETS, {"vendor": None})] == \
        ["sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64.zip"]
