"""Settings → Speed test: how fast this computer runs ORACLE's models, and what would make it faster.

Measures the language model cold (loading from disk) and warm (already loaded), and optionally one test picture.
Results are kept in benchmark.json so a later run (after new hardware or a setting change) can be compared."""
from __future__ import annotations

import json
import os
import sys
import time

from . import perf, setup

PROMPT = ("Write a short paragraph (about 120 words) explaining why the sky looks blue during the day and red at "
          "sunset. Plain prose, no lists.")
KEEP = 10


def _path():
    return setup.data_dir() / "benchmark.json"


def history() -> list:
    try:
        return json.loads(_path().read_text())
    except Exception:
        return []


def last() -> dict | None:
    h = history()
    return h[-1] if h else None


def _llm_call(llm, model):
    rec = perf.start("speed test")
    try:
        llm._gen(PROMPT, 0.2, system="You are concise.", model=model, max_tokens=200)
    finally:
        perf.finish(rec)
    s = (rec.steps or [{}])[-1]
    return {"seconds": round(s.get("seconds", 0), 2), "load": s.get("load", 0), "tps": s.get("tps"),
            "prompt_tokens": s.get("prompt_tokens"),
            "prompt_tps": round(s["prompt_tokens"] / s["prompt_seconds"], 0) if s.get("prompt_seconds") else None}


VIDEO_TEST = ("wan22-5b-fast", "wan22-5b")  # compared side by side, when downloaded
VIDEO_PROMPT = "waves rolling onto a sandy beach at sunset, gentle camera pan"


def _video_test(progress=None) -> list:
    """A 2-second 640×352 clip from each downloaded Wan 2.2 5B model (never downloads one)."""
    from . import imagegen, videogen
    d, out = imagegen.root() / "models", []
    for mid in VIDEO_TEST:
        m = videogen.model(mid)
        if not all((d / f[0]).exists() for f in m["files"].values()):
            continue
        try:
            t0 = time.time()
            r = videogen.generate(VIDEO_PROMPT, model_id=mid, width=640, height=352, seconds=2, seed=1,
                                  progress=progress)
            st = r.get("settings") or {}
            out.append({"model_id": mid, "model": m["name"], "seconds": round(time.time() - t0, 1),
                        "steps": st.get("steps"), "file": os.path.basename(r["path"])})
        except Exception as e:
            if e.__class__.__name__ == "Cancelled":
                raise
            out.append({"model_id": mid, "model": m["name"], "error": str(e)[:300]})
    return out


def run(llm, picture: bool = False, progress=None, video: bool = False) -> dict:
    from . import peers
    with peers.local_only():  # a speed test times this computer, never another one on the network
        return _run(llm, picture, progress, video)


def _run(llm, picture: bool = False, progress=None, video: bool = False) -> dict:
    say = progress or (lambda m: None)
    from . import imagegen, devices
    g = imagegen.gpu() or {}
    out = {"at": time.strftime("%Y-%m-%d %H:%M"), "gpu": g, "ram_gb": round(setup.total_ram_gb(), 1),
           "cores": os.cpu_count() or 0, "platform": sys.platform, "llm_on_cpu": devices.cpu("text")}
    if llm is not None and llm.available():
        from .setup import effective
        model = effective(llm.model)
        out["model"] = model
        say("unloading the language model, to time a fresh load")
        imagegen.free_gpu_memory(keep_image_model=True)
        say(f"language model: loading {model} and writing a test paragraph")
        out["cold"] = _llm_call(llm, model)
        say("language model: the same again, already loaded")
        out["warm"] = _llm_call(llm, model)
    else:
        out["llm_error"] = "the language model isn't running"
    if picture:
        say("painting a test picture (512×512, the default model)")
        try:
            t0 = time.time()
            r = imagegen.generate("a red apple on a wooden table, soft window light", width=512, height=512, seed=1,
                                  progress=progress)
            st = r.get("settings") or {}
            out["picture"] = {"seconds": round(time.time() - t0, 1), "steps": st.get("steps"), "model": st.get("model"),
                              "kept_loaded": bool(st.get("kept_loaded")), "file": os.path.basename(r["path"])}
        except Exception as e:
            out["picture"] = {"error": str(e)[:300]}
    if video:
        say("filming a 2-second test clip with each downloaded Wan 2.2 5B model")
        out["video"] = _video_test(progress) or [{"error": "no Wan 2.2 5B video model is downloaded yet"}]
    out["advice"] = advice(out)
    h = (history() + [out])[-KEEP:]
    try:
        _path().parent.mkdir(parents=True, exist_ok=True)
        _path().write_text(json.dumps(h, indent=1))
    except Exception:
        pass
    return out


def advice(r: dict) -> list:
    """Plain suggestions from a result, most useful first."""
    tips = []
    g = r.get("gpu") or {}
    vram = g.get("vram_mb") or 0
    warm, cold = r.get("warm") or {}, r.get("cold") or {}
    tps = warm.get("tps") or 0
    if r.get("llm_on_cpu"):
        tips.append("The language model is set to run on the processor (Settings → Processing). If your graphics "
                    "card has 6 GB or more, switching it back to Automatic is usually several times faster.")
    if not g.get("vendor") or vram == 0:
        tips.append("No usable graphics card was found, so everything runs on the processor. A graphics card with "
                    "12–16 GB (for example an RTX 3060 12 GB, 4060 Ti 16 GB or 5060 Ti 16 GB) would make chat several "
                    "times faster and pictures minutes faster.")
    elif vram < 8000:
        tips.append(f"Your graphics card has {vram // 1024} GB. 12–16 GB lets bigger, smarter models stay entirely on "
                    "the card, and keeps the picture model loaded between pictures.")
    elif vram < 16000:
        tips.append(f"With {vram // 1024} GB, ORACLE reloads the picture model for each picture so the language model "
                    "has room. A 16 GB card keeps it loaded, which saves the loading time on every picture after the "
                    "first.")
    elif vram < 24000:
        tips.append("A 24 GB card (for example a used RTX 3090) would let ORACLE run the 27B language model fully on "
                    "the card: noticeably smarter answers at a similar speed.")
    if cold.get("load", 0) >= 15:
        tips.append(f"Loading the language model took {cold['load']:.0f}s. That points to a slow drive: keeping "
                    "models on an NVMe SSD (Settings → Storage → Move) usually cuts it to a few seconds.")
    if tps and tps < 8:
        tips.append(f"Writing runs at {tps:.0f} tokens/s, which feels slow. The model may not fit on the graphics card "
                    "and is spilling into system memory; a smaller context size (Settings → Processing) or a "
                    "smaller model helps.")
    if (r.get("ram_gb") or 0) < 16:
        tips.append(f"{r.get('ram_gb')} GB of system memory is tight: 32 GB stops models being pushed out while "
                    "other apps run.")
    pic = r.get("picture") or {}
    if pic.get("seconds") and pic.get("steps") and pic["seconds"] / max(1, pic["steps"]) > 3:
        tips.append("Pictures take over 3 seconds per step. The picture models with ‘Lightning’ or ‘Turbo’ in the name "
                    "(Settings → Pictures → Models) finish in 4–8 steps instead of 25–30.")
    vids = {v.get("model_id"): v for v in r.get("video") or [] if v.get("seconds")}
    if "wan22-5b" in vids and "wan22-5b-fast" not in vids:
        tips.append(f"The test clip took {vids['wan22-5b']['seconds']:.0f}s. Wan 2.2 5B Fast (Settings → Video models) "
                    "does it in 3 steps instead of 30, usually several times faster, at slightly softer detail.")
    elif "wan22-5b" in vids and "wan22-5b-fast" in vids and vids["wan22-5b-fast"]["seconds"]:
        x = vids["wan22-5b"]["seconds"] / vids["wan22-5b-fast"]["seconds"]
        if x >= 1.5:
            tips.append(f"Wan 2.2 5B Fast was {x:.1f}× quicker than the regular 5B here: a good default for drafts "
                        "(Settings → Video models), switching to the regular one for keepers.")
    try:
        from . import devices
        h = devices.helper_status()
        if not h["active"] and h["why"] == "not downloaded yet":
            tips.append("Download the small helper model (Settings → Speed): it handles follow-up questions and "
                        "search planning so the main model isn't kept busy.")
    except Exception:
        pass
    if not tips:
        tips.append("This computer is well set up for ORACLE. The biggest remaining speed-up would be a second "
                    "computer or a rented GPU sharing the work.")
    return tips
