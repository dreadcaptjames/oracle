"""Paint from reference pictures: an SDXL image model plus IP-Adapter (the pictures go straight into the model).

stable-diffusion.cpp has no image-prompt adapter, so this runs in ORACLE's private Python environment (the one the
style trainer uses) with Hugging Face diffusers. The adapter (IP-Adapter Plus for SDXL, ~0.9 GB) and its image
encoder (~2.5 GB) download once from Hugging Face. The references set the look; the text prompt sets the scene.
"""
from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import imagegen, setup

ADAPTER_REPO = os.environ.get("ORACLE_IPADAPTER_REPO", "h94/IP-Adapter")
ADAPTER_FILE = "ip-adapter-plus_sdxl_vit-h.safetensors"
FACE_ADAPTER_FILE = "ip-adapter-plus-face_sdxl_vit-h.safetensors"  # reads only the face: identity, not the photo
DEFAULT_STRENGTH = 0.6


def refs_dir() -> Path:
    d = imagegen.root() / "refs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def usable(model: dict) -> bool:
    return model.get("arch") == "sdxl"


def model_path(m: dict) -> Path:
    from . import imagemodels
    if m.get("builtin"):
        return imagegen.ensure_model()[0]
    return imagemodels.models_dir() / m["file"]


def generate(prompt: str, negative: str, refs: list, width: int = 1024, height: int = 1024, seed=None,
             model_id: str | None = None, steps: int | None = None, cfg: float | None = None,
             strength: float = DEFAULT_STRENGTH, loras: list | None = None, progress=None, face: bool = False) -> dict:
    """Paint one picture that follows the reference pictures' look. Returns like imagegen.generate."""
    from . import adult, imagemodels, taste_train
    adult.check(prompt)
    negative = adult.negative(negative)
    m = imagemodels.get(model_id)
    if not usable(m):
        raise imagegen.ImageError(f"{m['name']} can't paint from reference pictures (SDXL-family models can)")
    refs = [str(r) for r in refs if Path(r).exists()][:4]
    if not refs:
        raise imagegen.ImageError("the reference pictures are gone")
    preset = imagemodels.PRESETS[m["preset"]]
    py = taste_train.ensure_trainer(progress)
    seed = random.randint(1, 2**31 - 1) if seed in (None, "", -1) else int(seed)
    steps = int(steps or preset["steps"])
    cfg = float(cfg if cfg not in (None, "") else preset["cfg"])
    width, height = (max(512, min(int(v) // 64 * 64, 1536)) for v in (width, height))
    lora_used = []
    for l in loras or []:
        lm = imagemodels._load()["loras"].get(str(l.get("id")))
        if lm and (imagemodels.loras_dir() / lm["file"]).exists():
            lora_used.append({"id": lm["id"], "name": lm["name"], "file": str(imagemodels.loras_dir() / lm["file"]),
                              "weight": max(-2.0, min(float(l.get("weight", 0.8)), 2.0))})
    out = imagegen.images_dir() / f"oracle-{time.strftime('%Y%m%d-%H%M%S')}-{seed}.png"
    vae = imagegen.root() / "models" / imagegen.MODEL["vae_file"]
    job = {"model": str(model_path(m)), "vae": str(vae) if vae.exists() else "", "prompt": prompt,
           "negative": negative, "refs": refs, "width": width, "height": height, "steps": steps, "cfg": cfg,
           "seed": seed, "scale": max(0.1, min(float(strength), 1.0)), "out": str(out),
           "loras": [{"file": l["file"], "weight": l["weight"]} for l in lora_used],
           "repo": ADAPTER_REPO, "weight_name": FACE_ADAPTER_FILE if face else ADAPTER_FILE,
           "cache": str(imagegen.root() / "models" / "hf")}
    work = Path(tempfile.mkdtemp(prefix="oracle-ipa-"))
    (work / "job.json").write_text(json.dumps(job))
    (work / "worker.py").write_text(WORKER, encoding="utf-8")
    imagegen.free_gpu_memory()
    setup._say(progress, "painting from the reference pictures: loading the model")
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               HF_HOME=job["cache"])
    t0 = time.time()
    from . import jobs
    p = jobs.track(subprocess.Popen([str(py), str(work / "worker.py"), str(work / "job.json")], stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1, env=env, **kw))
    tail = []
    try:
        for line in p.stdout:
            line = line.rstrip()
            mm = re.match(r"ORACLE STEP (\d+) (\d+)", line)
            if mm:
                a, b = int(mm.group(1)), int(mm.group(2))
                setup._say(progress, f"painting from the reference pictures: step {a} of {b} ({a * 100 // max(b, 1)}%)")
            elif line.startswith("ORACLE "):
                setup._say(progress, line[7:][:200])
            elif line:
                tail = (tail + [line])[-8:]
        p.wait(timeout=1800)
        jobs.check()
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    if p.returncode != 0 or not out.exists():
        raise imagegen.ImageError("painting from references failed: " + (" ".join(tail[-3:])[:500] or f"exit {p.returncode}"))
    settings = {"model_id": m["id"], "model": m["name"], "preset": m["preset"], "steps": steps, "cfg": cfg,
                "sampler": "diffusers", "clip_skip": 0, "width": width, "height": height, "seed": seed,
                "loras": [{k: l[k] for k in ("id", "name", "weight")} for l in lora_used], "prompt": prompt,
                "negative": negative, "references": len(refs), "reference_strength": job["scale"]}
    return {"path": str(out), "seed": seed, "seconds": round(time.time() - t0, 1), "settings": settings}


WORKER = r'''
"""ORACLE: SDXL + IP-Adapter Plus, painting from reference pictures (diffusers)."""
import json, sys
job = json.load(open(sys.argv[1], encoding="utf-8"))
def say(m): print("ORACLE " + m, flush=True)
import torch
from PIL import Image
from diffusers import StableDiffusionXLPipeline, AutoencoderKL
from transformers import CLIPVisionModelWithProjection
if torch.cuda.is_available():
    dev, dtype = "cuda", torch.float16
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    dev, dtype = "mps", torch.float16
else:
    dev, dtype = "cpu", torch.float32
say("painting from the reference pictures: loading the model")
kw = {}
if job.get("vae"):
    kw["vae"] = AutoencoderKL.from_single_file(job["vae"], torch_dtype=dtype)
say("painting from the reference pictures: loading the reference reader (first time downloads ~3 GB)")
enc = CLIPVisionModelWithProjection.from_pretrained(job["repo"], subfolder="models/image_encoder", torch_dtype=dtype,
                                                    cache_dir=job["cache"])
pipe = StableDiffusionXLPipeline.from_single_file(job["model"], torch_dtype=dtype, image_encoder=enc, **kw)
pipe.load_ip_adapter(job["repo"], subfolder="sdxl_models", weight_name=job["weight_name"], cache_dir=job["cache"])
pipe.set_ip_adapter_scale(job["scale"])
names = []
for i, l in enumerate(job.get("loras") or []):
    try:
        pipe.load_lora_weights(l["file"], adapter_name=f"l{i}"); names.append((f"l{i}", l["weight"]))
    except Exception as e:
        say(f"skipping an add-on that didn't load ({str(e)[:80]})")
if names:
    pipe.set_adapters([n for n, _ in names], adapter_weights=[w for _, w in names])
pipe.to(dev)
try:
    pipe.enable_vae_tiling()
except Exception:
    pass
refs = [Image.open(p).convert("RGB") for p in job["refs"]]
total = int(job["steps"])
def cb(p, i, t, k):
    print(f"ORACLE STEP {i + 1} {total}", flush=True); return k
img = pipe(prompt=job["prompt"], negative_prompt=job["negative"] or None, ip_adapter_image=[refs],
           width=job["width"], height=job["height"], num_inference_steps=total, guidance_scale=job["cfg"],
           generator=torch.Generator("cpu").manual_seed(job["seed"]), callback_on_step_end=cb).images[0]
img.save(job["out"])
say("done")
'''


def open_images(subject: str, n: int = 12) -> list:
    """[{title, url, img}] from Wikimedia Commons and Openverse: no local search engine needed."""
    import json as _json
    import urllib.error
    import urllib.parse
    import urllib.request
    import time as _time
    ua = {"User-Agent": "ORACLE/1.0 (local assistant)"}
    out = []

    def get(url):
        for wait in (0, 2, 5):  # both services answer "too many requests" now and then: back off and retry
            _time.sleep(wait)
            try:
                return _json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=ua), timeout=12).read())
            except urllib.error.HTTPError as ex:
                if ex.code != 429:
                    raise
        return {}
    try:
        q = urllib.parse.urlencode({"action": "query", "format": "json", "generator": "search",
                                    "gsrsearch": f"{subject} filetype:bitmap", "gsrnamespace": 6,
                                    "gsrlimit": n, "prop": "imageinfo", "iiprop": "url|mime",
                                    "iiurlwidth": 1024})
        pages = (get(f"https://commons.wikimedia.org/w/api.php?{q}").get("query") or {}).get("pages") or {}
        for pg in sorted(pages.values(), key=lambda p: p.get("index", 0)):
            ii = (pg.get("imageinfo") or [{}])[0]
            img = ii.get("thumburl") or ii.get("url") or ""
            if img and "image/" in (ii.get("mime") or "image/"):
                out.append({"title": pg.get("title", ""), "url": ii.get("descriptionurl") or img, "img": img})
    except Exception:
        pass
    try:
        q = urllib.parse.urlencode({"q": subject, "page_size": min(n, 20)})
        for r in get(f"https://api.openverse.org/v1/images/?{q}").get("results") or []:
            img = r.get("url") or ""
            if img.startswith("http"):
                out.append({"title": r.get("title") or "", "url": r.get("foreign_landing_url") or img, "img": img})
    except Exception:
        pass
    return out


def fetch_pictures(subject: str, want: int, dest: Path) -> list:
    """Download up to `want` image-search results for the subject into dest (thumbnails and non-images skipped)."""
    import urllib.request
    from . import metasearch
    dest.mkdir(parents=True, exist_ok=True)
    try:
        hits = metasearch.images(subject, n=want * 3)
    except Exception:
        hits = []
    if len(hits) < want * 2:  # SearXNG not running yet (or thin): fall back to open image libraries
        seen = {h["img"] for h in hits}
        hits += [h for h in open_images(subject, want * 3) if h["img"] not in seen]
    files, got = [], set()
    for h in hits:
        if len(files) >= want:
            break
        try:
            req = urllib.request.Request(h["img"], headers={"User-Agent": "Mozilla/5.0"})
            data = urllib.request.urlopen(req, timeout=10).read(8_000_000)
            if len(data) < 8000 or not (data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"
                                         or data[8:12] == b"WEBP"):
                continue
            ext = "png" if data[:4] == b"\x89PNG" else "webp" if data[8:12] == b"WEBP" else "jpg"
            import hashlib
            h = hashlib.sha1(data).hexdigest()
            if h in got:  # the same picture hosted on several sites
                continue
            got.add(h)
            f = dest / f"ref{len(files) + 1}.{ext}"
            f.write_bytes(data)
            files.append(f)
        except Exception:
            continue
    return files
