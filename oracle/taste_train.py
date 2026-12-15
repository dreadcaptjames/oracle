"""Taste engine, Full tier: train a style add-on (a LoRA) from a style's examples.

The LoRA is trained for SDXL (the family of ORACLE's built-in picture model and most Civitai checkpoints) in the
private Python environment ORACLE already uses for PyTorch work, with Hugging Face diffusers + peft. Training runs as
a background process that reports progress, can be paused (it saves a checkpoint and stops) and resumed, and
survives the window closing. If ORACLE itself is closed mid-way, the job shows as paused and resumes from the last
checkpoint.

The result is saved in kohya format (the format Civitai LoRAs use) into ORACLE's LoRA folder and registered, so the
picture engine applies it like any other LoRA; the style remembers it and adds it automatically.

Training base: the picture model in use, when it's a regular SDXL checkpoint. ORACLE's built-in model is a 4-step
distilled one (SDXL-Lightning), which plain training would damage, so for it the LoRA is trained on standard SDXL
1.0 (a one-time ~7 GB download) — LoRAs trained on SDXL work on Lightning and on SDXL fine-tunes.
"""
from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import imagegen, setup, taste

SDXL_BASE = {"name": "Stable Diffusion XL 1.0", "file": "sd_xl_base_1.0.safetensors",
             "url": os.environ.get("ORACLE_SDXL_BASE_URL", "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0"
                                   "/resolve/main/sd_xl_base_1.0.safetensors")}
MIN_EXAMPLES = 5
PACKAGES = ["diffusers>=0.30", "peft>=0.12", "transformers>=4.40", "accelerate>=0.30", "safetensors>=0.4",
            "pillow", "numpy"]
_threads: dict = {}
_lock = threading.RLock()


# ---------------------------------------------------------------- state

def _state_path(pid: str) -> Path:
    return taste._dir(pid) / "train.json"


def state(pid: str) -> dict:
    try:
        st = json.loads(_state_path(pid).read_text())
    except Exception:
        st = {"status": "idle"}
    if st.get("status") in ("preparing", "training", "pausing") and not running(pid):
        st.update(status="paused", message="Interrupted (ORACLE was closed). Resume carries on from the last checkpoint.")
        if not (taste._dir(pid) / "train" / "checkpoint.pt").exists():
            st.update(status="idle", message="Interrupted before the first checkpoint. Start again.")
    return st


def _set(pid: str, **kw) -> dict:
    with _lock:
        st = state(pid) if _state_path(pid).exists() else {"status": "idle"}
        st.update(kw, updated=time.time())
        _state_path(pid).write_text(json.dumps(st))
    return st


def running(pid: str) -> bool:
    t = _threads.get(pid)
    return bool(t and t.is_alive())


# ---------------------------------------------------------------- what can be trained

def check(pid: str) -> dict:
    """{'ok': bool, 'reason': str, 'images': [...]} — whether this style can be trained now."""
    p = taste.load(pid)
    if not p:
        return {"ok": False, "reason": "no such style", "images": []}
    if taste.settings()["tier"] != "full":
        return {"ok": False, "reason": "Training needs the Full level (Settings → Taste engine).", "images": []}
    cap = capacity("sdxl")
    if not cap["ok"]:
        return {"ok": False, "reason": cap["reason"][:1].upper() + cap["reason"][1:] + ".", "images": []}
    if p.get("use") == "web":
        return {"ok": False, "reason": "Web design styles don't need training: they're a design system.", "images": []}
    images = [e for e in p["examples"] if e.get("file") and e.get("status") == "done"]
    if len(images) < MIN_EXAMPLES:
        return {"ok": False, "reason": f"Add at least {MIN_EXAMPLES} examples to train (this style has {len(images)}).",
                "images": images}
    return {"ok": True, "reason": "", "images": images}


def trigger_for(p: dict) -> str:
    """A rare word the LoRA learns to tie to the style (added to prompts that use it)."""
    return "ost" + re.sub(r"[^a-z0-9]", "", p["id"].lower())[-6:]


def caption(e: dict, trigger: str) -> str:
    v = e.get("vision") or {}
    bits = [f"{trigger} style"]
    if v.get("subject"):
        bits.append(v["subject"][:160])
    bits += (v.get("keywords") or [])[:6]
    return ", ".join(b for b in bits if b)


def plan(p: dict, n: int, vram_mb: int, arch: str = "sdxl") -> dict:
    """Steps, resolution and rank for the number of examples and the card's memory (smaller cards train at a lower
    resolution with a smaller add-on, which fits in less memory)."""
    cap = capacity(arch)
    cfg = {"steps": max(400, min(2000, 100 * n)), "resolution": 1024 if vram_mb >= 16000 else 768,
           "rank": 16, "lr": 1e-4, "mode": cap["mode"] or "normal", "arch": arch}
    if arch == "sd15":
        cfg["resolution"] = 512
    if cap["mode"] == "low":
        cfg.update(rank=8, resolution=640 if arch == "sdxl" else 512)
    elif cap["mode"] == "cpu":
        cfg.update(rank=8, resolution=448, steps=min(cfg["steps"], 400), lr=2e-4)
    return cfg


def capacity(arch: str = "sdxl", hw: dict | None = None) -> dict:
    """Whether this computer can train an add-on for the model family: {'ok', 'mode', 'reason'}.
    mode: 'normal'; 'low' (a smaller graphics card: lower resolution and a smaller add-on); 'cpu' (no usable
    graphics card: SD 1.5 only, on the processor, which takes hours)."""
    hw = hw or taste.hardware()
    g = hw.get("gpu") or {}
    vendor, vram, ram = g.get("vendor"), int(g.get("vram_mb") or 0), float(hw.get("ram_gb") or 0)
    plat = hw.get("platform") or ""
    xl = arch != "sd15"
    no = lambda r: {"ok": False, "mode": None, "reason": r}
    if vendor == "nvidia" or (vendor == "amd" and plat.startswith("linux")):
        normal, low = (11000, 7500) if xl else (6000, 3500)
        if vram >= normal:
            return {"ok": True, "mode": "normal", "reason": ""}
        if vram >= low:
            return {"ok": True, "mode": "low", "reason": "smaller graphics card: training at a lower resolution"}
        if xl:
            return no("this graphics card needs about 8 GB to learn for SDXL models; it can learn for SD 1.5 "
                      "models (pick one in Settings → Image models)" if vram >= 3500 else
                      "this graphics card has too little memory to train")
        return no("this graphics card has too little memory to train (about 4 GB needed)")
    if vendor == "apple":
        normal, low = (32, 24) if xl else (16, 12)
        if ram >= normal:
            return {"ok": True, "mode": "normal", "reason": ""}
        if ram >= low:
            return {"ok": True, "mode": "low", "reason": "less memory: training at a lower resolution"}
        return no("this Mac needs more memory to learn for SDXL models; it can learn for SD 1.5 models"
                  if xl and ram >= 12 else "this Mac has too little memory to train")
    if not xl and ram >= 16:
        return {"ok": True, "mode": "cpu", "reason": "no usable graphics card: training on the processor (takes hours)"}
    return no("training for SDXL models needs a graphics card; without one, ORACLE can learn for SD 1.5 models "
              "(needs 16 GB of memory)" if xl else "training on the processor needs 16 GB of memory")


def base_model(progress=None, arch: str = "sdxl") -> dict:
    """{'path', 'name', 'id', 'arch'} of the checkpoint to train on (see the module notes). arch 'sd15' trains on the
    SD 1.5 model in use, else on another SD 1.5 model that has been added (there's no built-in one)."""
    from . import imagemodels
    m = imagemodels.get(None)
    if arch == "sd15":
        cands = ([m] if m.get("arch") == "sd15" else []) + [x for x in imagemodels._load()["models"].values()
                                                             if x.get("arch") == "sd15"]
        for x in cands:
            f = imagemodels.models_dir() / x["file"]
            if f.exists():
                return {"path": str(f), "name": x["name"], "id": x["id"], "arch": "sd15"}
        raise ValueError("add an SD 1.5 picture model first (Settings → Image models)")
    if m.get("arch") == "sdxl" and not m.get("builtin") and m.get("preset") != "lightning":
        return {"path": str(imagemodels.models_dir() / m["file"]), "name": m["name"], "id": m["id"], "arch": "sdxl"}
    f = imagegen.root() / "models" / SDXL_BASE["file"]
    if not f.exists():
        from . import storage
        storage.need_space(f.parent, 7 * 2**30, "the training base model")
        imagegen.download(SDXL_BASE["url"], f, progress, f"downloading {SDXL_BASE['name']} for training (one time, ~7 GB)")
    return {"path": str(f), "name": SDXL_BASE["name"], "id": "sdxl-base", "arch": "sdxl"}


def ensure_trainer(progress=None) -> Path:
    """PyTorch (for this graphics card) plus the training libraries, in ORACLE's private environment."""
    from . import imageedit, songgen
    py = imageedit.ensure_segmenter(progress)  # PyTorch for this GPU (shared with the photo tools)
    stamp = songgen.env_dir() / "trainer.json"
    if not stamp.exists():
        songgen._pip(py, PACKAGES, progress, "installing the style trainer (one time)")
        stamp.write_text(json.dumps({"when": time.time()}))
    return py


# ---------------------------------------------------------------- the job

def start(pid: str, resume: bool = False) -> dict:
    with _lock:
        if running(pid):
            raise ValueError("this style is already training")
        c = check(pid)
        if not c["ok"]:
            raise ValueError(c["reason"])
        work = taste._dir(pid) / "train"
        if not resume:
            import shutil
            shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        (work / "stop").unlink(missing_ok=True)
        _set(pid, status="preparing", message="getting ready", step=0 if not resume else state(pid).get("step", 0),
             error="", started=time.time() if not resume else state(pid).get("started", time.time()))
        t = threading.Thread(target=_run, args=(pid, resume), daemon=True, name=f"train-{pid}")
        _threads[pid] = t
        t.start()
    return state(pid)


def pause(pid: str) -> dict:
    if not running(pid):
        raise ValueError("this style isn't training")
    (taste._dir(pid) / "train" / "stop").write_text("pause")
    return _set(pid, status="pausing", message="saving a checkpoint, then pausing")


def cancel(pid: str) -> dict:
    import shutil
    work = taste._dir(pid) / "train"
    if running(pid):
        (work / "stop").write_text("cancel")
        _threads[pid].join(timeout=120)
    shutil.rmtree(work, ignore_errors=True)
    return _set(pid, status="idle", message="Cancelled.", step=0)


def _run(pid: str, resume: bool):
    work = taste._dir(pid) / "train"
    say = lambda m: _set(pid, message=str(m)[:200])
    try:
        p = taste.load(pid)
        c = check(pid)
        if not c["ok"]:
            raise RuntimeError(c["reason"])
        py = ensure_trainer(say)
        base = base_model(say)
        g = imagegen.gpu()
        trig = trigger_for(p)
        cfg = plan(p, len(c["images"]), int(g.get("vram_mb") or 0), "sdxl")
        vae = imagegen.root() / "models" / imagegen.MODEL["vae_file"]
        job = dict(cfg, base=base["path"], vae=str(vae) if vae.exists() else "",
                   images=[str(taste._dir(pid) / "examples" / e["file"]) for e in c["images"]],
                   captions=[caption(e, trig) for e in c["images"]], out=str(work), resume=resume,
                   name=p["name"], trigger=trig, seed=random.randint(1, 2**31 - 1))
        (work / "job.json").write_text(json.dumps(job))
        (work / "worker.py").write_text(WORKER, encoding="utf-8")
        imagegen.free_gpu_memory()
        _set(pid, status="training", total=cfg["steps"], base=base["name"], message="starting")
        code, tail = _spawn(py, work, pid)
        if code == 3:
            how = (work / "stop").read_text() if (work / "stop").exists() else "pause"
            (work / "stop").unlink(missing_ok=True)
            if how == "cancel":
                return
            _set(pid, status="paused", message="Paused. Resume carries on from here.")
            return
        out = work / "style.safetensors"
        if code != 0 or not out.exists():
            raise RuntimeError(stop_reason(code, tail))
        info = install(pid, out, base, trig, cfg)
        import shutil
        shutil.rmtree(work, ignore_errors=True)  # the checkpoint and working copies aren't needed any more
        _set(pid, status="done", message="Trained. New pictures in this style use it automatically.",
             step=cfg["steps"], finished=time.time(), lora=info["id"])
    except Exception as ex:
        _set(pid, status="failed", error=str(ex)[:500], message="Training failed.")


def _spawn(py: Path, work: Path, pid: str) -> tuple:
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               MIOPEN_FIND_MODE=os.environ.get("MIOPEN_FIND_MODE", "FAST"))
    proc = subprocess.Popen([str(py), str(work / "worker.py"), str(work / "job.json")], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1, env=env, **kw)
    tail = []
    for line in proc.stdout:
        line = line.rstrip()
        m = re.match(r"ORACLE STEP (\d+) (\d+) ([\d.e+-]+|nan)", line)
        if m:
            _set(pid, step=int(m.group(1)), total=int(m.group(2)), loss=m.group(3),
                 message=f"step {m.group(1)} of {m.group(2)}")
        elif line.startswith("ORACLE "):
            _set(pid, message=line[7:][:200])
        elif line:
            tail = (tail + [line])[-8:]
    proc.wait()
    return proc.returncode, tail


def stop_reason(code: int, tail: list) -> str:
    """A readable reason the trainer stopped: its last real error, not library warnings."""
    lines = [l for l in tail if not re.search(r"Warning|warnings\.warn|^\s*$", l)]
    if code is not None and (code < 0 or code in (137, 139, 134)):
        sig = -code if code < 0 else code - 128
        why = {9: "the system ran out of memory and stopped it", 11: "it crashed inside the graphics driver",
               6: "it crashed inside the graphics driver"}.get(sig, f"the system stopped it (signal {sig})")
        return f"training stopped: {why}. Try again with fewer pictures, or close other programs using the graphics card."
    err = " ".join(lines[-3:])[:400]
    return "training stopped: " + (err or f"exit code {code}")


def install(pid: str, out: Path, base: dict, trig: str, cfg: dict) -> dict:
    """Move the trained LoRA into ORACLE's LoRA folder, register it, and attach it to the style."""
    import shutil
    from . import imagemodels
    p = taste.load(pid)
    dest = imagemodels.loras_dir() / f"taste-{pid}.safetensors"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(out, dest)
    info = imagemodels.register(dest, name=f"Style: {p['name']}", source="taste engine")
    with taste._lock:
        p = taste.load(pid)
        old = p.get("lora") or {}
        p["lora"] = {"id": info["id"], "file": dest.name, "trigger": trig, "base": base["name"],
                     "steps": cfg["steps"], "trained": time.time(), "weight": old.get("weight", 0.8),
                     "examples": len([e for e in p["examples"] if e.get("file")])}
        taste._write(p)
    return info


def set_weight(pid: str, weight: float) -> dict:
    with taste._lock:
        p = taste.load(pid) or taste._missing()
        if not p.get("lora"):
            raise ValueError("this style hasn't been trained")
        p["lora"]["weight"] = max(0.1, min(float(weight), 1.5))
        taste._write(p)
    return p


def forget(pid: str) -> dict:
    """Stop using (and delete) a style's trained add-on."""
    from . import imagemodels
    with taste._lock:
        p = taste.load(pid) or taste._missing()
        lo = p.pop("lora", None)
        taste._write(p)
    if lo:
        try:
            imagemodels.remove(lo["id"], "lora")
        except Exception:
            pass
    _set(pid, status="idle", message="")
    return p


def lora_for(style: dict, model: dict) -> dict | None:
    """The style's trained LoRA, as a picture-engine LoRA entry, when it fits the model being used."""
    lo = (style or {}).get("lora")
    if not lo or model.get("arch") != "sdxl":
        return None
    from . import imagemodels
    if not (imagemodels.loras_dir() / lo["file"]).exists():
        return None
    return {"id": lo["id"], "name": f"Style: {style['name']}", "weight": lo.get("weight", 0.8),
            "trigger": lo["trigger"]}


WORKER = r'''
"""ORACLE style trainer: an SDXL or SD 1.5 LoRA from a handful of examples (diffusers + peft)."""
import json, math, os, random, sys
job = json.load(open(sys.argv[1], encoding="utf-8"))
out = job["out"]
def say(m): print("ORACLE " + m, flush=True)
import torch
from PIL import Image, ImageOps
from diffusers import StableDiffusionXLPipeline, StableDiffusionPipeline, DDPMScheduler, AutoencoderKL
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from diffusers.utils import convert_state_dict_to_kohya
from safetensors.torch import save_file

if torch.cuda.is_available():
    dev, dtype = "cuda", (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    dev, dtype = "mps", torch.float32
else:
    dev, dtype = "cpu", torch.float32
random.seed(job["seed"]); torch.manual_seed(job["seed"])
XL = job.get("arch", "sdxl") != "sd15"
R = int(job["resolution"]) if XL else min(int(job["resolution"]), 512)
say("loading the base model")
kw = {}
if job.get("vae") and XL:
    kw["vae"] = AutoencoderKL.from_single_file(job["vae"], torch_dtype=torch.float32)
pipe = (StableDiffusionXLPipeline if XL else StableDiffusionPipeline).from_single_file(job["base"], torch_dtype=dtype, **kw)
encoders = [pipe.text_encoder] + ([pipe.text_encoder_2] if XL else [])
sched = DDPMScheduler.from_config(pipe.scheduler.config)

# 1) encode the examples once: latents (plus mirrored copies) and caption embeddings
say("preparing the examples")
pipe.vae.to(dev, dtype=torch.float32)
for e in encoders: e.to(dev)
data = []
with torch.no_grad():
    for path, cap in zip(job["images"], job["captions"]):
        im = ImageOps.fit(ImageOps.exif_transpose(Image.open(path)).convert("RGB"), (R, R), Image.LANCZOS)
        if XL:
            pe, _, pooled, _ = pipe.encode_prompt(cap, device=dev, num_images_per_prompt=1, do_classifier_free_guidance=False)
        else:
            pe, _ = pipe.encode_prompt(cap, dev, 1, False)
            pooled = torch.zeros(1)
        for flip in (False, True):
            x = ImageOps.mirror(im) if flip else im
            t = torch.from_numpy(__import__("numpy").array(x)).float().permute(2, 0, 1)[None] / 127.5 - 1
            lat = pipe.vae.encode(t.to(dev, torch.float32)).latent_dist.sample() * pipe.vae.config.scaling_factor
            data.append((lat.to("cpu", dtype), pe.to("cpu", dtype), pooled.to("cpu", dtype)))
pipe.vae.to("cpu")
for e in encoders: e.to("cpu")
if job.get("mode") in ("low", "cpu"):
    _unet = pipe.unet
    del encoders, pipe
    import gc; gc.collect()
    class _P: pass
    pipe = _P(); pipe.unet = _unet
if dev == "cuda":
    torch.cuda.empty_cache()

# 2) the LoRA on the UNet's attention layers
unet = pipe.unet
unet.requires_grad_(False)
unet.to(dev, dtype=dtype)
unet.add_adapter(LoraConfig(r=job["rank"], lora_alpha=job["rank"], init_lora_weights="gaussian",
                            target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
params = [p for p in unet.parameters() if p.requires_grad]
for p in params:
    p.data = p.data.float()
unet.enable_gradient_checkpointing()
opt = torch.optim.AdamW(params, lr=job["lr"], weight_decay=1e-2)
step = 0
ck = os.path.join(out, "checkpoint.pt")
if job.get("resume") and os.path.exists(ck):
    s = torch.load(ck, map_location="cpu")
    for p, v in zip(params, s["params"]):
        p.data.copy_(v.to(p.device))
    opt.load_state_dict(s["opt"]); step = s["step"]
    say(f"resuming at step {step}")
def save_ck():
    torch.save({"params": [p.detach().cpu() for p in params], "opt": opt.state_dict(), "step": step}, ck + ".tmp")
    os.replace(ck + ".tmp", ck)
ids = torch.tensor([[R, R, 0, 0, R, R]], device=dev, dtype=dtype)
total = int(job["steps"])
unet.train()
while step < total:
    if os.path.exists(os.path.join(out, "stop")):
        save_ck(); say("paused"); sys.exit(3)
    lat, pe, pooled = random.choice(data)
    lat, pe, pooled = lat.to(dev), pe.to(dev), pooled.to(dev)
    noise = torch.randn_like(lat)
    t = torch.randint(0, sched.config.num_train_timesteps, (1,), device=dev).long()
    noisy = sched.add_noise(lat, noise, t)
    with torch.autocast(dev if dev != "mps" else "cpu", dtype=dtype, enabled=dev == "cuda"):
        if XL:
            pred = unet(noisy, t, encoder_hidden_states=pe, added_cond_kwargs={"text_embeds": pooled, "time_ids": ids}).sample
        else:
            pred = unet(noisy, t, encoder_hidden_states=pe).sample
    target = sched.get_velocity(lat, noise, t) if sched.config.prediction_type == "v_prediction" else noise
    loss = torch.nn.functional.mse_loss(pred.float(), target.float())
    if not math.isfinite(loss.item()):
        say("the training became unstable (try again)"); sys.exit(4)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    step += 1
    if step % 10 == 0 or step == total:
        print(f"ORACLE STEP {step} {total} {loss.item():.4f}", flush=True)
    if step % 200 == 0:
        save_ck()

# 3) save in kohya format (what Civitai LoRAs use, and what the picture engine loads)
say("saving the style")
# PEFT keys -> "unet."-prefixed PEFT keys -> kohya ("lora_unet_..._lora_down/up" + alpha)
sd = convert_state_dict_to_kohya({"unet." + k: v for k, v in get_peft_model_state_dict(unet).items()})
sd = {k: v.detach().to("cpu", torch.float16).contiguous() for k, v in sd.items()}
save_file(sd, os.path.join(out, "style.safetensors"), metadata={
    "ss_base_model_version": "sdxl_base_v1-0" if XL else "sd_v1", "ss_network_module": "networks.lora", "ss_network_dim": str(job["rank"]),
    "ss_network_alpha": str(job["rank"]), "ss_output_name": job["name"], "ss_tag_frequency": json.dumps({job["trigger"]: 1}),
    "oracle_trigger": job["trigger"], "ss_steps": str(total), "ss_resolution": f"({R}, {R})"})
say("done")
'''
