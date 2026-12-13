"""Learned subjects: "learn what a Helldiver looks like" collects pictures from the web, trains a small add-on
(an SDXL LoRA, with the style trainer's worker) in the background, and from then on any picture request that names the
subject uses it automatically.
"""
from __future__ import annotations

import json
import random
import re
import shutil
import threading
import time
from pathlib import Path

from . import imagegen

WANT = 16       # pictures to collect (4 is the bare minimum; 15-30 is what training likes)
MIN = 4
_threads: dict = {}
_lock = threading.RLock()

_LEARN = re.compile(r"\b(?:learn|study|memori[sz]e|train (?:yourself |a model )?on)\s+(?:what\s+)?(?:an?\s+|the\s+)?"
                    r"(.{2,60}?)(?:\s+(?:looks?|look like|is)\b.*)?(?:[.!?]|$)", re.I)


def learn_request(question: str) -> str:
    """The subject named by "learn what X looks like" (else '')."""
    m = _LEARN.search(question or "")
    if not m:
        return ""
    s = re.split(r",|;|\s+(?:so|then|and then|and|to|because)\s+", m.group(1), maxsplit=1)[0]
    s = re.sub(r"\s+(?:looks?|look)(?:\s+like)?$", "", s.strip(" .,'\"")).strip()
    return s if len(s) >= 2 else ""


def wants_learn(question: str) -> bool:
    return bool(learn_request(question)) and bool(re.search(
        r"\blooks?\s+like|\b(draw|paint|picture|image|appearance|art)\b", question or "", re.I))


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "subject"


def root() -> Path:
    d = imagegen.root() / "subjects"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _meta_path(sid: str) -> Path:
    return root() / sid / "subject.json"


def load(sid: str) -> dict | None:
    try:
        return json.loads(_meta_path(sid).read_text())
    except Exception:
        return None


def _save(s: dict):
    _meta_path(s["id"]).parent.mkdir(parents=True, exist_ok=True)
    _meta_path(s["id"]).write_text(json.dumps(s))


def _set(sid: str, **kw) -> dict:
    with _lock:
        s = load(sid) or {"id": sid}
        s.update(kw, updated=time.time())
        _save(s)
    return s


def listing() -> list:
    out = []
    for d in sorted(root().iterdir()) if root().exists() else []:
        s = load(d.name)
        if s:
            if s.get("status") in ("collecting", "training") and not (_threads.get(s["id"]) and _threads[s["id"]].is_alive()):
                s["status"], s["message"] = "failed", "Interrupted (ORACLE was closed). Ask to learn it again."
            out.append(s)
    return out


def trigger_for(sid: str) -> str:
    return "osj" + re.sub(r"[^a-z0-9]", "", sid)[:8]


def matching(question: str, model: dict) -> list:
    """Learned subjects named in the request whose add-on fits the model: [{'id','name','weight','trigger','subject'}]."""
    if model.get("arch") != "sdxl":
        return []
    from . import imagemodels
    q = (question or "").lower()
    hits = []
    for s in listing():
        lo = s.get("lora")
        if s.get("status") != "done" or not lo or not (imagemodels.loras_dir() / lo["file"]).exists():
            continue
        names = {s["name"].lower(), re.split(r"\s+(?:from|in|of)\s+", s["name"].lower())[0]}
        if any(re.search(r"\b" + re.escape(re.sub(r"s$", "", n)) + r"(?:e?s)?\b", q) for n in names if len(n) > 2):
            hits.append({"id": lo["id"], "name": f"Subject: {s['name']}", "weight": lo.get("weight", 0.9),
                         "trigger": lo["trigger"], "subject": s["name"]})
    return hits


def start(name: str, llm=None) -> dict:
    """Begin learning a subject in the background; returns its record."""
    from . import search, taste, taste_train
    if not search.enabled():
        raise ValueError("learning a subject needs the built-in web search (Settings → Search)")
    if taste.hardware()["max"] != "full":
        raise ValueError("this computer's graphics card can't train add-ons")
    sid = slug(name)
    with _lock:
        if _threads.get(sid) and _threads[sid].is_alive():
            raise ValueError(f"already learning {name}")
        shutil.rmtree(root() / sid, ignore_errors=True)
        s = _set(sid, id=sid, name=name.strip(), status="collecting", message="looking for pictures", step=0,
                 started=time.time(), error="")
        t = threading.Thread(target=_run, args=(sid, llm), daemon=True, name=f"subject-{sid}")
        _threads[sid] = t
        t.start()
    return s


def _run(sid: str, llm):
    from . import imagemodels, refpaint, taste_train
    say = lambda m: _set(sid, message=str(m)[:200])
    try:
        s = load(sid)
        name, trig = s["name"], trigger_for(sid)
        pics = refpaint.fetch_pictures(name, WANT, root() / sid / "pictures")
        captions, keep = [], []
        vision = None
        if llm is not None:
            from .solvers.vision import VisionSolver
            vision = VisionSolver(llm)
        for i, f in enumerate(pics, 1):
            say(f"checking picture {i} of {len(pics)}")
            desc = ""
            if vision:
                try:
                    desc = vision.describe([{"kind": "image", "path": f, "name": f.name}], say, ask=(
                        f"This should be a picture of: {name}. If it isn't, reply only NOT. Otherwise describe the "
                        "picture in one short sentence (pose, setting, framing)")).strip()
                except Exception:
                    desc = ""
                if desc.upper().startswith("NOT"):
                    f.unlink(missing_ok=True)
                    continue
            keep.append(f)
            captions.append(f"{trig} {name}" + (f", {desc[:160]}" if desc else ""))
        if len(keep) < MIN:
            raise RuntimeError(f"found only {len(keep)} usable pictures of {name} (need {MIN})")
        py = taste_train.ensure_trainer(say)
        base = taste_train.base_model(say)
        g = imagegen.gpu()
        cfg = taste_train.plan({}, len(keep), int(g.get("vram_mb") or 0))
        cfg["steps"] = max(500, min(1500, 80 * len(keep)))
        work = root() / sid / "train"
        work.mkdir(parents=True, exist_ok=True)
        vae = imagegen.root() / "models" / imagegen.MODEL["vae_file"]
        job = dict(cfg, base=base["path"], vae=str(vae) if vae.exists() else "", images=[str(f) for f in keep],
                   captions=captions, out=str(work), resume=False, name=name, trigger=trig,
                   seed=random.randint(1, 2**31 - 1))
        (work / "job.json").write_text(json.dumps(job))
        (work / "worker.py").write_text(taste_train.WORKER, encoding="utf-8")
        imagegen.free_gpu_memory()
        _set(sid, status="training", total=cfg["steps"], pictures=len(keep), base=base["name"], message="starting")
        code, tail = _spawn(py, work, sid)
        out = work / "style.safetensors"
        if code != 0 or not out.exists():
            raise RuntimeError("training stopped: " + (" ".join(tail[-3:])[:400] or f"exit code {code}"))
        dest = imagemodels.loras_dir() / f"subject-{sid}.safetensors"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(out, dest)
        info = imagemodels.register(dest, name=f"Subject: {name}", source="learned subject")
        shutil.rmtree(work, ignore_errors=True)
        _set(sid, status="done", message=f"Learned. Pictures that mention {name} use it automatically.",
             finished=time.time(), lora={"id": info["id"], "file": dest.name, "trigger": trig, "weight": 0.9,
                                         "base": base["name"]})
    except Exception as ex:
        _set(sid, status="failed", error=str(ex)[:500], message="Learning failed.")


def _spawn(py, work: Path, sid: str) -> tuple:
    import os
    import subprocess
    import sys
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    proc = subprocess.Popen([str(py), str(work / "worker.py"), str(work / "job.json")], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1, env=env, **kw)
    tail = []
    for line in proc.stdout:
        line = line.rstrip()
        m = re.match(r"ORACLE STEP (\d+) (\d+)", line)
        if m:
            _set(sid, step=int(m.group(1)), total=int(m.group(2)), message=f"training: step {m.group(1)} of {m.group(2)}")
        elif line.startswith("ORACLE "):
            _set(sid, message=line[7:][:200])
        elif line:
            tail = (tail + [line])[-8:]
    proc.wait()
    return proc.returncode, tail


def forget(sid: str):
    from . import imagemodels
    s = load(sid)
    if s and s.get("lora"):
        try:
            imagemodels.remove(s["lora"]["id"], "lora")
        except Exception:
            pass
    shutil.rmtree(root() / sid, ignore_errors=True)


def set_weight(sid: str, weight: float) -> dict:
    s = load(sid)
    if not s or not s.get("lora"):
        raise ValueError("that subject hasn't been learned")
    s["lora"]["weight"] = max(0.1, min(float(weight), 1.5))
    _save(s)
    return s
