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
            s["files"] = [f.name for f in pictures(s["id"])]
            if s.get("status") in ("collecting", "training") and not busy(s["id"]):
                s["status"], s["message"] = "failed", "Interrupted (ORACLE was closed). Ask to learn it again."
            out.append(s)
    return out


def trigger_for(sid: str) -> str:
    return "osj" + re.sub(r"[^a-z0-9]", "", sid)[:8]


ARCHES = ("sdxl", "sd15")


def train_arch(model: dict | None) -> str:
    """The model family an add-on is trained for: SD 1.5 when that's the model in use, else SDXL."""
    return "sd15" if (model or {}).get("arch") == "sd15" else "sdxl"


def loras(s: dict) -> dict:
    """{arch: add-on} of a subject (older subjects have one SDXL add-on in 'lora')."""
    out = dict(s.get("loras") or {})
    if s.get("lora") and "sdxl" not in out:
        out["sdxl"] = s["lora"]
    return out


def _named(s: dict, q: str) -> bool:
    names = {s["name"].lower(), re.split(r"\s+(?:from|in|of)\s+", s["name"].lower())[0]}
    return any(re.search(r"\b" + re.escape(re.sub(r"s$", "", n)) + r"(?:e?s)?\b", q) for n in names if len(n) > 2)


def matching(question: str, model: dict) -> list:
    """Learned subjects named in the request whose add-on fits the model: [{'id','name','weight','trigger','subject'}]."""
    arch = model.get("arch")
    if arch not in ARCHES:
        return []
    from . import imagemodels
    q = (question or "").lower()
    hits = []
    for s in listing():
        lo = loras(s).get(arch)
        if not lo or not (imagemodels.loras_dir() / lo["file"]).exists() or not _named(s, q):
            continue
        hits.append({"id": lo["id"], "name": f"Subject: {s['name']}", "weight": lo.get("weight", 0.9),
                     "trigger": lo["trigger"], "subject": s["name"]})
    return hits


def missing(question: str, model: dict) -> list:
    """Learned subjects named in the request that have pictures but no add-on for this model's family yet."""
    arch = model.get("arch")
    if arch not in ARCHES:
        return []
    q = (question or "").lower()
    return [s for s in listing() if loras(s) and arch not in loras(s) and _named(s, q)]


def ensure_for(question: str, model: dict, llm=None) -> list:
    """Start learning named subjects for this model family when they only have an add-on for another one.
    Returns the names now being learned."""
    out = []
    for s in missing(question, model):
        if busy(s["id"]):
            out.append(s["name"])
            continue
        try:
            start(s["name"], llm, web=False, arch=train_arch(model))
            out.append(s["name"])
        except Exception:
            pass
    return out


IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")


def pictures(sid: str) -> list:
    d = root() / slug(sid) / "pictures"
    return sorted(f for f in d.iterdir() if f.suffix.lower() in IMG_EXT) if d.exists() else []


def picture_path(sid: str, name: str) -> Path | None:
    f = root() / slug(sid) / "pictures" / Path(name).name
    return f if f.exists() and f.suffix.lower() in IMG_EXT else None


def _fingerprint(f: Path):
    """A small picture fingerprint (difference hash) that stays the same when a picture is resized, re-saved or
    lightly cropped, plus its size in pixels; None if it can't be read."""
    try:
        from PIL import Image, ImageOps
        with Image.open(f) as im:
            size = im.size[0] * im.size[1]
            g = ImageOps.exif_transpose(im).convert("L").resize((17, 16), Image.LANCZOS)
        px = list(g.getdata())
        return sum(1 << i for i in range(256) if px[(i // 16) * 17 + i % 16] > px[(i // 16) * 17 + i % 16 + 1]), size
    except Exception:
        return None


def _same(a, b) -> bool:
    return a is not None and b is not None and bin(a[0] ^ b[0]).count("1") <= 12


def dedupe(sid: str) -> int:
    """Delete copies of the same picture (identical or near-identical: resized, re-saved, from another site),
    keeping your own pictures over web ones and the larger copy otherwise. Returns how many were removed."""
    files = pictures(sid)
    prints = {f: _fingerprint(f) for f in files}
    order = sorted(files, key=lambda f: (not f.name.startswith("mine-"), -((prints[f] or (0, 0))[1])))
    kept, gone = [], 0
    s = load(slug(sid)) or {}
    caps = dict(s.get("captions") or {})
    for f in order:
        if any(_same(prints[f], prints[k]) for k in kept):
            f.unlink(missing_ok=True)
            caps.pop(f.name, None)
            gone += 1
        else:
            kept.append(f)
    if gone and s:
        _set(slug(sid), captions=caps)
    return gone


def busy(sid: str) -> bool:
    return bool(_threads.get(sid) and _threads[sid].is_alive())


def add_pictures(name_or_id: str, files: list) -> dict:
    """Add the user's own pictures to a subject (creating it if new). They're always kept and trained on."""
    sid = slug(name_or_id)
    if busy(sid):
        raise ValueError("wait until it finishes learning, then add pictures and retrain")
    s = load(sid) or _set(sid, id=sid, name=name_or_id.strip(), status="ready",
                          message="Add pictures, then press Learn.")
    d = root() / sid / "pictures"
    d.mkdir(parents=True, exist_ok=True)
    import hashlib
    seen = {hashlib.sha1(p.read_bytes()).hexdigest() for p in d.iterdir() if p.is_file()}
    prints = [x for x in (_fingerprint(p) for p in pictures(sid)) if x]
    n = max([int(m.group(1)) for p in d.glob("mine-*") if (m := re.match(r"mine-(\d+)", p.name))] or [0])
    added = dup = 0
    for f in files:
        f = Path(f)
        ext = f.suffix.lower() if f.suffix.lower() in IMG_EXT else ""
        if not ext:
            continue
        h = hashlib.sha1(f.read_bytes()).hexdigest()
        fp = _fingerprint(f)
        if h in seen or any(_same(fp, x) for x in prints):
            dup += 1
            continue
        seen.add(h)
        if fp:
            prints.append(fp)
        n += 1
        shutil.copy(f, d / f"mine-{n}{ext}")
        added += 1
    if not added:
        raise ValueError("those pictures are already there" if dup else "those weren't JPEG, PNG or WebP pictures")
    if s.get("status") != "done":
        _set(sid, status="ready", message=f"{len(pictures(sid))} pictures. Press Learn to train.")
    else:
        _set(sid, message=f"{added} picture(s) added. Press Retrain to use them.")
    return load(sid)


def remove_picture(sid: str, name: str):
    sid = slug(sid)
    if busy(sid):
        raise ValueError("wait until it finishes learning")
    f = picture_path(sid, name)
    if f:
        f.unlink()
        s = load(sid) or {}
        caps = s.get("captions") or {}
        caps.pop(f.name, None)
        _set(sid, captions=caps)


def start(name: str, llm=None, web: bool = True, arch: str | None = None) -> dict:
    """Learn (or retrain) a subject in the background: optionally collect web pictures, then train on all of them
    (the user's own pictures included)."""
    from . import search, taste
    sid = slug(name)
    old = load(sid)
    if old:
        name = old["name"]
    if web and not search.enabled() and not pictures(sid):
        raise ValueError("learning from the web needs the built-in web search (Settings → Search); "
                         "you can add your own pictures instead")
    if arch is None:
        from . import imagemodels
        arch = train_arch(imagemodels.get(None))
    from . import taste_train
    cap = taste_train.capacity(arch)
    if not cap["ok"]:
        raise ValueError(cap["reason"])
    with _lock:
        if busy(sid):
            raise ValueError(f"already learning {name}")
        s = _set(sid, id=sid, name=name.strip(), status="collecting", message="getting ready", step=0,
                 started=time.time(), error="", arch=arch)
        t = threading.Thread(target=_run, args=(sid, llm, web, arch), daemon=True, name=f"subject-{sid}")
        _threads[sid] = t
        t.start()
    return s


def _run(sid: str, llm, web: bool = True, arch: str = "sdxl"):
    from . import imagemodels, refpaint, search, taste_train
    say = lambda m: _set(sid, message=str(m)[:200])
    try:
        s = load(sid)
        name, trig = s["name"], trigger_for(sid)
        d = root() / sid / "pictures"
        d.mkdir(parents=True, exist_ok=True)
        mine = [f for f in pictures(sid) if f.name.startswith("mine-")]
        have_web = [f for f in pictures(sid) if not f.name.startswith("mine-")]
        if web and search.enabled() and not have_web and len(mine) < MIN:  # your own batch is used as it is
            say("looking for pictures on the web")
            tmp = root() / sid / "incoming"
            shutil.rmtree(tmp, ignore_errors=True)
            n = max([int(m.group(1)) for p in d.glob("web-*") if (m := re.match(r"web-(\d+)", p.name))] or [0])
            for i, f in enumerate(refpaint.fetch_pictures(name, max(4, WANT - len(mine)), tmp), n + 1):
                shutil.move(str(f), str(d / f"web-{i}{f.suffix}"))
            shutil.rmtree(tmp, ignore_errors=True)
        caps = dict(s.get("captions") or {})
        vision = None
        if llm is not None:
            from .solvers.vision import VisionSolver
            vision = VisionSolver(llm)
        keep, captions = [], []
        gone = dedupe(sid)  # a copy adds nothing but over-weights that picture, so it's deleted, not just skipped
        if gone:
            say(f"removed {gone} duplicate picture{'s' if gone != 1 else ''}")
        caps = dict((load(sid) or {}).get("captions") or caps)
        allp = pictures(sid)
        for i, f in enumerate(allp, 1):
            if f.name not in caps and vision:
                say(f"checking picture {i} of {len(allp)}")
                try:
                    desc = vision.describe([{"kind": "image", "path": f, "name": f.name}], say, ask=(
                        f"This should be a picture of: {name}. If it isn't, reply only NOT. Otherwise describe the "
                        "picture in one short sentence (pose, setting, framing)")).strip()
                except Exception:
                    desc = ""
                if desc.upper().startswith("NOT") and not f.name.startswith("mine-"):
                    f.unlink(missing_ok=True)  # only web pictures are dropped; the user's own are trusted
                    continue
                caps[f.name] = "" if desc.upper().startswith("NOT") else desc[:160]
            keep.append(f)
            captions.append(f"{trig} {name}" + (f", {caps.get(f.name)}" if caps.get(f.name) else ""))
        _set(sid, captions=caps, pictures=len(keep))
        if len(keep) < MIN:
            raise RuntimeError(f"only {len(keep)} usable pictures of {name} (need {MIN}); add some of your own")
        py = taste_train.ensure_trainer(say)
        base = taste_train.base_model(say, arch=arch)
        g = imagegen.gpu()
        cfg = taste_train.plan({}, len(keep), int(g.get("vram_mb") or 0), arch)
        cfg["steps"] = max(500, min(2000, 80 * len(keep))) if cfg["mode"] != "cpu" else min(cfg["steps"], 400)
        if cfg["mode"] != "normal":
            say({"low": "smaller graphics card: learning at a lower resolution",
                 "cpu": "no usable graphics card: learning on the processor (this takes hours)"}[cfg["mode"]])
        work = root() / sid / "train"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        vae = imagegen.root() / "models" / imagegen.MODEL["vae_file"]
        job = dict(cfg, base=base["path"], vae=str(vae) if vae.exists() and arch == "sdxl" else "", images=[str(f) for f in keep],
                   captions=captions, out=str(work), resume=False, name=name, trigger=trig,
                   seed=random.randint(1, 2**31 - 1))
        (work / "job.json").write_text(json.dumps(job))
        (work / "worker.py").write_text(taste_train.WORKER, encoding="utf-8")
        imagegen.free_gpu_memory()
        _set(sid, status="training", total=cfg["steps"], base=base["name"], message="starting")
        code, tail = _spawn(py, work, sid)
        out = work / "style.safetensors"
        if code != 0 or not out.exists():
            raise RuntimeError(taste_train.stop_reason(code, tail))
        dest = imagemodels.loras_dir() / (f"subject-{sid}.safetensors" if arch == "sdxl" else f"subject-{sid}-{arch}.safetensors")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(out, dest)
        info = imagemodels.register(dest, name=f"Subject: {name}", source="learned subject")
        shutil.rmtree(work, ignore_errors=True)
        have = loras(load(sid) or {})
        weight = (have.get(arch) or next(iter(have.values()), None) or {}).get("weight", 0.9)
        have[arch] = {"id": info["id"], "file": dest.name, "trigger": trig, "weight": weight, "base": base["name"],
                      "arch": arch}
        kw = {"lora": have["sdxl"]} if "sdxl" in have else {}
        fam = " and ".join({"sdxl": "SDXL", "sd15": "SD 1.5"}[a] for a in ARCHES if a in have)
        _set(sid, status="done", message=f"Learned from {len(keep)} pictures. Pictures that mention {name} use it "
             f"({fam} models).", finished=time.time(), loras=have, **kw)
    except Exception as ex:
        _set(sid, status="failed", error=str(ex)[:500], message="Learning failed.")


def _spawn(py, work: Path, sid: str) -> tuple:
    import os
    import subprocess
    import sys
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               MIOPEN_FIND_MODE=os.environ.get("MIOPEN_FIND_MODE", "FAST"))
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
    for lo in loras(s or {}).values():
        try:
            imagemodels.remove(lo["id"], "lora")
        except Exception:
            pass
    shutil.rmtree(root() / sid, ignore_errors=True)


def set_weight(sid: str, weight: float) -> dict:
    s = load(sid)
    if not s or not loras(s):
        raise ValueError("that subject hasn't been learned")
    w = max(0.1, min(float(weight), 1.5))
    s["loras"] = loras(s)
    for lo in s["loras"].values():
        lo["weight"] = w
    if "sdxl" in s["loras"]:
        s["lora"] = s["loras"]["sdxl"]
    _save(s)
    return s
