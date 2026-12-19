"""Video edit: watch and listen to a clip, pick the parts worth keeping, cut them together and export.

Steps: transcribe the speech, look at frames spread through the clip with the vision model, ask the language model
which stretches to keep for the user's goal, then trim and join them with ffmpeg. Presets: a normal MP4, a 9:16
vertical cut for Shorts/TikTok/Reels, and a size-capped file for Discord. An EDL (opens in Resolve and Premiere) and
SRT captions are written beside the export so the cut can be finished by hand."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

from . import videogen

KW = {"creationflags": 0x08000000} if sys.platform == "win32" else {}

SYSTEM = ("You are a video editor. From a transcript with timestamps and notes on what the picture shows, choose the "
          "stretches of the source to keep so the result does what the user asked. Keep sentences whole (start a "
          "little before the first word and end a little after the last), cut dead air, false starts, repeats and "
          "rambling, and keep the order unless asked otherwise. Reply with JSON only: "
          '{"title": "short title", "segments": [{"start": seconds, "end": seconds, "why": "a few words"}]}')


def options(q: str) -> dict:
    """What the user asked for, from plain words: shape, a size cap, a target length."""
    s = (q or "").lower()
    o = {"vertical": bool(re.search(r"\b(shorts?|tiktok|reels?|vertical|portrait|9[:x/]16)\b", s)),
         "max_mb": None, "target": None}
    m = re.search(r"(?:under|below|max(?:imum)?|less than|<)\s*(\d+(?:\.\d+)?)\s*mb", s)
    if m:
        o["max_mb"] = float(m[1])
    elif "discord" in s:
        o["max_mb"] = 10.0
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:-| )?(min(?:ute)?s?|m\b|sec(?:ond)?s?|s\b)", s)
    if m:
        o["target"] = float(m[1]) * (60 if m[2].startswith("m") else 1)
    elif o["vertical"]:
        o["target"] = 60.0
    return o


def has_audio(path: Path) -> bool:
    err = subprocess.run([videogen.ffmpeg(), "-i", str(path)], capture_output=True, text=True, **KW).stderr or ""
    return bool(re.search(r"Stream #.*Audio:", err))


def _json(text: str):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m[0])
    except ValueError:
        return None


def clean(segs, duration: float, pad: float = 0.15) -> list:
    """Sorted, clamped, padded segments with overlaps merged; nothing under half a second."""
    out = []
    for s in segs or []:
        try:
            a, b = float(s["start"]), float(s["end"])
        except (KeyError, TypeError, ValueError):
            continue
        a, b = max(0.0, a - pad), min(duration, b + pad)
        if b - a >= 0.5:
            out.append({"start": round(a, 2), "end": round(b, 2), "why": str(s.get("why", ""))[:80]})
    out.sort(key=lambda s: s["start"])
    merged = []
    for s in out:
        if merged and s["start"] <= merged[-1]["end"] + 0.3:
            merged[-1]["end"] = max(merged[-1]["end"], s["end"])
        else:
            merged.append(s)
    return merged


def dead_air(transcript: list, duration: float, gap: float = 1.2) -> list:
    """Fallback cut: keep the speech, drop pauses longer than gap seconds."""
    segs = []
    for a, b, _ in transcript:
        if segs and a - segs[-1]["end"] <= gap:
            segs[-1]["end"] = b
        else:
            segs.append({"start": a, "end": b, "why": "speech"})
    return clean(segs, duration, pad=0.3) or [{"start": 0.0, "end": duration, "why": "whole clip"}]


def look(llm, path: Path, duration: float, on_status=None) -> list:
    """[(t, what the picture shows)] for frames spread through the clip; empty without a vision model."""
    from .attachments import video_frames
    n = int(min(24, max(6, duration / 20)))
    frames = video_frames(path, n)
    try:
        from .solvers.vision import VisionSolver
        model = VisionSolver(llm, auto_setup=False).model(on_status)
    except Exception:
        return []
    notes = []
    for i in range(0, len(frames), 6):
        batch = frames[i:i + 6]
        if on_status:
            on_status(f"watching the video ({min(i + 6, len(frames))}/{len(frames)} frames)")
        ask = ("These are frames from one video at " + ", ".join(f"{t} s" for t, _ in batch) +
               ". For each, one short line: 'T s: what is on screen' (people, action, text, scene changes).")
        try:
            r = llm.generate(ask, system="You describe video frames briefly and factually.", model=model,
                             images=[str(f) for _, f in batch], temperature=0.2)
        except Exception:
            return notes
        text = getattr(r, "text", r) if not isinstance(r, str) else r
        notes.append(str(text).strip())
    return notes


def choose(llm, goal: str, transcript: list, notes: list, duration: float, target=None) -> dict:
    lines = "\n".join(f"[{a:.1f}-{b:.1f}] {t.strip()}" for a, b, t in transcript)
    if len(lines) > 14000:
        lines = lines[:14000] + "\n…(transcript cut)"
    ask = (f"The source video is {duration:.1f} s long.\nWhat the user wants: {goal or 'a tight, watchable cut'}\n"
           + (f"Aim for about {target:.0f} s in total.\n" if target else "")
           + "\nTranscript:\n" + (lines or "(no speech found)")
           + ("\n\nWhat the picture shows:\n" + "\n".join(notes) if notes else ""))
    try:
        r = llm.generate(ask, system=SYSTEM, temperature=0.2)
        d = _json(getattr(r, "text", r) if not isinstance(r, str) else r) or {}
    except Exception:
        d = {}
    return d if isinstance(d, dict) else {}


def edl(segs: list, src: Path, title: str, fps: int = 30) -> str:
    def tc(s):
        f = int(round(s * fps))
        return f"{f // (3600 * fps):02d}:{f // (60 * fps) % 60:02d}:{f // fps % 60:02d}:{f % fps:02d}"
    rows, rec = [f"TITLE: {title[:60]}", "FCM: NON-DROP FRAME", ""], 0.0
    for i, s in enumerate(segs, 1):
        d = s["end"] - s["start"]
        rows += [f"{i:03d}  AX       AA/V  C        {tc(s['start'])} {tc(s['end'])} {tc(rec)} {tc(rec + d)}",
                 f"* FROM CLIP NAME: {src.name}", ""]
        rec += d
    return "\n".join(rows)


def srt(segs: list, transcript: list) -> str:
    """Captions for the cut: each spoken line moved to where it lands in the output."""
    def ts(x):
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    out, n, off = [], 0, 0.0
    for s in segs:
        for a, b, t in transcript:
            a2, b2 = max(a, s["start"]), min(b, s["end"])
            if b2 - a2 > 0.2 and t.strip():
                n += 1
                out.append(f"{n}\n{ts(a2 - s['start'] + off)} --> {ts(b2 - s['start'] + off)}\n{t.strip()}\n")
        off += s["end"] - s["start"]
    return "\n".join(out)


def cut(src: Path, segs: list, dest: Path, vertical=False, max_mb=None, audio=True, size=None) -> Path:
    """Trim the segments out of src and join them, re-encoded so every cut is frame-exact."""
    parts, labels = [], ""
    for i, s in enumerate(segs):
        parts.append(f"[0:v]trim={s['start']}:{s['end']},setpts=PTS-STARTPTS[v{i}]")
        labels += f"[v{i}]"
        if audio:
            parts.append(f"[0:a]atrim={s['start']}:{s['end']},asetpts=PTS-STARTPTS[a{i}]")
            labels += f"[a{i}]"
    parts.append(f"{labels}concat=n={len(segs)}:v=1:a={1 if audio else 0}[vc]" + ("[ac]" if audio else ""))
    w, h = size or (None, None)
    if vertical:
        crop = "crop='min(iw,ih*9/16)':'min(ih,iw*16/9)'," if not (w and h and h > w) else ""
        parts.append(f"[vc]{crop}scale=1080:1920:force_original_aspect_ratio=decrease,"
                     "pad=1080:1920:(ow-iw)/2:(oh-ih)/2,setsar=1[vo]")
    else:
        parts.append("[vc]pad=ceil(iw/2)*2:ceil(ih/2)*2,setsar=1[vo]")
    cmd = [videogen.ffmpeg(), "-y", "-loglevel", "error", "-i", str(src), "-filter_complex", ";".join(parts),
           "-map", "[vo]"] + (["-map", "[ac]", "-c:a", "aac", "-b:a", "128k"] if audio else ["-an"])
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-movflags", "+faststart"]
    if max_mb:
        total = sum(s["end"] - s["start"] for s in segs) or 1
        kbps = max(150, int(max_mb * 8192 * 0.92 / total - (128 if audio else 0)))
        cmd += ["-b:v", f"{kbps}k", "-maxrate", f"{int(kbps * 1.2)}k", "-bufsize", f"{kbps * 2}k"]
    else:
        cmd += ["-crf", "20"]
    videogen._run(cmd + [str(dest)], timeout=3600)
    return dest


def edit(llm, src: Path, goal: str = "", on_status=None) -> dict:
    src = Path(src)
    t0 = time.time()
    info = videogen.probe(src)
    duration = info.get("seconds") or 0
    if not duration:
        raise ValueError("I couldn't read that video's length; is it a video file?")
    o = options(goal)
    audio = has_audio(src)
    transcript = []
    if audio:
        if on_status:
            on_status("listening to the speech")
        try:
            from .transcribe import transcribe
            transcript = [tuple(s) for s in transcribe(src, on_status).get("segments", [])]
        except Exception:
            transcript = []
    notes = look(llm, src, duration, on_status) if llm is not None else []
    if on_status:
        on_status("choosing the parts to keep")
    d = choose(llm, goal, transcript, notes, duration, o["target"]) if llm is not None else {}
    segs = clean(d.get("segments"), duration)
    how = "picked by the model"
    if not segs:
        segs, how = (dead_air(transcript, duration) if transcript else
                     [{"start": 0.0, "end": duration, "why": "whole clip"}]), "dead air removed"
    title = str(d.get("title") or src.stem)[:80]
    stem = re.sub(r"[^\w-]+", "-", f"{src.stem}-cut")[:50].strip("-") + time.strftime("-%H%M%S")
    out = videogen.videos_dir() / f"{stem}.mp4"
    if on_status:
        on_status(f"cutting {len(segs)} pieces together")
    cut(src, segs, out, o["vertical"], o["max_mb"], audio, (info.get("width"), info.get("height")))
    (out.with_suffix(".edl")).write_text(edl(segs, src, title), encoding="utf-8")
    if transcript:
        out.with_suffix(".srt").write_text(srt(segs, transcript), encoding="utf-8")
    poster = videogen.thumbnail(out)
    new = videogen.probe(out)
    return {"path": str(out), "poster": str(poster), "segments": segs, "title": title, "how": how,
            "source_seconds": duration, "duration": new.get("seconds") or round(sum(s["end"] - s["start"] for s in segs), 2),
            "width": new.get("width"), "height": new.get("height"), "seconds": round(time.time() - t0, 1),
            "options": o, "mb": round(out.stat().st_size / 1048576, 2), "speech": bool(transcript), "looked": bool(notes)}
