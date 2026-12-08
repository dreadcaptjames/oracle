"""Music composer: a plan from the language model, arranged into parts, written as MIDI,
played through a General MIDI SoundFont, and mixed to WAV/MP3.

The language model supplies the creative decisions (tempo, key, sections, chord
progressions, instruments, mood). A deterministic arranger turns them into drums,
bass, chords and a melody that always fit together, so the result is musical even
when the plan is rough. The MIDI file is kept so the piece can be edited in any DAW.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import time
import wave
from array import array
from pathlib import Path

from . import setup

SOUNDFONT = {
    "name": "MuseScore General",
    "file": "MuseScore_General.sf2",
    "url": os.environ.get("ORACLE_SOUNDFONT_URL",
                          "https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf2"),
}
RATE = 44100

GM = {  # General MIDI programs ORACLE knows by name
    "piano": 0, "grand piano": 0, "bright piano": 1, "electric piano": 4, "rhodes": 4, "harpsichord": 6,
    "celesta": 8, "glockenspiel": 9, "music box": 10, "vibraphone": 11, "marimba": 12, "organ": 16,
    "rock organ": 18, "church organ": 19, "accordion": 21, "nylon guitar": 24, "acoustic guitar": 25,
    "clean guitar": 27, "muted guitar": 28, "overdrive guitar": 29, "distortion guitar": 30,
    "acoustic bass": 32, "fingered bass": 33, "picked bass": 34, "fretless bass": 35, "slap bass": 36,
    "synth bass": 38, "violin": 40, "viola": 41, "cello": 42, "contrabass": 43, "harp": 46, "strings": 48,
    "slow strings": 49, "synth strings": 50, "choir": 52, "voice": 53, "trumpet": 56, "trombone": 57,
    "french horn": 60, "brass": 61, "saxophone": 65, "alto sax": 65, "tenor sax": 66, "oboe": 68,
    "clarinet": 71, "flute": 73, "recorder": 74, "pan flute": 75, "square lead": 80, "saw lead": 81,
    "warm pad": 89, "polysynth": 90, "choir pad": 91, "halo pad": 94, "sweep pad": 95, "atmosphere": 99,
    "sitar": 104, "kalimba": 108, "steel drums": 114,
}

STYLES = {  # defaults: tempo, instruments (chords, bass, lead), drum pattern, bass rhythm, swing
    "lofi":      dict(tempo=78,  chords="electric piano", bass="fingered bass", lead="vibraphone", drums="lofi", bass_rhythm="half", swing=0.12),
    "hiphop":    dict(tempo=90,  chords="electric piano", bass="synth bass", lead="saw lead", drums="hiphop", bass_rhythm="syncopated", swing=0.08),
    "ambient":   dict(tempo=66,  chords="warm pad", bass="fretless bass", lead="celesta", drums=None, bass_rhythm="whole", swing=0),
    "cinematic": dict(tempo=72,  chords="slow strings", bass="contrabass", lead="french horn", drums="cinematic", bass_rhythm="whole", swing=0),
    "classical": dict(tempo=96,  chords="piano", bass="cello", lead="violin", drums=None, bass_rhythm="half", swing=0),
    "piano":     dict(tempo=84,  chords="piano", bass="piano", lead="piano", drums=None, bass_rhythm="half", swing=0),
    "jazz":      dict(tempo=120, chords="electric piano", bass="acoustic bass", lead="tenor sax", drums="jazz", bass_rhythm="walking", swing=0.18),
    "rock":      dict(tempo=128, chords="overdrive guitar", bass="picked bass", lead="distortion guitar", drums="rock", bass_rhythm="eighths", swing=0),
    "pop":       dict(tempo=110, chords="piano", bass="fingered bass", lead="square lead", drums="pop", bass_rhythm="eighths", swing=0),
    "edm":       dict(tempo=124, chords="polysynth", bass="synth bass", lead="saw lead", drums="four", bass_rhythm="offbeat", swing=0),
    "chiptune":  dict(tempo=140, chords="square lead", bass="synth bass", lead="square lead", drums="pop", bass_rhythm="eighths", swing=0),
    "folk":      dict(tempo=100, chords="acoustic guitar", bass="acoustic bass", lead="flute", drums="folk", bass_rhythm="half", swing=0),
}

NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
QUALITY = {  # chord suffix -> intervals
    "": (0, 4, 7), "maj": (0, 4, 7), "m": (0, 3, 7), "min": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
    "sus2": (0, 2, 7), "sus4": (0, 5, 7), "sus": (0, 5, 7), "5": (0, 7, 12), "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9),
    "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "M7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "min7": (0, 3, 7, 10),
    "m7b5": (0, 3, 6, 10), "dim7": (0, 3, 6, 9), "9": (0, 4, 7, 10, 14), "maj9": (0, 4, 7, 11, 14),
    "m9": (0, 3, 7, 10, 14), "add9": (0, 4, 7, 14), "madd9": (0, 3, 7, 14),
}
SCALES = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10), "dorian": (0, 2, 3, 5, 7, 9, 10)}


class MusicError(Exception):
    pass


def music_dir() -> Path:
    d = setup.data_dir() / "music"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- theory

def parse_chord(name: str):
    """'F#m7' -> (root pitch class, intervals). Slash chords keep the upper chord."""
    m = re.match(r"^\s*([A-Ga-g])([#b♯♭]?)(.*?)(?:/[A-G][#b]?)?\s*$", name or "")
    if not m:
        raise ValueError(f"not a chord: {name!r}")
    root = (NOTE[m.group(1).upper()] + {"#": 1, "♯": 1, "b": -1, "♭": -1}.get(m.group(2), 0)) % 12
    q = m.group(3).replace("min", "m").replace("°", "dim").replace("+", "aug")
    q = q if q in QUALITY else re.sub(r"[^a-zA-Z0-9]", "", q)
    return root, QUALITY.get(q, QUALITY["m" if q.startswith("m") and not q.startswith("maj") else ""])


def parse_key(key: str):
    m = re.match(r"\s*([A-Ga-g])([#b]?)\s*(major|minor|maj|min|m|dorian)?", key or "C major")
    root = (NOTE[m.group(1).upper()] + {"#": 1, "b": -1}.get(m.group(2), 0)) % 12
    mode = {"min": "minor", "m": "minor", "maj": "major", None: "major"}.get(m.group(3), m.group(3))
    return root, SCALES.get(mode, SCALES["major"]), mode


def default_progression(mode: str):
    return ["Am", "F", "C", "G"] if mode == "minor" else ["C", "G", "Am", "F"]


# ---------------------------------------------------------------- arranging

def normalise(plan: dict, request: str = "") -> dict:
    """Fill gaps and clamp everything to sane ranges."""
    req = request.lower()
    style = str(plan.get("style", "")).lower()
    if style not in STYLES:
        style = next((s for s in STYLES if s in req or s in style), None) or \
            ("lofi" if "lo-fi" in req or "lo fi" in req else "ambient" if "calm" in req or "relax" in req else "pop")
    st = STYLES[style]
    root, scale, mode = parse_key(str(plan.get("key") or ("A minor" if style in ("lofi", "cinematic", "ambient") else "C major")))
    sections = []
    for s in plan.get("sections") or []:
        try:
            chords = [c for c in s.get("chords", []) if parse_chord(c)][:16] or default_progression(mode)
            sections.append({"name": str(s.get("name", "section"))[:20], "bars": max(1, min(int(s.get("bars", 8)), 32)),
                             "chords": chords, "energy": max(0.0, min(float(s.get("energy", 0.7)), 1.0))})
        except Exception:
            continue
    if not sections:
        prog = default_progression(mode)
        sections = [{"name": "intro", "bars": 4, "chords": prog, "energy": 0.35},
                    {"name": "theme", "bars": 8, "chords": prog, "energy": 0.75},
                    {"name": "bridge", "bars": 4, "chords": prog[2:] + prog[:2], "energy": 0.6},
                    {"name": "theme", "bars": 8, "chords": prog, "energy": 0.9},
                    {"name": "outro", "bars": 4, "chords": prog, "energy": 0.3}]
    total = sum(s["bars"] for s in sections)
    while total > 96:  # keep pieces under a few minutes
        sections.pop(); total = sum(s["bars"] for s in sections)
    inst = plan.get("instruments") or {}
    def pick(role):  # the model writes "Electric Piano"; GM's names are lower case
        name = re.sub(r"\s+", " ", str(inst.get(role) or "")).strip().lower()
        return name if name in GM else st[role]
    return {"title": str(plan.get("title") or "Untitled")[:60], "style": style,
            "tempo": max(50, min(int(plan.get("tempo") or st["tempo"]), 180)), "key_root": root, "scale": scale,
            "mode": mode, "sections": sections, "seed": int(plan.get("seed") or random.randint(1, 10**6)),
            "chords_inst": pick("chords"), "bass_inst": pick("bass"), "lead_inst": pick("lead"),
            "drums": (st["drums"] if plan.get("drums", True) else None), "bass_rhythm": st["bass_rhythm"],
            "swing": st["swing"], "mood": str(plan.get("mood", ""))[:80]}


DRUMS = {  # 16 steps per bar: (note, steps, velocity); 36 kick 38 snare 42 closed hat 46 open hat 49 crash 51 ride
    "lofi": [(36, (0, 7, 10), 90), (38, (4, 12), 70), (42, (0, 2, 4, 6, 8, 10, 12, 14), 45)],
    "hiphop": [(36, (0, 3, 8, 10), 100), (38, (4, 12), 95), (42, tuple(range(0, 16, 2)), 55)],
    "rock": [(36, (0, 8, 10), 110), (38, (4, 12), 110), (42, tuple(range(0, 16, 2)), 70)],
    "pop": [(36, (0, 8), 100), (38, (4, 12), 95), (42, tuple(range(0, 16, 2)), 60)],
    "four": [(36, (0, 4, 8, 12), 115), (39, (4, 12), 90), (46, (2, 6, 10, 14), 70)],
    "jazz": [(51, (0, 4, 6, 8, 12, 14), 60), (44, (4, 12), 55), (36, (0,), 50)],
    "folk": [(36, (0, 8), 80), (38, (4, 12), 65), (42, (0, 4, 8, 12), 45)],
    "cinematic": [(36, (0, 6, 10), 100), (47, (12, 14), 80), (49, (0,), 60)],
}


def arrange(p: dict):
    """Notes per track: {role: [(start_beat, dur_beats, pitch, velocity)]}."""
    rnd = random.Random(p["seed"])
    root, scale, swing = p["key_root"], p["scale"], p["swing"]
    tracks = {"chords": [], "bass": [], "lead": [], "drums": []}
    scale_pcs = [(root + s) % 12 for s in scale]
    beat = 0.0
    motif = [rnd.choice([0, 1, 2, 2, 3, 4]) for _ in range(4)]
    for si, sec in enumerate(p["sections"]):
        e = sec["energy"]
        for bar in range(sec["bars"]):
            ch_root, ivs = parse_chord(sec["chords"][bar % len(sec["chords"])])
            bass_note = 36 + ch_root if ch_root < 8 else 24 + ch_root
            voicing = sorted(60 + ((ch_root + i) % 12) - (12 if ((ch_root + i) % 12) > 7 else 0) for i in ivs[:4])
            vel = int(55 + 40 * e)
            # chords: sustained in calm parts, rhythmic stabs when energetic
            if e < 0.6 or p["style"] in ("ambient", "cinematic", "classical"):
                tracks["chords"] += [(beat, 3.9, n, vel - 10) for n in voicing]
            else:
                for s in (0, 1.5, 2.5) if p["style"] in ("pop", "rock", "edm", "chiptune") else (0, 2):
                    tracks["chords"] += [(beat + s, 0.9 if s else 1.4, n, vel - 15) for n in voicing]
            # bass
            r = p["bass_rhythm"]
            if r == "whole":
                tracks["bass"].append((beat, 3.9, bass_note, vel))
            elif r == "half":
                tracks["bass"] += [(beat, 1.9, bass_note, vel), (beat + 2, 1.9, bass_note + (7 if rnd.random() < .5 else 0), vel - 8)]
            elif r == "walking":
                steps = [0, ivs[1], ivs[2], ivs[1] + 1 if ivs[1] < 4 else 5]
                tracks["bass"] += [(beat + i, 0.95, bass_note + st, vel - 5) for i, st in enumerate(steps)]
            elif r == "offbeat":
                tracks["bass"] += [(beat + i + 0.5, 0.45, bass_note, vel) for i in range(4)]
            elif r == "syncopated":
                tracks["bass"] += [(beat + t, d, bass_note, vel) for t, d in ((0, 0.7), (0.75, 0.25), (2.5, 1.0))]
            else:  # eighths
                tracks["bass"] += [(beat + i / 2, 0.45, bass_note, vel - (0 if i % 2 == 0 else 10)) for i in range(8)]
            # melody: chord tones on strong beats, scale steps between, a motif that repeats each 2 bars
            if p["sections"][si]["name"] not in ("intro", "outro") or e > 0.5:
                prev = 72 + scale_pcs[0] % 12
                rhythm = [(0, 1), (1, 0.5), (1.5, 0.5), (2, 1), (3, 1)] if e > 0.6 else [(0, 2), (2, 1.5)]
                for k, (t, d) in enumerate(rhythm):
                    if t in (0, 2):
                        target = [(ch_root + i) % 12 for i in ivs]
                    else:
                        target = scale_pcs
                    pc = target[(motif[k % 4] + (bar % 2)) % len(target)]
                    cands = [o * 12 + pc for o in (5, 6, 7) if 64 <= o * 12 + pc <= 86]
                    n = min(cands, key=lambda c: abs(c - prev)) if cands else prev
                    if rnd.random() < 0.15:
                        continue  # breathe
                    tracks["lead"].append((beat + t + (swing if (t % 1) == 0.5 else 0), d * 0.92, n, vel + 5))
                    prev = n
            # drums
            if p["drums"] and e >= 0.3:
                for note, steps, v in DRUMS[p["drums"]]:
                    if e < 0.55 and note in (38, 39, 47):
                        continue
                    for st in steps:
                        t = st / 4 + (swing if st % 2 == 1 or (p["swing"] and st % 4 == 2) else 0)
                        tracks["drums"].append((beat + t, 0.2, note, int(v * (0.75 + 0.3 * e) + rnd.randint(-6, 6))))
                if bar == 0 and si > 0:
                    tracks["drums"].append((beat, 1.5, 49, 90))  # crash into each new section
            beat += 4
    tracks["chords"].append((beat, 4, 60 + root, 50))  # final chord root rings out
    tracks["bass"].append((beat, 4, 36 + root if root < 8 else 24 + root, 70))
    return tracks, beat + 4


# ---------------------------------------------------------------- MIDI file

def _vlq(n: int) -> bytes:
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80); n >>= 7
    return bytes(reversed(out))


def write_midi(path: Path, p: dict, tracks: dict, ppq: int = 480):
    chans = {"chords": (0, GM[p["chords_inst"]]), "bass": (1, GM[p["bass_inst"]]), "lead": (2, GM[p["lead_inst"]]),
             "drums": (9, 0)}
    chunks = []
    tempo = int(60_000_000 / p["tempo"])
    title = p["title"].encode("utf-8")[:120]
    meta = (b"\x00\xff\x03" + _vlq(len(title)) + title + b"\x00\xff\x51\x03" + tempo.to_bytes(3, "big")
            + b"\x00\xff\x58\x04\x04\x02\x18\x08" + b"\x00\xff\x2f\x00")
    chunks.append(meta)
    for role, notes in tracks.items():
        if not notes:
            continue
        ch, prog = chans[role]
        ev = []
        for s, d, n, v in notes:
            ev.append((round(s * ppq), 1, 0x90 | ch, n, max(1, min(v, 127))))
            ev.append((round((s + d) * ppq), 0, 0x80 | ch, n, 0))
        ev.sort()
        data, last = bytearray(), 0
        name = role.encode()
        data += b"\x00\xff\x03" + _vlq(len(name)) + name
        if ch != 9:
            data += bytes([0, 0xC0 | ch, prog])
        data += bytes([0, 0xB0 | ch, 91, 40])  # a little reverb
        for t, _, st, n, v in ev:
            data += _vlq(t - last) + bytes([st, n, v]); last = t
        data += b"\x00\xff\x2f\x00"
        chunks.append(bytes(data))
    with open(path, "wb") as f:
        f.write(b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), ppq))
        for c in chunks:
            f.write(b"MTrk" + struct.pack(">I", len(c)) + c)
    return chans


# ---------------------------------------------------------------- audio

def ensure_soundfont(progress=None) -> Path:
    override = os.environ.get("ORACLE_SOUNDFONT")
    if override and Path(override).is_file():
        return Path(override)
    f = music_dir() / SOUNDFONT["file"]
    if not f.exists():
        from .imagegen import download
        download(SOUNDFONT["url"], f, progress, f"downloading the instrument sounds ({SOUNDFONT['name']})")
    return f


def _tinysoundfont():
    try:
        import tinysoundfont
        return tinysoundfont
    except ImportError:
        pass
    if getattr(sys, "frozen", False) or not setup.enabled():
        raise MusicError("the instrument player (tinysoundfont) is missing")
    # --no-deps: its pyaudio dependency is only for live playback and often fails to build
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "tinysoundfont"],
                       capture_output=True, text=True)
    import importlib
    importlib.invalidate_caches()
    try:
        import tinysoundfont
        return tinysoundfont
    except ImportError:
        raise MusicError("could not install the instrument player: " + (r.stderr or "").strip()[-300:])


def render(p: dict, tracks: dict, length_beats: float, sf2: Path, wav: Path):
    tinysoundfont = _tinysoundfont()
    synth = tinysoundfont.Synth(samplerate=RATE, gain=-3)
    sfid = synth.sfload(str(sf2))
    chans = {"chords": (0, GM[p["chords_inst"]]), "bass": (1, GM[p["bass_inst"]]), "lead": (2, GM[p["lead_inst"]])}
    for ch, prog in chans.values():
        synth.program_select(ch, sfid, 0, prog)
    synth.program_select(9, sfid, 128, 0, is_drums=True)
    spb = 60.0 / p["tempo"]
    ev = []
    for role, notes in tracks.items():
        ch = 9 if role == "drums" else chans[role][0]
        for s, d, n, v in notes:
            ev.append((s * spb, 1, ch, n, v)); ev.append(((s + d) * spb, 0, ch, n, 0))
    ev.sort()
    out, t = array("f"), 0.0
    for when, on, ch, n, v in ev + [(length_beats * spb + 2.5, -1, 0, 0, 0)]:
        frames = int((when - t) * RATE)
        if frames > 0:
            out.frombytes(bytes(synth.generate(frames)))
            t += frames / RATE
        if on == 1:
            synth.noteon(ch, n, v)
        elif on == 0:
            synth.noteoff(ch, n)
    peak = max(1e-6, max(abs(x) for x in out[::7]) if out else 1)
    k = 0.89 / peak if peak > 0.89 else 1.0
    pcm = array("h", (int(max(-1.0, min(1.0, x * k)) * 32767) for x in out))
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(pcm.tobytes())
    return len(out) / 2 / RATE


def peaks(wav: Path, n: int = 400) -> list:
    """Loudness envelope for the waveform drawing."""
    with wave.open(str(wav), "rb") as w:
        frames = w.readframes(w.getnframes())
        ch = w.getnchannels()
    a = array("h"); a.frombytes(frames)
    step = max(1, len(a) // (n * ch) * ch)
    return [round(max((abs(x) for x in a[i:i + step:ch * 8]), default=0) / 32768, 3) for i in range(0, len(a), step)][:n]


def to_mp3(wav: Path, mp3: Path, level: bool = True):
    from .videogen import ffmpeg
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    af = ["-af", "loudnorm=I=-14:TP=-1.5:LRA=11"] if level else []
    r = subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", str(wav), *af,
                        "-ar", str(RATE), "-codec:a", "libmp3lame", "-b:a", "256k", str(mp3)],
                       capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise MusicError("could not encode the MP3: " + (r.stderr or "").strip()[-300:])


def compose(plan: dict, request: str = "", progress=None) -> dict:
    p = normalise(plan, request)
    sf2 = ensure_soundfont(progress)
    setup._say(progress, f"arranging: {p['style']}, {p['tempo']} BPM, {sum(s['bars'] for s in p['sections'])} bars")
    tracks, length = arrange(p)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", p["title"].lower()).strip("-")[:40] or "piece"
    base = music_dir() / f"{slug}-{stamp}"
    write_midi(base.with_suffix(".mid"), p, tracks)
    setup._say(progress, "performing: playing every part through the instruments")
    t0 = time.time()
    seconds = render(p, tracks, length, sf2, base.with_suffix(".wav"))
    setup._say(progress, "mixing: levelling and encoding the MP3")
    to_mp3(base.with_suffix(".wav"), base.with_suffix(".mp3"))
    return {"base": base.name, "title": p["title"], "style": p["style"], "tempo": p["tempo"],
            "sections": [f"{s['name']} ({s['bars']} bars: {' '.join(s['chords'])})" for s in p["sections"]],
            "instruments": {r: p[f"{r}_inst"] for r in ("chords", "bass", "lead")}, "drums": bool(p["drums"]),
            "duration": round(seconds, 1), "render_seconds": round(time.time() - t0, 1),
            "peaks": peaks(base.with_suffix(".wav"))}
