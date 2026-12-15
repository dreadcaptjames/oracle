"""Watching a YouTube video from its link: title, channel, description, chapters and the spoken transcript (captions),
then a summary of what happens, the content and the highlights, with clickable timestamps. When a video has no
captions, a few frames are looked at with the vision model instead.

The result is kept as conversation knowledge (like a research run), so follow-up questions, pictures, videos and songs
later in the conversation can draw on what was in the video."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

URL = re.compile(r"https?://(?:www\.|m\.|music\.)?(?:youtube\.com/(?:watch\?[^\s]*?v=|shorts/|live/|embed/)|youtu\.be/)"
                 r"([A-Za-z0-9_-]{11})[^\s)>\]]*")


class YouTubeError(Exception):
    pass


def find(text: str):
    """(full link, video id) of the first YouTube link in the text, or None."""
    m = URL.search(text or "")
    return (m.group(0), m.group(1)) if m else None


def wants_youtube(text: str) -> bool:
    return find(text) is not None


def _ytdlp():
    try:
        import yt_dlp
        return yt_dlp
    except ImportError:
        pass
    from . import setup
    if getattr(sys, "frozen", False) or not setup.enabled():
        raise YouTubeError("the YouTube reader (yt-dlp) is missing")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "yt-dlp"], capture_output=True, text=True)
    import importlib
    importlib.invalidate_caches()
    try:
        import yt_dlp
        return yt_dlp
    except ImportError:
        raise YouTubeError("could not install the YouTube reader: " + (r.stderr or "").strip()[-300:])


def clock(sec) -> str:
    sec = int(sec or 0)
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _pick_track(info: dict):
    """The best caption track: the uploader's own captions before automatic ones, English or the video's language."""
    lang = (info.get("language") or "").split("-")[0]
    for pool in (info.get("subtitles") or {}, info.get("automatic_captions") or {}):
        keys = [k for k in pool if k != "live_chat"]
        order = sorted(keys, key=lambda k: (0 if k.split("-")[0] == "en" and "orig" in k else
                                            1 if k in ("en", "en-US", "en-GB") else
                                            2 if k.split("-")[0] == "en" else
                                            3 if lang and k.split("-")[0] == lang else 9, k))
        for k in order[:3]:
            fmts = {f.get("ext"): f.get("url") for f in pool[k] if f.get("url")}
            for ext in ("json3", "vtt", "srv1", "ttml"):
                if fmts.get(ext):
                    return k, ext, fmts[ext]
    return None


def parse_json3(raw: str) -> list:
    out = []
    for ev in json.loads(raw).get("events", []):
        text = "".join(s.get("utf8", "") for s in ev.get("segs") or []).replace("\n", " ").strip()
        if text:
            out.append((ev.get("tStartMs", 0) / 1000, text))
    return out


def parse_vtt(raw: str) -> list:
    out, t = [], None
    for line in raw.splitlines():
        m = re.match(r"(?:(\d+):)?(\d+):(\d+)[.,]\d+\s+-->", line)
        if m:
            t = int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            continue
        line = re.sub(r"<[^>]+>", "", line).strip()
        if t is not None and line and not line.isdigit() and not line.startswith(("WEBVTT", "Kind:", "Language:")):
            if not out or out[-1][1] != line:  # automatic captions repeat each line as it scrolls
                out.append((t, line))
    return out


def lines_to_text(lines: list, every: int = 30) -> str:
    """The transcript as paragraphs, each opened with its [m:ss] time, a new one about every `every` seconds."""
    paras, cur, start, last = [], [], None, ""
    for t, text in lines:
        if text == last:
            continue
        last = text
        if start is None:
            start = t
        cur.append(text)
        if t - start >= every:
            paras.append(f"[{clock(start)}] " + " ".join(cur)); cur, start = [], None
    if cur:
        paras.append(f"[{clock(start)}] " + " ".join(cur))
    return re.sub(r"\s+", " ", "\n".join(paras).replace("\n", "\x00")).replace("\x00", "\n")


def fetch(url: str, on_status=None) -> dict:
    """Everything readable about a video without downloading it."""
    say = on_status or (lambda m: None)
    yt = _ytdlp()
    say("reading the YouTube video's page")
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True}
    try:
        with yt.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
            track = _pick_track(info)
            lines = []
            if track:
                say("reading the transcript")
                try:
                    raw = ydl.urlopen(track[2]).read().decode("utf-8", "replace")
                    lines = parse_json3(raw) if track[1] == "json3" else parse_vtt(raw)
                except Exception:
                    lines = []
    except Exception as e:
        raise YouTubeError(re.sub(r"\x1b\[[0-9;]*m", "", str(e)).replace("ERROR: ", "")[:400])
    return {"id": info.get("id"), "url": info.get("webpage_url") or url, "title": info.get("title") or "",
            "channel": info.get("channel") or info.get("uploader") or "", "date": info.get("upload_date") or "",
            "duration": info.get("duration") or 0, "views": info.get("view_count"), "likes": info.get("like_count"),
            "description": (info.get("description") or "")[:5000], "tags": (info.get("tags") or [])[:20],
            "chapters": [(c.get("start_time", 0), c.get("title", "")) for c in info.get("chapters") or []],
            "language": track[0] if track else "", "auto_captions": bool(track) and track[0] not in (info.get("subtitles") or {}),
            "transcript": lines, "thumbnail": info.get("thumbnail") or ""}


_SMALL = {}


def small_copy(url: str, on_status=None) -> Path:
    """A small copy of the video (sound included), downloaded once per link."""
    if url in _SMALL and _SMALL[url].exists():
        return _SMALL[url]
    yt = _ytdlp()
    (on_status or (lambda m: None))("downloading a small copy to look at")
    d = Path(tempfile.mkdtemp(prefix="oracle-yt-"))
    opts = {"quiet": True, "no_warnings": True, "noplaylist": True, "outtmpl": str(d / "v.%(ext)s"),
            "format": "worst[height>=240][ext=mp4]/worst[height>=240]/worst", "max_filesize": 300 * 2**20}
    with yt.YoutubeDL(opts) as ydl:
        ydl.download([url])
    vids = [p for p in d.iterdir() if p.is_file()]
    if not vids:
        raise YouTubeError("the video couldn't be downloaded")
    _SMALL[url] = vids[0]
    return vids[0]


def frames(url: str, on_status=None, n: int = 8) -> list:
    """For videos without captions: n frames from a small copy, for the vision model."""
    from . import attachments
    return attachments.video_frames(small_copy(url, on_status), n)


def listen(url: str, on_status=None) -> list:
    """For videos without captions: transcribe the sound on this computer. [(seconds, text)]"""
    from . import transcribe
    t = transcribe.transcribe(small_copy(url, on_status), on_status)
    return [(a, txt) for a, _b, txt in t["segments"]]


def header(v: dict) -> str:
    bits = [f"Title: {v['title']}", f"Channel: {v['channel']}"]
    if v["date"]:
        bits.append(f"Published: {v['date'][:4]}-{v['date'][4:6]}-{v['date'][6:]}")
    if v["duration"]:
        bits.append(f"Length: {clock(v['duration'])}")
    if v.get("views") is not None:
        bits.append(f"Views: {v['views']:,}")
    if v["chapters"]:
        bits.append("Chapters:\n" + "\n".join(f"[{clock(t)}] {c}" for t, c in v["chapters"]))
    if v["description"]:
        bits.append("Description:\n" + v["description"])
    return "\n".join(bits)


SUMMARY_SYSTEM = """You watched a YouTube video through its transcript (and details, or a few frames). Write for someone
who hasn't seen it. Use Markdown with these sections, leaving out any that don't fit:
## In short        2-4 sentences: what the video is and its main takeaway.
## What happens     the video in order, as a timeline: "- **[m:ss]** what happens / is said". Cover the whole video.
## Highlights       the best, most important or most surprising moments, each with its [m:ss] time and why it matters.
## Key points       facts, figures, steps, claims, recommendations, products or names mentioned, as bullets.
## Notable quotes   up to 4 short exact quotes with their [m:ss] time.
If the user asked something specific about the video, answer it first, under "## Your question".
Rules: use only what is in the material; say when something is unclear (automatic captions mishear names, so give
the likely spelling). Times must come from the transcript's [m:ss] marks. Don't invent visuals the transcript
doesn't describe."""

CHUNK_SYSTEM = """Summarise this part of a video transcript as dense notes in time order: "- [m:ss] what happens / is
said", keeping names, numbers, steps, claims and memorable quotes (exact). 15-30 bullets."""

BRIEF_SYSTEM = """Condense this video summary into a knowledge brief another assistant will use later in the same
conversation: what the video is (title, channel), and the concrete facts, names, figures, steps, descriptions and
conclusions in it. Plain bullets, no timestamps, under 350 words."""


def _times_to_links(text: str, url_base: str) -> str:
    """[m:ss] → a link that opens the video at that moment."""
    def link(m):
        parts = [int(x) for x in m.group(1).split(":")]
        sec = sum(p * 60 ** i for i, p in enumerate(reversed(parts)))
        return f"[{m.group(1)}]({url_base}&t={sec}s)"
    return re.sub(r"(?<!\()\[(\d{1,2}(?::\d{2}){1,2})\](?!\()", link, text)


class YouTubeSolver:
    CHUNK = 14000

    def __init__(self, llm, vision=None):
        self.llm, self.vision = llm, vision

    def _gen(self, prompt, system, temperature=0.2):
        return self.llm.generate(prompt, system=system, temperature=temperature)

    def solve(self, question: str, on_status=None, knowledge: str = ""):
        from .core import Answer
        say = on_status or (lambda m: None)
        link, vid = find(question)
        ask = URL.sub("", question).strip(" \n:-,")
        try:
            v = fetch(link, on_status)
        except YouTubeError as e:
            return Answer(f"I couldn't open that YouTube video: {e}", "youtube", 0.0,
                          ["The video may be private, age-restricted, removed or region-locked, or YouTube changed its "
                           "page and the reader needs an update."], format="markdown")
        trace = [f"Video: {v['title']} — {v['channel']} ({clock(v['duration'])})"]
        heard = False
        if not v["transcript"] and (v.get("duration") or 0) <= 3 * 3600:
            try:  # no captions: listen to it instead
                v["transcript"] = listen(link, on_status)
                heard = bool(v["transcript"])
            except Exception as e:
                if e.__class__.__name__ == "Cancelled":
                    raise
        transcript = lines_to_text(v["transcript"])
        from .transcribe import wants_transcript
        if transcript and wants_transcript(ask):  # "transcribe this video": the words themselves, not a summary
            base = f"https://www.youtube.com/watch?v={vid}"
            top = f"**[{v['title']}]({base})** · {v['channel']}" + (f" · {clock(v['duration'])}" if v["duration"] else "")
            how = ("transcribed on this computer" if heard else
                   f"{'automatic ' if v['auto_captions'] else ''}captions ({v['language']})")
            return Answer(f"{top}\n\n*Transcript: {how}*\n\n" + _times_to_links(transcript.replace("\n", "\n\n"), base),
                          "youtube", 0.9, trace + [f"Transcript from {how}."], format="markdown",
                          meta={"kind": "sourced", "sources": [{"n": 1, "title": v["title"], "url": base}]})
        material = header(v)
        if transcript:
            trace.append(f"No captions, so I transcribed the sound on this computer ({len(transcript.split()):,} words)."
                         if heard else f"Read the {'automatic ' if v['auto_captions'] else ''}transcript "
                         f"({v['language']}, {len(transcript.split()):,} words).")
            if len(transcript) > self.CHUNK:
                parts = [transcript[i:i + self.CHUNK] for i in range(0, len(transcript), self.CHUNK)][:12]
                notes = []
                for i, p in enumerate(parts, 1):
                    say(f"watching part {i} of {len(parts)}")
                    try:
                        notes.append(self._gen(p, CHUNK_SYSTEM).strip())
                    except Exception:
                        notes.append(p[:2500])
                material += "\n\nTranscript notes, in order:\n" + "\n".join(notes)
                trace.append(f"Long video: read it in {len(parts)} parts first.")
            else:
                material += "\n\nTranscript:\n" + transcript
        else:
            seen = self._look(link, ask, on_status)
            if seen:
                material += "\n\nNo captions; what a few frames show:\n" + seen
                trace.append("No captions, so I looked at frames from the video instead.")
            else:
                trace.append("No captions and the frames couldn't be looked at: the summary rests on the title, "
                             "description and chapters only.")
        if knowledge:
            material = f"Earlier research in this conversation (for context):\n{knowledge}\n\n{material}"
        say("summarising the video")
        prompt = (f"User's question: {ask}\n\n" if ask else "") + material
        body = self._gen(prompt, SUMMARY_SYSTEM, 0.2).strip()
        base = f"https://www.youtube.com/watch?v={vid}"
        top = f"**[{v['title']}]({base})** · {v['channel']}" + (f" · {clock(v['duration'])}" if v["duration"] else "")
        text = top + "\n\n" + _times_to_links(body, base)
        try:
            brief = self._gen(f"Video: {v['title']} ({v['channel']})\n\n{body}", BRIEF_SYSTEM, 0.1).strip()
        except Exception:
            brief = body[:3000]
        return Answer(text, "youtube", 0.8 if transcript else 0.5, trace, format="markdown",
                      meta={"kind": "sourced" if transcript else "likely",
                            "research": {"sources": 1, "rounds": 1, "topic": v["title"][:200], "brief": brief[:4000]},
                            "knowledge": True, "youtube": {"id": vid, "title": v["title"], "channel": v["channel"]},
                            "sources": [{"n": 1, "title": v["title"], "url": base}]})

    def _look(self, link, ask, on_status):
        if self.vision is None:
            return ""
        try:
            shots = frames(link, on_status)
            if not shots:
                return ""
            items = [{"kind": "image", "path": f, "name": f"frame at {clock(t)}"} for t, f in shots]
            notes = ", ".join(clock(t) for t, _ in shots)
            return f"(frames at {notes})\n" + self.vision(items, ask or "Describe what happens across these frames, "
                                                                        "in order, and what the video is about.")
        except Exception:
            return ""
