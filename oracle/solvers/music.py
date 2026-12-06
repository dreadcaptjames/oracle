"""Music requests: songs (ACE-Step) or composed pieces (MIDI arranger)."""
from __future__ import annotations

import json
import re

from .. import music, songgen
from ..core import Answer

_VERB = r"(make|compose|write|create|generate|produce|give me|play|record|score)"
_NOUN = (r"(song|music|track|beat|melody|tune|jingle|soundtrack|score|loop|instrumental|lo-?fi|rap|anthem|"
         r"lullaby|ballad|chiptune|8-?bit music|soundscape|piece|sonata|waltz|symphony|theme|riff|chord progression|midi)")
_INTENT = re.compile(rf"\b{_VERB}\b.{{0,60}}\b{_NOUN}s?\b", re.I | re.S)
_NOT_MUSIC = re.compile(r"\b(function|class|script|python|javascript|code|api|program|html|css|player|playlist|"
                        r"spotify|download|lyrics only|just the lyrics|write lyrics|chess|game theory|unit test|"
                        r"essay|story|poem)\b|\b(what|who|which|when|recommend)\b.{0,40}\b(song|music|album|band)\b",
                        re.I)
_COMPOSE = re.compile(r"\b(compose|composition|midi|melody|chiptune|8-?bit|sheet music|piano piece|chord progression|"
                      r"waltz|sonata|quick)\b", re.I)
_INSTRUMENTAL = re.compile(r"\b(instrumental|no vocals|without vocals|no singing|beat|loop|soundscape|ambient|lo-?fi)\b", re.I)

PLAN_SYSTEM = """You are a composer. Plan an original piece for the request as JSON only:
{"title": "...", "style": "lofi|hiphop|ambient|cinematic|classical|piano|jazz|rock|pop|edm|chiptune|folk",
 "tempo": 60-170, "key": "A minor", "mood": "...",
 "instruments": {"chords": "...", "bass": "...", "lead": "..."},  (General MIDI names like "electric piano", "fingered bass", "flute", "strings", "warm pad")
 "drums": true|false,
 "sections": [{"name": "intro", "bars": 4, "chords": ["Am7", "Fmaj7", "C", "G"], "energy": 0.3}, ...]}
Use 4-6 sections, 4-8 bars each, idiomatic chord progressions for the style, and an energy curve that builds and resolves."""

SONG_SYSTEM = """You are a songwriter and producer. Write a brief for a music model as JSON only:
{"title": "...", "tags": "genre, sub-genre, instruments, mood, tempo in BPM, vocal style (e.g. female vocal) or instrumental",
 "lyrics": "[verse]\\n...\\n\\n[chorus]\\n...\\n\\n[verse]\\n...\\n\\n[chorus]\\n...\\n\\n[bridge]\\n...\\n\\n[chorus]\\n...",
 "duration": 60-180}
Tags: 8-14 short comma-separated descriptors. Lyrics: original, singable, vivid, with a memorable chorus; short lines.
If the request is instrumental, set "lyrics" to "[instrumental]" and put "instrumental" in the tags."""


def wants_music(question: str) -> bool:
    from ..intent import wants_text_about
    return bool(_INTENT.search(question)) and not _NOT_MUSIC.search(question) and not wants_text_about(question)


def mode_of(question: str) -> str:
    return "compose" if _COMPOSE.search(question) else "song"


def user_lyrics(question: str) -> str | None:
    m = re.search(r"lyrics?\s*[:\-]\s*(.+)$", question, re.I | re.S) or re.search(r'"""(.+?)"""', question, re.S)
    return m.group(1).strip() if m and len(m.group(1).strip()) > 20 else None


def _json(llm, system, question):
    if llm is None or not llm.available():
        return {}
    try:
        raw = llm.generate(f"Request: {question}", system=system, temperature=0.8)
        m = re.search(r"\{.*\}", raw, re.S)
        return json.loads(m.group(0)) if m else {}
    except Exception:
        return {}


class MusicSolver:
    def __init__(self, llm=None):
        self.llm = llm

    def solve(self, question, on_status=None, mode=None, tags=None, lyrics=None, duration=None, title=None) -> Answer:
        say = on_status or (lambda m: None)
        mode = mode or mode_of(question)
        try:
            if mode == "compose":
                say("planning the composition")
                plan = _json(self.llm, PLAN_SYSTEM, question)
                r = music.compose(plan, question, progress=on_status)
                trace = [f"Composed by ORACLE's arranger from a plan by the language model ({r['style']}, "
                         f"{r['tempo']} BPM)" if plan else f"Composed by ORACLE's arranger ({r['style']}, {r['tempo']} BPM)",
                         "Structure:\n" + "\n".join(r["sections"]),
                         "Instruments: " + ", ".join(f"{k}: {v}" for k, v in r["instruments"].items())
                         + (", drums" if r["drums"] else ""),
                         f"{r['duration']} s of audio, performed in {r['render_seconds']} s"]
                meta = {"kind": "composed", "title": r["title"], "tags": f"{r['style']}, {r['tempo']} BPM",
                        "lyrics": "", "files": ["mp3", "wav", "mid"]}
            else:
                brief = {} if tags else _json(self.llm, SONG_SYSTEM, question)
                say("writing the song") if not tags else None
                instrumental = bool(_INSTRUMENTAL.search(question))
                tags = tags or brief.get("tags") or ("instrumental, " if instrumental else "") + question[:200]
                lyrics = lyrics or user_lyrics(question) or brief.get("lyrics") or "[instrumental]"
                if instrumental and not user_lyrics(question):
                    lyrics = "[instrumental]"
                dur = duration or brief.get("duration") or (120 if lyrics != "[instrumental]" else 90)
                try:
                    r = songgen.generate(tags, lyrics, dur, progress=on_status)
                except Exception as err:
                    # the song engine couldn't run here: compose an instrumental instead of giving up
                    say("the song engine failed, so composing an instrumental instead")
                    a = self.solve(question, on_status=on_status, mode="compose")
                    if a.meta.get("kind") == "unknown":  # both failed: say why the song engine failed first
                        raise Exception(f"{err} (and the composer fallback also failed: "
                                        f"{a.answer.replace('I couldn' + chr(39) + 't make that music: ', '')})")
                    a.reasoning = [f"The song engine ({songgen.engine()['name']}) failed: {str(err)[:400]}",
                                   "So ORACLE's composer made an instrumental instead (no vocals)."] + a.reasoning
                    return a
                r["title"] = title or brief.get("title") or (re.sub(r"\s+", " ", question).strip()[:60])
                trace = [f"Sung and played by {songgen.engine()['name']} on your GPU"]
                if not brief and not tags and lyrics == "[instrumental]" and not instrumental:
                    trace.append("No language model was available to write lyrics, so this one is instrumental.")
                trace += [
                         "Style tags: " + tags, "Lyrics:\n" + lyrics,
                         f"{r['duration']} s of audio, rendered in {r['render_seconds']} s · seed {r['seed']}"]
                meta = {"kind": "song", "title": r["title"], "tags": tags, "lyrics": lyrics,
                        "duration_asked": dur, "files": ["mp3", "wav"]}
        except Exception as e:
            return Answer(f"I couldn't make that music: {e}", "music", 0.0, [], meta={"kind": "unknown"})
        meta["audio"] = {"base": r["base"], "duration": r["duration"], "peaks": r["peaks"]}
        meta["mode"] = mode
        return Answer(meta["title"], f"music:{'composer' if mode == 'compose' else songgen.engine()['name']}", 0.9,
                      trace, format="audio", meta=meta)
