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
Tags: 8-14 short comma-separated descriptors. Lyrics: a first draft only (a lyricist rewrites them next):
find one specific story or image, a hook line for the chorus, short singable lines.
If the request is instrumental, set "lyrics" to "[instrumental]" and put "instrumental" in the tags."""

LYRICIST_SYSTEM = """You are an award-winning lyricist. Rewrite the draft song below into the best lyrics you can write.
Craft rules:
- Pick ONE fresh angle: a specific person, place, moment or object. Tell a small story that moves forward
  verse to verse; the second verse must reveal something new, not repeat the first.
- Show, don't tell: concrete sensory details (the chipped mug, 3 a.m. neon, rain on a tin roof), not
  abstract feelings. Use at least one striking metaphor that is yours, not a stock phrase.
- BANNED clichés: fire/desire, heart/apart, soul, "in the night", "set me free", "fly away", "spread my wings",
  "dance in the rain", "stars in the sky", "never let go", "the way you make me feel", "shine so bright",
  "rise up", "broken heart", "lost in your eyes", "here we go". If a line could be in any song, cut it.
- Chorus: a short, catchy title/hook line that appears in it at least twice, gains new meaning after each verse.
- Rhyme: mix perfect, slant and internal rhyme (e.g. AABB or ABAB per section); never force a word just to rhyme.
- Rhythm: 6-10 syllables per line, matching line lengths within a section so it sings on a beat.
- Structure: [verse], [pre-chorus] (builds tension), [chorus], [verse], [pre-chorus], [chorus], [bridge]
  (a twist or change of perspective), [chorus]. 4 lines per verse, 2-4 per pre-chorus, 4-6 per chorus.
- Keep the requested language, genre, mood and any names or facts the user gave.
Return only the lyrics with section tags like [verse], no commentary."""

CRITIC_SYSTEM = """You are a demanding lyric editor. Find the weak lines in these lyrics: clichés, vague abstractions,
forced rhymes, lines that break the rhythm, a chorus that isn't memorable, a second verse that adds nothing.
Then output the improved full lyrics, fixing every weak line while keeping what is already strong.
Return only the lyrics with section tags, no commentary."""


def _clean_lyrics(text: str) -> str:
    text = re.sub(r"^```\w*|```$", "", (text or "").strip(), flags=re.M).strip()
    text = re.sub(r"\[(Verse|Chorus|Bridge|Pre-Chorus|Outro|Intro|Hook)[^\]]*\]",
                  lambda m: m.group(0).lower(), text, flags=re.I)
    start = text.find("[")
    return text[start:].strip() if start > 0 and start < 200 else text


def write_lyrics(llm, request: str, draft: str = "", say=lambda m: None) -> str:
    """Draft -> lyricist rewrite -> editor pass. Falls back to the best earlier version."""
    best = draft
    if llm is None or not llm.available():
        return best
    for system, label, body in (
            (LYRICIST_SYSTEM, "writing the lyrics", f"Request: {request[:1500]}\n\nDraft:\n{draft[:4000]}"),
            (CRITIC_SYSTEM, "polishing the lyrics", None)):
        say(label)
        try:
            out = llm.generate(body or f"Request: {request[:1500]}\n\nLyrics:\n{best[:4000]}", system=system,
                               temperature=0.9 if system is LYRICIST_SYSTEM else 0.6)
        except Exception:
            break
        out = _clean_lyrics(out if isinstance(out, str) else str(out))
        if out.count("[") >= 3 and len(out) > 120 and not _refused(out):
            best = out
    return best


def _refused(text: str) -> bool:
    return bool(re.match(r"\s*(I'm sorry|I am sorry|I can't|I cannot|As an AI)", text, re.I))


PRODUCER_SYSTEM = """You are a record producer. Read these lyrics closely: their story, mood, rhythm of the lines,
the section structure and any genre or style the writer gave. Plan the studio recording as JSON only:
{"title": "...", "genre": "main genre, sub-genre", "bpm": 60-180, "key": "e.g. A minor",
 "vocal": "e.g. warm male lead vocal with harmonies",
 "instruments": "4-7 specific instruments, e.g. fingerpicked acoustic guitar, upright bass, brushed drums, pedal steel",
 "mood": "3-5 words", "production": "e.g. intimate, warm analog tape, wide stereo, punchy modern mix"}
Fit the music to the words: a sad slow ballad is not upbeat pop. Respect the requested style if one is given."""

STUDIO = "real instruments played by session musicians, natural dynamics, warm balanced mix, clear vocals, high fidelity"
VOCALS = {"female": "female lead vocal", "male": "male lead vocal", "duet": "male and female duet vocals",
          "choir": "lead vocal with choir backing", "rap": "rap vocals, rhythmic flow"}


def produce(llm, lyrics: str, style: str = "", vocal: str = "", title: str = "") -> dict:
    """Read the lyrics and plan the recording: tags for the song model, tempo, title."""
    plan = _json(llm, PRODUCER_SYSTEM, (f"Requested style: {style}\n" if style else "") +
                 (f"Requested vocals: {VOCALS.get(vocal, vocal)}\n" if vocal and vocal != "auto" else "") +
                 f"Lyrics:\n{lyrics[:5000]}")
    parts = [style or plan.get("genre"), plan.get("mood"), plan.get("instruments"),
             VOCALS.get(vocal, vocal) if vocal and vocal != "auto" else plan.get("vocal"),
             f"{int(plan['bpm'])} bpm" if str(plan.get("bpm", "")).isdigit() else None,
             plan.get("key"), plan.get("production"), STUDIO]
    tags = ", ".join(str(x).strip() for x in parts if x and str(x).strip())
    try:
        bpm = max(60, min(int(plan.get("bpm") or 100), 180))
    except (TypeError, ValueError):
        bpm = 100
    return {"tags": tags[:900], "bpm": bpm, "title": title or str(plan.get("title") or "")[:80], "plan": plan}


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

    def from_lyrics(self, lyrics: str, style: str = "", vocal: str = "", length=None, quality: str = "standard",
                    title: str = "", on_status=None) -> Answer:
        """Lyrics ORACLE (or you) wrote -> a full produced song with vocals. Never falls back to MIDI."""
        from ..writing import singable, song_sections, sung_seconds
        say = on_status or (lambda m: None)
        sections = song_sections(lyrics)
        if not sections:
            return Answer("I couldn't find any lyrics to sing in that.", "music", 0.0, [], meta={"kind": "unknown"})
        sung = singable(lyrics)
        say("reading the lyrics and planning the recording")
        brief = produce(self.llm, lyrics, style, vocal, title)
        need = sung_seconds(lyrics, brief["bpm"])
        dur = float(length) if str(length or "").replace(".", "").isdigit() else need
        dur = max(30.0, min(dur, 240.0))
        steps = {"draft": 30, "standard": 60, "studio": 100}.get(quality, 60)
        try:
            r = songgen.generate(brief["tags"], sung, dur, progress=on_status, steps=steps, quality=quality)
        except Exception as e:
            return Answer(f"I couldn't record that song: {e}", "music", 0.0,
                          ["The song engine (ACE-Step) is what sings lyrics; ORACLE won't swap in a MIDI version for "
                           "a song with words."], meta={"kind": "unknown"})
        kinds = [k.strip("[]") for k, _ in sections]
        name = brief["title"] or (sections[0][1][0][:60] if sections[0][1] else "Untitled")
        trace = [f"Read {len(sections)} sections: " + " → ".join(kinds),
                 "Production plan: " + "; ".join(f"{k}: {v}" for k, v in brief["plan"].items() if v) if brief["plan"]
                 else "No language model was available, so the style comes from your settings only.",
                 "Style tags: " + brief["tags"],
                 f"Length {int(dur // 60)}:{int(dur % 60):02d} (the lyrics need about {int(need // 60)}:{int(need % 60):02d}"
                 + (", so it was capped at 4:00, the song engine's limit" if need > 240 else "") + ")",
                 "Lyrics as sung:\n" + sung,
                 f"{r['duration']} s of audio, recorded in {r['render_seconds']} s · {r.get('model') or str(steps) + ' steps'} model · seed {r['seed']}"]
        meta = {"kind": "song", "title": name, "tags": brief["tags"], "lyrics": sung, "duration_asked": dur,
                "files": ["mp3", "wav"], "audio": {"base": r["base"], "duration": r["duration"], "peaks": r["peaks"]},
                "mode": "song", "quality": quality}
        return Answer(name, f"music:{songgen.engine_name()}", 0.9, trace, format="audio", meta=meta)

    def solve(self, question, on_status=None, mode=None, tags=None, lyrics=None, duration=None, title=None,
              quality="") -> Answer:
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
                elif brief.get("lyrics") and lyrics == brief.get("lyrics") and lyrics != "[instrumental]":
                    lyrics = write_lyrics(self.llm, question, lyrics, say)
                dur = duration or brief.get("duration") or (120 if lyrics != "[instrumental]" else 90)
                try:
                    r = songgen.generate(tags, lyrics, dur, progress=on_status, **({"quality": quality} if quality else {}))
                except Exception as err:
                    if lyrics and lyrics != "[instrumental]":
                        raise  # words need a singer: a MIDI instrumental isn't what was asked for
                    # the song engine couldn't run here: compose an instrumental instead of giving up
                    say("the song engine failed, so composing an instrumental instead")
                    a = self.solve(question, on_status=on_status, mode="compose")
                    if a.meta.get("kind") == "unknown":  # both failed: say why the song engine failed first
                        raise Exception(f"{err} (and the composer fallback also failed: "
                                        f"{a.answer.replace('I couldn' + chr(39) + 't make that music: ', '')})")
                    a.reasoning = [f"The song engine ({songgen.engine_name()}) failed: {str(err)[:400]}",
                                   "So ORACLE's composer made an instrumental instead (no vocals)."] + a.reasoning
                    return a
                r["title"] = title or brief.get("title") or (re.sub(r"\s+", " ", question).strip()[:60])
                trace = [f"Sung and played by {songgen.engine_name()}"]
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
        return Answer(meta["title"], f"music:{'composer' if mode == 'compose' else songgen.engine_name()}", 0.9,
                      trace, format="audio", meta=meta)
