"""Creative writing and songwriting.

Writing works like a writer, not a one-shot reply:
  1. brief    form, genre, audience, tone, point of view, length, constraints (stated, so you can steer)
  2. plan     a beat sheet, outline or stanza plan (skipped on Instant and for very short forms)
  3. draft
  4. critique against the craft (specific, concrete detail; showing over telling; a distinct voice;
              no clichés; a strong opening and ending) and against the form's rules, which are also
              checked mechanically where possible (haiku syllables, sonnet and limerick line counts,
              rhymes, word counts)
  5. revise   once on Think, twice on All in
Follow-ups in the conversation revise the piece ("make it darker", "shorter ending").

Songwriting writes lyrics a singer can sing: sections ([Verse 1], [Pre-Chorus], [Chorus], [Bridge],
[Outro]), a memorable hook, a chorus that repeats word for word, matching line lengths between verses,
a rhyme scheme, and a key, tempo and chord progression. The lyrics can then be sung by ORACLE's song
engine with one click.
"""
from __future__ import annotations

import json
import re

from .core import Answer

_FORMS = (r"poem|poetry|story|short story|flash fiction|tale|fable|fairy ?tale|parable|myth|novel|chapter|"
          r"screenplay|script|scene|monologue|dialogue|play|sketch comedy|essay|op-?ed|article|blog post|"
          r"speech|toast|eulogy|vows|letter|limerick|haiku|sonnet|villanelle|ode|elegy|ballad poem|free verse|"
          r"fan ?fiction|bedtime story|short fiction|prose poem|backstory|lore|worldbuilding")
_WRITE = re.compile(rf"\b(write|draft|compose|create|pen|craft|tell)\b.{{0,50}}\b({_FORMS})s?\b|^\s*(a\s+)?({_FORMS})\s+(about|for|on)\b",
                    re.I)
_LYRICS = re.compile(r"\b(lyrics?|songwrit\w*|write (me )?(a |some )?song lyrics|song lyrics|verses? and (a )?chorus|"
                     r"rap verse|hook for (a|my) song|write (a|the) chorus)\b", re.I)
_NOT = re.compile(r"\b(python|javascript|code|function|html|css|sql|api|regex|cover letter|resume|cv|email to)\b", re.I)


def wants_writing(q: str) -> bool:
    return bool(_WRITE.search(q)) and not _NOT.search(q) and not wants_lyrics(q)


def wants_lyrics(q: str) -> bool:
    return bool(_LYRICS.search(q)) and not _NOT.search(q)


def _json(raw, default):
    m = re.search(r"(\{.*\}|\[.*\])", raw or "", re.S)
    try:
        return json.loads(m.group(1)) if m else default
    except Exception:
        return default


# ---------------------------------------------------------------- mechanical checks

def syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))


def line_syllables(line: str) -> int:
    return sum(syllables(w) for w in re.findall(r"[A-Za-z']+", line))


def _rhyme_key(line: str) -> str:
    words = re.findall(r"[a-z']+", line.lower())
    if not words:
        return ""
    w = words[-1].strip("'")
    m = re.search(r"[aeiouy]+[^aeiouy]*$", w)
    return m.group(0) if m else w[-2:]


def form_checks(form: str, text: str) -> list:
    """Problems with the form's rules that can be counted."""
    body = [l for l in re.sub(r"(?m)^#.*$|^\*\*.*\*\*$", "", text).splitlines() if l.strip()]
    f = (form or "").lower()
    issues = []
    if "haiku" in f:
        stanza = body[:3]
        counts = [line_syllables(l) for l in stanza]
        if len(stanza) != 3 or counts != [5, 7, 5]:
            issues.append(f"a haiku needs three lines of 5, 7 and 5 syllables; these have {counts}")
    elif "sonnet" in f:
        if len(body) != 14:
            issues.append(f"a sonnet has 14 lines; this has {len(body)}")
        off = [i + 1 for i, l in enumerate(body[:14]) if not 9 <= line_syllables(l) <= 11]
        if len(off) > 3:
            issues.append(f"sonnet lines should be about 10 syllables (iambic pentameter); lines {off} aren't")
    elif "limerick" in f:
        if len(body) != 5:
            issues.append(f"a limerick has 5 lines; this has {len(body)}")
        else:
            k = [_rhyme_key(l) for l in body]
            if not (k[0] == k[1] == k[4] and k[2] == k[3]):
                issues.append("a limerick rhymes AABBA; check the line endings")
    elif "villanelle" in f and len(body) != 19:
        issues.append(f"a villanelle has 19 lines; this has {len(body)}")
    return issues


CLICHES = ["heart of gold", "tears like rain", "in the blink of an eye", "dancing in the rain", "time stood still",
           "broken heart", "fire in my soul", "against all odds", "little did they know", "a chill ran down",
           "only time will tell", "at the end of the day", "dark and stormy night", "set my soul on fire",
           "never let you go", "you complete me", "light at the end of the tunnel", "ever since that day"]


def cliche_hits(text: str) -> list:
    t = text.lower()
    return [c for c in CLICHES if c in t]


# ---------------------------------------------------------------- creative writing

BRIEF_SYSTEM = """You are an editor briefing a writer. From the request (and the conversation), decide the brief.
Infer sensible choices the user didn't specify. Reply with JSON only:
{"form": "short story|poem|haiku|sonnet|limerick|screenplay scene|essay|speech|letter|…", "genre": "...",
 "audience": "...", "tone": "...", "pov": "...", "length_words": number, "title": "...",
 "constraints": ["everything the user asked for, verbatim where possible"], "assumptions": ["choices you made"]}"""

WRITER_SYSTEM = """You are an accomplished writer with a distinctive, controlled voice. Write the piece described by
the brief. Craft rules: concrete, specific sensory detail over abstraction; show through action, image and dialogue
rather than explaining feelings; every line earns its place; a striking opening and an ending that resonates;
varied sentence rhythm; no clichés or stock phrases; honour the form exactly (line counts, meter, rhyme, screenplay
format). Output only the piece, starting with its title as a Markdown heading (# Title)."""

CRITIC_SYSTEM = """You are a demanding editor. Critique the draft against the brief and the craft: vividness and
specificity, voice, structure and pacing, emotional truth, originality (flag clichés and predictable turns), the
opening and the ending, form rules, and whether every user requirement is met. Reply with JSON only:
{"verdict": "excellent|good|needs work", "issues": ["specific, actionable notes, quoting the lines concerned"]}"""


class WritingSolver:
    def __init__(self, llm, model=None, history=None, effort="think", on_token=None, on_status=None,
                 adult=False, fallback=None):
        from . import effort as eff
        self.llm, self.model = llm, model or getattr(llm, "model", None)
        self.history = list(history or [])
        self.level = eff.level(effort)
        self.on_token, self.say = on_token, (on_status or (lambda m: None))
        self.adult = adult  # the Adult content switch is on: explicit writing is allowed
        self.fallback = fallback  # () -> the uncensored model's name, for retrying a refused piece

    def _call(self, prompt, system, temperature=0.7, stream=False, context=True):
        if self.adult:
            from .adult import WRITING_NOTE
            system = system + "\n\n" + WRITING_NOTE
        msgs = (self.history if context else []) + [{"role": "user", "content": prompt}]
        if hasattr(self.llm, "chat"):
            return self.llm.chat(msgs, system=system, temperature=temperature,
                                 on_token=self.on_token if stream else None, model=self.model)
        return self.llm.generate("\n\n".join(m["content"] for m in msgs), system=system, model=self.model,
                                 temperature=temperature, on_token=self.on_token if stream else None)

    def solve(self, q: str) -> Answer:
        a = self._solve(q)
        if not self.adult:
            return a
        from . import adult
        if adult.story_refused(a.answer) and self.fallback:
            first = self.model
            self.say("the model declined; writing it again with the uncensored writing model")
            try:
                m = self.fallback()
            except Exception as e:
                m = None
                a.reasoning.append(f"Couldn't get the uncensored writing model: {str(e)[:200]}")
            if m and m != first:
                self.model = m
                a = self._solve(q)
                a.reasoning.insert(0, f"{first} declined, so this was written by {m}.")
        bad = adult.story_problem(a.answer)
        if bad:
            return Answer(f"ORACLE won't show this piece: a passage mixed sexual content with someone who may be under "
                          f"18 (it read \"{bad}\"). Ask again with clearly adult characters.", f"writing:{self.model}",
                          0.0, ["The draft was withheld by the under-18 check."])
        if adult.story_refused(a.answer):
            a.reasoning.append("The writing model declined. Download the uncensored writing model in Settings → "
                               "Adult content, then ask again.")
        return a

    def _solve(self, q: str) -> Answer:
        self.say("writing: setting the brief")
        brief = _json(self._call(f"Request: {q}", BRIEF_SYSTEM, 0.3), {})
        form = str(brief.get("form") or "piece")
        trace = ["Brief: " + "; ".join(f"{k}: {v}" for k, v in brief.items() if k != "assumptions" and v)]
        if brief.get("assumptions"):
            trace.append("Assumed: " + "; ".join(map(str, brief["assumptions"])))
        short = re.search(r"haiku|limerick|toast|epigram", form, re.I) or (brief.get("length_words") or 400) < 120
        plan = ""
        if self.level != "instant" and not short:
            self.say("writing: planning the structure")
            plan = self._call(f"Request: {q}\nBrief: {json.dumps(brief)}\n\nPlan the piece: a beat sheet or outline "
                              "(or stanza plan for poems), with the opening image, the turn, and the ending. Concise.",
                              WRITER_SYSTEM, 0.6)
            trace.append("Plan:\n" + plan.strip()[:2000])
        passes = {"instant": 0, "think": 1, "deep": 2}[self.level]
        self.say(f"writing: drafting the {form}")
        draft = self._call(f"Request: {q}\nBrief: {json.dumps(brief)}" + (f"\nPlan:\n{plan}" if plan else "") +
                           "\n\nWrite it now.", WRITER_SYSTEM, 0.85, stream=passes == 0)
        for i in range(passes):
            self.say(f"writing: editor's critique {i + 1}")
            mech = form_checks(form, draft) + [f"cliché: “{c}”" for c in cliche_hits(draft)]
            crit = _json(self._call(f"Brief: {json.dumps(brief)}\n\nDraft:\n{draft}" +
                                    (f"\n\nMeasured problems: {mech}" if mech else ""), CRITIC_SYSTEM, 0.2, context=False),
                         {})
            issues = list(crit.get("issues") or []) + mech
            trace.append(f"Critique {i + 1} ({crit.get('verdict', '?')}):\n" + "\n".join(f"- {x}" for x in issues[:12]))
            if crit.get("verdict") == "excellent" and not mech:
                if i == passes - 1 and self.on_token:
                    self.on_token(draft)
                break
            self.say(f"writing: revision {i + 1}")
            draft = self._call(f"Brief: {json.dumps(brief)}\n\nDraft:\n{draft}\n\nEditor's notes:\n" +
                               "\n".join(f"- {x}" for x in issues) + "\n\nRevise the piece addressing every note while "
                               "keeping what works. Output only the revised piece with its title.", WRITER_SYSTEM, 0.7,
                               stream=i == passes - 1, context=False)
        left = form_checks(form, draft)
        if left:
            trace.append("Form check: " + "; ".join(left))
        words = len(re.findall(r"\w+", draft))
        trace.append(f"{words} words.")
        return Answer(draft.strip(), f"writing:{self.model}", 0.8, trace, format="markdown",
                      meta={"kind": "likely", "writing": {"form": form, "title": brief.get("title", ""), "words": words}})


# ---------------------------------------------------------------- songwriting

SONG_BRIEF = """You are a hit songwriter starting a session. From the request, decide: Reply with JSON only:
{"title": "...", "genre": "...", "mood": "...", "theme": "what the song is really about, in one sentence",
 "perspective": "who is singing to whom", "hook": "the central lyrical hook / title line", "key": "e.g. A minor",
 "bpm": number, "structure": ["Verse 1", "Pre-Chorus", "Chorus", "Verse 2", "Pre-Chorus", "Chorus", "Bridge", "Chorus", "Outro"],
 "rhyme": "e.g. ABAB verses, AABB chorus", "assumptions": ["..."]}"""

LYRICIST = """You are a professional lyricist. Write singable lyrics:
- Section labels on their own lines in square brackets: [Verse 1], [Pre-Chorus], [Chorus], [Verse 2], [Bridge], [Outro].
- The chorus carries the hook (usually the title) and repeats WORD FOR WORD each time.
- Verses tell the story with concrete images and specific details (names, places, objects); each verse moves forward.
- Matching lines across verses have similar syllable counts so they fit the same melody; keep lines short enough to sing.
- Follow the rhyme scheme; prefer fresh and slant rhymes over obvious ones; no clichés.
- The bridge shifts perspective or reveals something new.
After the lyrics add:
## Chords
Key, tempo (BPM) and a chord progression for each section type (e.g. Verse: Am – F – C – G).
Output the title first as a Markdown heading (# Title)."""


def lyric_checks(text: str) -> list:
    sections, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"^\s*\[([^\]]+)\]\s*$", line)
        if m:
            cur = m.group(1).strip()
            sections.setdefault(cur, [])
            continue
        if cur and line.strip() and not line.startswith("#"):
            sections[cur].append(line.strip())
    issues = []
    chorus = [v for k, v in sections.items() if k.lower().startswith("chorus")]
    if not chorus:
        issues.append("there is no [Chorus] section")
    verses = [v for k, v in sections.items() if k.lower().startswith("verse")]
    if len(verses) >= 2:
        a, b = verses[0], verses[1]
        for i, (x, y) in enumerate(zip(a, b), 1):
            sx, sy = line_syllables(x), line_syllables(y)
            if abs(sx - sy) > 3:
                issues.append(f"verse line {i}: {sx} vs {sy} syllables — too different to share a melody")
    long_lines = [l for v in sections.values() for l in v if line_syllables(l) > 16]
    if long_lines:
        issues.append(f"{len(long_lines)} line(s) are too long to sing comfortably, e.g. “{long_lines[0][:60]}”")
    issues += [f"cliché: “{c}”" for c in cliche_hits(text)]
    return issues


_SECTION = re.compile(
    r"^\s*(?:\*\*|__|#{1,4}\s*)?[\[(]?\s*(intro|verse|pre[- ]?chorus|chorus|post[- ]?chorus|hook|refrain|bridge|"
    r"breakdown|interlude|instrumental|solo|drop|rap|outro|coda|tag)\b\s*(\d+|[ivx]+)?\s*"
    r"(?:\(([^)]*)\))?\s*(x\s*\d+|\d+\s*x)?\s*[\])]?\s*:?\s*(?:\*\*|__)?\s*(x\s*\d+|\d+\s*x)?\s*$", re.I)
_CHORD = r"[A-G][#b]?(?:maj|min|m|dim|aug|sus|add)?\d*(?:/[A-G][#b]?)?"
_CHORD_LINE = re.compile(rf"^\s*(?:{_CHORD}[\s|/\-–—]*)+$")
_ACE = {"intro": "[intro]", "verse": "[verse]", "pre": "[pre-chorus]", "chorus": "[chorus]", "post": "[chorus]",
        "hook": "[chorus]", "refrain": "[chorus]", "bridge": "[bridge]", "breakdown": "[bridge]",
        "interlude": "[inst]", "instrumental": "[inst]", "solo": "[inst]", "drop": "[inst]", "rap": "[verse]",
        "outro": "[outro]", "coda": "[outro]", "tag": "[outro]"}


def song_sections(text: str) -> list:
    """Read lyrics written any common way ([Verse 1], Verse 1:, **Chorus**, (Chorus x2), ## Bridge) into
    [(kind, lines)]. Chord lines, inline [Am] chords, the title and the chords appendix are dropped; a chorus
    marked but left empty ("Chorus", "(Chorus x2)") repeats the first chorus's words."""
    out, cur, first, chords = [], None, {}, False
    for raw in (text or "").splitlines():
        line = raw.rstrip()
        m = _SECTION.match(line)
        if re.match(r"(?i)^\s*(#{1,4}\s*|\*\*)?(chords?|chord chart|chord progressions?)\b", line):
            chords = True  # a chords appendix, before or after the lyrics: skip it up to the next section
            continue
        if chords and not (m or re.match(r"^\s*#", line)):
            continue
        chords = False
        if m:
            word = m.group(1).lower().replace(" ", "-")
            kind = _ACE["pre" if word.startswith("pre") else "post" if word.startswith("post") else word]
            reps = int(re.sub(r"\D", "", m.group(4) or m.group(5) or "1") or 1)
            cur = [kind, [], max(1, min(reps, 3))]
            out.append(cur)
            continue
        if re.match(r"^\s*#", line) or _CHORD_LINE.match(line) and line.strip():
            continue  # title / headings / chord-only lines
        line = re.sub(rf"\[{_CHORD}\]", "", line).strip()  # inline chords: [Am]walking down
        line = re.sub(r"^\*\*(.+)\*\*$|^_(.+)_$", lambda x: x.group(1) or x.group(2), line).strip()
        if not line:
            if cur and cur[1] and cur[1][-1] != "":
                cur[1].append("")
            continue
        if cur is None:
            cur = ["[verse]", [], 1]
            out.append(cur)
        cur[1].append(line)
    sections = []
    for kind, lines, reps in out:
        while lines and lines[-1] == "":
            lines.pop()
        if kind == "[chorus]":
            if lines:
                first.setdefault("c", lines)
            lines = lines or first.get("c", [])
        if not lines and kind not in ("[inst]", "[intro]", "[outro]"):
            continue
        for _ in range(reps):
            sections.append((kind, list(lines)))
    if len(sections) == 1 and sections[0][0] == "[verse]":  # no labels at all: stanzas, repeated ones are the chorus
        stanzas, cur = [], []
        for ln in sections[0][1] + [""]:
            if ln:
                cur.append(ln)
            elif cur:
                stanzas.append(cur); cur = []
        seen = {}
        for st in stanzas:
            seen[tuple(st)] = seen.get(tuple(st), 0) + 1
        sections = [("[chorus]" if seen[tuple(st)] > 1 else "[verse]", st) for st in stanzas]
    return sections


def looks_like_lyrics(text: str) -> bool:
    secs = song_sections(text)
    return len(secs) >= 2 and sum(len([x for x in l if x]) for _, l in secs) >= 8 and \
        any(k in ("[chorus]", "[verse]") for k, _ in secs)


def singable(text: str) -> str:
    """The lyrics in the song engine's format: [verse]/[chorus]/... blocks, choruses written out every time."""
    return "\n\n".join(f"{k}\n" + "\n".join(l) for k, l in song_sections(text)).strip()


def sung_seconds(lyrics: str, bpm: float = 100) -> float:
    """How long these lyrics take to sing: about two bars a line, plus intro, outro and space between sections."""
    secs = song_sections(lyrics)
    lines = sum(len([x for x in l if x]) for _, l in secs)
    bar = 4 * 60.0 / max(60.0, min(float(bpm or 100), 180.0))
    inst = sum(1 for k, _ in secs if k == "[inst]")
    return round(lines * 2 * bar + (8 + 8 + 2 * max(0, len(secs) - 1) + 8 * inst) * bar)


class LyricsSolver(WritingSolver):
    def _solve(self, q: str) -> Answer:
        self.say("songwriting: shaping the idea")
        b = _json(self._call(f"Request: {q}", SONG_BRIEF, 0.5), {})
        trace = ["Song brief: " + "; ".join(f"{k}: {v}" for k, v in b.items() if k != "assumptions" and v)]
        if b.get("assumptions"):
            trace.append("Assumed: " + "; ".join(map(str, b["assumptions"])))
        passes = {"instant": 0, "think": 1, "deep": 2}[self.level]
        self.say("songwriting: writing the lyrics")
        lyr = self._call(f"Request: {q}\nSong brief: {json.dumps(b)}\n\nWrite the song.", LYRICIST, 0.85,
                         stream=passes == 0)
        for i in range(passes):
            mech = lyric_checks(lyr)
            self.say(f"songwriting: critique {i + 1}")
            crit = _json(self._call(f"Brief: {json.dumps(b)}\n\nLyrics:\n{lyr}" + (f"\n\nMeasured problems: {mech}" if mech
                                                                                 else "") +
                                    '\n\nCritique as a top songwriter: hook strength, imagery, story, rhyme quality, '
                                    'singability, chorus impact. Reply JSON: {"verdict": "excellent|good|needs work", '
                                    '"issues": ["..."]}', CRITIC_SYSTEM, 0.2, context=False), {})
            issues = list(crit.get("issues") or []) + mech
            trace.append(f"Critique {i + 1} ({crit.get('verdict', '?')}):\n" + "\n".join(f"- {x}" for x in issues[:12]))
            if crit.get("verdict") == "excellent" and not mech:
                if i == passes - 1 and self.on_token:
                    self.on_token(lyr)
                break
            self.say(f"songwriting: rewrite {i + 1}")
            lyr = self._call(f"Brief: {json.dumps(b)}\n\nLyrics:\n{lyr}\n\nNotes:\n" + "\n".join(f"- {x}" for x in issues) +
                             "\n\nRewrite the song addressing every note, keeping the best lines. Same format, chords "
                             "included.", LYRICIST, 0.7, stream=i == passes - 1, context=False)
        tags = ", ".join(str(x) for x in (b.get("genre"), b.get("mood"), f"{b['bpm']} bpm" if b.get("bpm") else None,
                                          b.get("key")) if x)
        title = str(b.get("title") or (re.search(r"^#\s*(.+)$", lyr, re.M) or [None, "Untitled"])[1])[:80]
        return Answer(lyr.strip(), f"songwriting:{self.model}", 0.8, trace, format="markdown",
                      meta={"kind": "likely", "song": {"title": title, "tags": tags, "lyrics": singable(lyr)}})
