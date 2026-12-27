"""The prompt writer: a few words in, a finished prompt out, shaped for where it will be used.

"super car, neon lights, wet pavement" becomes a full picture prompt (and negative) written for the image model you
use; "why does my sourdough collapse" becomes a structured prompt that gets a language model to really work the
problem; "a todo app in react" becomes a build brief a coding model can follow. Works without a language model too
(a plainer template), so it never just fails.
"""
from __future__ import annotations

import json
import re

TARGETS = ("image", "video", "song", "code", "chat")
LABELS = {"image": "picture", "video": "video", "song": "song", "code": "coding", "chat": "language-model"}

_PREFIX = re.compile(r"^\s*(image|picture|photo|art|video|clip|song|music|lyrics|code|coding|program|chat|text|"
                     r"llm|gpt|problem|question|writing)\s*[:\-–]\s*", re.I)
_PREFIX_TARGET = {"image": "image", "picture": "image", "photo": "image", "art": "image", "video": "video",
                  "clip": "video", "song": "song", "music": "song", "lyrics": "song", "code": "code", "coding": "code",
                  "program": "code", "chat": "chat", "text": "chat", "llm": "chat", "gpt": "chat", "problem": "chat",
                  "question": "chat", "writing": "chat"}
_CODE = re.compile(r"\b(code|coding|program|script|function|class|app|application|website|web ?site|web ?app|api|"
                   r"endpoint|bug|debug|refactor|python|javascript|typescript|java|c\+\+|c#|rust|golang|go\b|sql|html|"
                   r"css|react|vue|svelte|node|django|flask|unity|godot|unreal|regex|cli|database|backend|frontend|"
                   r"compile|deploy|docker|plugin|extension|bot|mod)\b", re.I)
_SONG = re.compile(r"\b(song|lyrics|music|track|beat|melody|chorus|verse|anthem|ballad|rap|hip[- ]?hop|edm|"
                   r"synthwave|lo-?fi|country|metal|punk|jazz|blues|orchestral|soundtrack|instrumental)\b", re.I)
_VIDEO = re.compile(r"\b(video|clip|animation|animated|animate|footage|scene moving|cinematic shot|timelapse|"
                    r"time-lapse|drone shot|b-roll|trailer|loop(?:ing)?)\b", re.I)
_IMAGE = re.compile(r"\b(image|picture|photo|photograph|painting|illustration|drawing|art|artwork|poster|wallpaper|"
                    r"portrait|render|logo|icon|tattoo|sticker|concept art|anime|manga|comic|3d|pixel art|"
                    r"watercolor|oil painting|digital art|realistic|photorealistic|cyberpunk|fantasy|landscape|"
                    r"scenery|sunset|neon|lighting|cinematic)\b", re.I)
_ASK = re.compile(r"^\s*(how|why|what|which|when|where|who|should|can|could|would|is|are|do|does|help|explain|"
                  r"plan|figure|solve|write|draft|compare|analy[sz]e|summari[sz]e|teach|give|make me a plan)\b|\?\s*$",
                  re.I)


def target_of(text: str) -> tuple[str, str]:
    """(target, the request without any 'image:' style prefix)."""
    t = (text or "").strip()
    m = _PREFIX.match(t)
    if m:
        return _PREFIX_TARGET[m.group(1).lower()], t[m.end():].strip()
    if _CODE.search(t):
        return "code", t
    if _SONG.search(t) and not _IMAGE.search(t):
        return "song", t
    if _VIDEO.search(t):
        return "video", t
    if _IMAGE.search(t):
        return "image", t
    if _ASK.search(t):
        return "chat", t
    words = len(t.split())
    if "," in t or words <= 6:  # "super car, neon lights, wet pavement": a scene
        return "image", t
    return "chat", t


# ------------------------------------------------------------------------ what each kind of prompt needs

_IMAGE_PROSE = """You are a world-class prompt writer for image models and an art director. The user gives a few
words; you turn them into the prompt for a stunning, wall-worthy image. Keep EVERYTHING the user asked for and build
around it: the subject in specific detail, the action or pose, the setting and background, composition and camera
(shot type, angle, lens, depth of field), lighting (direction, quality, colour, time of day, reflections), colour
palette and grading, atmosphere and mood, medium and style, and fine detail/texture cues. Choose bold, coherent
creative details where the user left gaps; make it the most striking version of their idea, not a generic one.
{model}"""

_IMAGE_TAGS = """You are a world-class prompt writer for anime-style SDXL models (Pony / Illustrious / NoobAI) that
understand Danbooru tags. Turn the user's few words into a striking, wall-worthy image as ONE comma-separated tag list,
most important first: subject count (1girl, solo, no humans…), appearance, clothing, pose and expression, setting,
lighting, composition and camera, art style. Real Danbooru spellings, lowercase, spaces not underscores. Keep everything
the user asked for; fill gaps with bold, coherent choices. Do not add quality tags (score_9, masterpiece…): they are
added automatically. Under 60 tags."""

_IMAGE_OUT = """Also write a negative prompt (things to keep out: defects, unwanted elements for THIS picture), pick
the best shape, and write two alternate takes: the same idea with a clearly different mood, composition or style.
Reply with JSON only:
{"title": "3-6 word name", "prompt": "...", "negative": "...", "shape": "square|portrait|landscape|wide",
 "alternates": ["...", "..."], "notes": "one short line on the creative choices you made"}"""

_MODEL_NOTE = {
    "prose": "Write one dense paragraph of comma-separated descriptive phrases, 60-110 words, the most important first.",
    "natural": "This model reads natural language well: write 2-4 vivid flowing sentences (80-150 words), concrete "
               "and visual. Spell out any text that should appear in the image in quotes.",
}

_VIDEO_P = """You are a world-class prompt writer for text-to-video models and a film director. Turn the user's few
words into a prompt for a short (4-10 second) shot: the subject and what it does (clear motion from start to end),
the setting, camera move (dolly, orbit, crane, handheld, static…) and lens, lighting and atmosphere, pace, colour
grade and style. One continuous shot; concrete, visible motion; no cuts. 60-120 words.
Reply with JSON only:
{"title": "3-6 word name", "prompt": "...", "negative": "things to avoid", "shape": "landscape|portrait|square",
 "alternates": ["...", "..."], "notes": "one short line on the choices you made"}"""

_SONG_P = """You are a hit songwriter and producer writing the prompt for an AI song engine. Turn the user's few words
into: style tags (genre, sub-genre, era, tempo in BPM, key/mood, lead vocal type, key instruments, production
character) and complete original lyrics with section markers ([Verse 1], [Chorus], [Verse 2], [Bridge], [Outro]) that
fit the style: strong hook, vivid specific images, natural rhyme and rhythm. Never copy existing lyrics.
Reply with JSON only:
{"title": "song title", "prompt": "comma-separated style tags", "lyrics": "the lyrics with section markers",
 "alternates": ["another style-tag take", "a third"], "notes": "one short line on the direction"}"""

_CHAT = """You are a world-class prompt engineer. The user gives a rough request; you write the prompt they should
give a capable AI model to get an excellent result. Work out what they are really after, then write the prompt with
these parts as markdown headings, each short and specific to THIS request (leave out a part only if it truly doesn't
apply):
## Role: the expert the model should be
## Context: what's known; put anything only the user can supply in [square-bracket placeholders]
## Task: exactly what to do, broken into steps where that helps
## Constraints: scope, assumptions to state, what to avoid
## Approach: how to reason (consider alternatives, check edge cases, verify before answering)
## Output: the exact shape of the answer (sections, length, tables, code, a final recommendation)
## Quality bar: how the model should check its own answer before replying
Write it in second person to the model ("You are…"). Make it complete enough to paste as-is.
Reply with JSON only:
{"title": "3-6 word name", "prompt": "the full prompt (markdown)", "questions": ["up to 4 short questions whose
answers would make the prompt sharper"], "notes": "one short line on what you emphasised"}"""

_CODE_P = """You are a principal engineer and world-class prompt engineer. The user gives a rough coding request; you
write the brief they should give an AI coding model to build it right the first time. Markdown headings, each short and
specific to THIS request:
## Role: the engineer the model should be (stack expertise)
## Goal: what to build or fix, and why
## Stack and environment: language, framework, versions, platform; [placeholders] for what only the user knows
## Requirements: numbered, concrete, testable features and behaviour
## Design: structure, files/modules, data model, key interfaces
## Edge cases and errors: inputs, failures, security, performance
## Don't: things to avoid (new dependencies without need, placeholder code, breaking existing behaviour…)
## Deliverables: complete runnable code, file by file, plus how to run it and tests that prove it works
## Done when: acceptance criteria to check before finishing
Write it in second person to the model. Make it complete enough to paste as-is.
Reply with JSON only:
{"title": "3-6 word name", "prompt": "the full brief (markdown)", "questions": ["up to 4 short questions whose
answers would make the brief sharper"], "notes": "one short line on what you emphasised"}"""

_SAFE = ("Adult content is OFF in ORACLE's settings: keep the prompt safe for work; if the request is sexual, write a "
         "tasteful, clothed version and put nsfw, nudity in the negative prompt.")


def _image_model():
    """(prompt style, model name) for the user's default picture model."""
    try:
        from . import imagemodels
        m = imagemodels.get(None)
        preset = imagemodels.PRESETS.get(m.get("preset"), {})
        arch = m.get("arch", "sdxl")
        style = "tags" if preset.get("style") == "tags" else "natural" if arch in ("flux", "qwen", "zimage") else "prose"
        return style, m.get("name", "")
    except Exception:
        return "prose", ""


def system_for(target: str, style: str = "prose") -> str:
    from . import adult
    if target == "image":
        s = (_IMAGE_TAGS if style == "tags" else _IMAGE_PROSE.format(model=_MODEL_NOTE[style])) + "\n\n" + _IMAGE_OUT
    else:
        s = {"video": _VIDEO_P, "song": _SONG_P, "code": _CODE_P}.get(target, _CHAT)
    if target in ("image", "video"):
        s += "\n\n" + (adult.PROMPT_NOTE if adult.enabled() else _SAFE)
    else:
        s += ("\n\nIf the request is for adult fiction or other mature themes, write the prompt for it plainly, without "
              "moralising or softening; every character in anything sexual is an adult.")
    return s


# ------------------------------------------------------------------------ writing

def _fallback(target: str, text: str, style: str) -> dict:
    """No language model: a sound template around the user's words."""
    if target == "image":
        extra = ("detailed, dramatic lighting, rich colour" if style == "tags" else
                 "highly detailed, striking composition, dramatic cinematic lighting, rich vibrant colour, sharp "
                 "focus, depth of field, atmospheric, professional photography, 8k")
        return {"prompt": f"{text}, {extra}", "negative": "blurry, low quality, deformed, watermark, text",
                "shape": "landscape", "alternates": [], "notes": "written from a template (no language model running)"}
    if target in ("video", "song"):
        return {"prompt": text, "negative": "", "alternates": [], "notes": "no language model running"}
    head = "an expert software engineer" if target == "code" else "an expert in this subject"
    body = (f"## Role\nYou are {head}.\n\n## Task\n{text}\n\n## Context\n[what you already know or have tried]\n\n"
            "## Constraints\n[limits: time, budget, tools, versions]\n\n## Approach\nThink it through step by step, "
            "consider alternatives, and check your answer before replying.\n\n## Output\n"
            + ("Complete, runnable code file by file, how to run it, and tests." if target == "code" else
               "A clear answer first, then the reasoning, then concrete next steps."))
    return {"prompt": body, "alternates": [], "questions": [], "notes": "written from a template (no language model running)"}


def _parse(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return {}
    try:
        data = json.loads(m.group(0))
    except Exception:
        try:  # models sometimes put raw newlines inside strings
            data = json.loads(re.sub(r"(?<!\\)\n", r"\\n", m.group(0)))
        except Exception:
            return {}
    return data if isinstance(data, dict) else {}


def write(text: str, llm=None, target: str | None = None, on_status=None) -> dict:
    """{'target', 'title', 'prompt', 'negative', 'shape', 'lyrics', 'alternates', 'questions', 'notes', 'model'}"""
    from . import adult
    say = on_status or (lambda m: None)
    guess, text = target_of(text)
    target = target if target in TARGETS else guess
    if not text:
        raise ValueError("Tell me what the prompt is for, e.g. /prompt super car, neon lights, wet pavement")
    if target in ("image", "video"):
        adult.check(text)  # same rule as painting: nothing sexual or adult-mode involving anyone under 18
    style, model = _image_model() if target == "image" else ("prose", "")
    context = ""
    if target in ("image", "video"):
        try:  # a collection the request names: a person's likeness, a subject's look (same rules as painting)
            from . import imagemodels, vaults
            col = vaults.for_picture(text, imagemodels.get(None))
            if col["blocked"]:
                raise adult.Refused("ORACLE won't write that: it doesn't put a real person from your collections "
                                    "into nude or sexual pictures. Leave their name out to use a made-up person.")
            context = col["notes"]
        except adult.Refused:
            raise
        except Exception:
            pass
    out = {"target": target, "title": "", "prompt": "", "negative": "", "shape": "", "lyrics": "", "alternates": [],
           "questions": [], "notes": "", "model": model, "style": style}
    if llm is None or not getattr(llm, "available", lambda: False)():
        out.update(_fallback(target, text, style))
    else:
        say(f"writing the {LABELS[target]} prompt" + (f" for {model}" if model else ""))
        ask = f"The user's request: {text}" + (f"\n\nWhat ORACLE knows about what they named:\n{context}" if context else "")
        data = {}
        for temp in (0.7, 0.4):  # one retry if the reply wasn't usable JSON
            data = _parse(llm.generate(ask, system=system_for(target, style), temperature=temp))
            if isinstance(data.get("prompt"), str) and len(data["prompt"].strip()) > 3:
                break
        if not (isinstance(data.get("prompt"), str) and len(data["prompt"].strip()) > 3):
            out.update(_fallback(target, text, style))
        else:
            from .solvers import refused
            if refused(data["prompt"]):
                raise adult.Refused("The language model declined to write that prompt.")
            for k in ("title", "prompt", "negative", "lyrics", "notes"):
                if isinstance(data.get(k), str):
                    out[k] = data[k].strip()
            if data.get("shape") in ("square", "portrait", "landscape", "wide"):
                out["shape"] = data["shape"]
            for k in ("alternates", "questions"):
                if isinstance(data.get(k), list):
                    out[k] = [str(x).strip() for x in data[k] if str(x).strip()][:4]
    if target in ("image", "video"):
        for p in [out["prompt"]] + out["alternates"]:
            adult.check(p)
        out["negative"] = adult.negative(out["negative"])
    return out


def as_markdown(r: dict) -> str:
    """The chat answer: the prompt in copyable blocks, then the extras."""
    t = r["target"]
    head = {"image": "Picture prompt", "video": "Video prompt", "song": "Song prompt", "code": "Coding brief",
            "chat": "Prompt"}[t]
    lines = [f"**{head}{': ' + r['title'] if r.get('title') else ''}**"
             + (f" · written for {r['model']}" if r.get("model") else ""), ""]
    fence = "````" if "```" in r["prompt"] else "```"
    lines += [fence, r["prompt"], fence]
    if r.get("negative"):
        lines += ["", "**Negative prompt**", "", "```", r["negative"], "```"]
    if r.get("lyrics"):
        lines += ["", "**Lyrics**", "", "```", r["lyrics"], "```"]
    for i, a in enumerate(r.get("alternates") or [], 1):
        lines += ["", f"**Alternate take {i}**", "", "```", a, "```"]
    if r.get("questions"):
        lines += ["", "**Answer these to sharpen it** (reply with the answers and I'll rewrite it):", ""]
        lines += [f"- {q}" for q in r["questions"]]
    if r.get("notes"):
        lines += ["", f"_{r['notes']}_"]
    return "\n".join(lines)
