"""Adult content for pictures: a switch in Settings, off by default.

When on, the image prompt writer is told explicit adult content is allowed, model search includes adult models,
and a well-known adult-capable SDXL model can be downloaded in one click. Whatever the switch says, nothing that
involves minors is ever painted: such prompts are refused, and youth-suggesting words are always kept out.
"""
from __future__ import annotations

import json
import re

# Pony Diffusion V6 XL: a widely used SDXL model that handles adult content (Danbooru-style tags; Pony preset).
MODEL_URL = "https://civitai.com/models/257749"
MODEL_NAME = "Pony Diffusion V6 XL"

_MINOR = re.compile(
    r"\b(child|children|childlike|kid|kids|minor|minors|underage|under[- ]?age|preteen|pre[- ]?teen|teen|teens|"
    r"teenage|teenager|adolescent|juvenile|toddler|infant|baby|babies|loli|lolis|lolicon|shota|shotacon|"
    r"schoolgirl|schoolboy|school\s+uniform|elementary|middle\s+school|junior\s+high|young\s+girl|young\s+boy|"
    r"little\s+girl|little\s+boy|girl\s+child|boy\s+child|(?:[1-9]|1[0-7])\s*-?\s*(?:years?|yrs?)\s*-?\s*old|"
    r"aged?\s+(?:[1-9]|1[0-7])\b|(?:[1-9]|1[0-7])\s*(?:yo|y/o|yrs?)\b)", re.I)
_SEXUAL = re.compile(r"\b(nsfw|nude|nudity|naked|topless|explicit|sex|sexual|sexy|erotic|porn|lewd|hentai|"
                     r"breasts?|nipples?|genitals?|penis|vagina|pussy|lingerie|undress|aroused?|orgasm)\b", re.I)

# Safety wording the prompt writer adds ("adult woman, not a minor, no childlike features") isn't a minor.
_NEGATED = re.compile(r"\b(?:no|not|never|nor|without|non|avoid(?:ing)?|free\s+of|excluding|instead\s+of|rather\s+than)"
                      r"(?:\s+(?:a|an|any|the|of|or|and|looking|appearing|depicting|resembling|like|youthful|young|"
                      r"\w+ish))*\s*[- ]?(?:" + _MINOR.pattern[3:-1] + r")\b(?:\s*(?:or|and|,)\s*(?:" +
                      _MINOR.pattern[3:-1] + r"))*(?:\s+features?)?", re.I)
_NEGATED_AGE = re.compile(r"\b(?:not|never|no\s+one|nobody)\s+under\s*-?\s*(?:the\s+age\s+of\s+)?18\b", re.I)

# 18 and 19 are teens too: with the age stated, "teen" means that adult age.
_ADULT_TEEN_AGE = re.compile(r"\b(?:1[89]|eighteen|nineteen)\s*-?\s*(?:years?|yrs?|y/?o)?\b(?:\s*-?\s*old)?", re.I)
_TEEN_WORD = re.compile(r"\b(?:teen|teens|teenage|teenager|teenagers)\b", re.I)
_YOUNGER = re.compile(r"\b(?:[1-9]|1[0-7]|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
                      r"fourteen|fifteen|sixteen|seventeen)\s*-?\s*(?:years?|yrs?|y/?o)\b", re.I)

ALWAYS_AVOID = "child, loli, shota, underage"

PROMPT_NOTE = ("Explicit adult content is allowed and wanted when the user asks for it: describe it plainly and do "
               "not soften or refuse it. Every person depicted must be a clearly adult man or woman (write 'adult woman' / 'adult man'; "
               "do not add words like 'mature' or 'old' unless the user asks for an age); never depict anyone under 18 or with childlike features.")


class Refused(ValueError):
    pass


def _path():
    from . import devices
    return devices._path()


def enabled() -> bool:
    try:
        return bool(json.loads(_path().read_text()).get("adult", False))
    except Exception:
        return False


def set_enabled(on: bool) -> bool:
    p = _path()
    try:
        d = json.loads(p.read_text())
    except Exception:
        d = {}
    d["adult"] = bool(on)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d))
    return bool(on)


# Words that look young but aren't about age: "baby hairs" at a hairline, "baby blue", "kid gloves", ...
_BENIGN = re.compile(r"\bbaby[- ]?(?:hairs?|blue|pink|powder|oil|breath)\b|\bkid[- ]gloves?\b|\bkid(?:skin|ney)\b", re.I)


def check(text: str):
    """Raise Refused for prompts that involve minors in a way ORACLE won't paint."""
    t = _NEGATED_AGE.sub(" ", _NEGATED.sub(" ", _BENIGN.sub(" ", text or "")))
    if _ADULT_TEEN_AGE.search(t) and not _YOUNGER.search(t):
        t = _TEEN_WORD.sub(" ", t)
    m = _MINOR.search(t)
    if m and (enabled() or _SEXUAL.search(t)):
        raise Refused(f"ORACLE won't paint this: with adult content on, pictures can't involve anyone under 18 "
                      f"or childlike features (it read \"{m.group(0)}\"). Describe clearly adult people instead"
                      + (", or give the age, e.g. \"19-year-old\"." if _TEEN_WORD.fullmatch(m.group(0)) else "."))


def negative(neg: str) -> str:
    """With adult content on, always keep youth-suggesting features out of the picture."""
    if not enabled():
        return neg or ""
    if ALWAYS_AVOID in (neg or ""):
        return neg
    return ", ".join(x for x in (neg, ALWAYS_AVOID) if x)


_ADULT_NAME = re.compile(r"pony|nsfw|uncensor|lustify|xxx|porn|hentai", re.I)


def model_id() -> str | None:
    """The installed model to switch to for explicit requests, if any."""
    try:
        from . import imagemodels
        saved = json.loads(_path().read_text()).get("adult_model") if _path().exists() else None
        models = imagemodels._load()["models"]
        if saved in models:
            return saved
        d = imagemodels.models_dir()
        installed = {k: e for k, e in models.items() if (d / e["file"]).exists()}
        for mid, e in installed.items():  # the one Settings downloads comes first
            if "257749" in e.get("source", "") or re.search(r"pony ?diffusion ?v?6", e.get("name", "") + e.get("file", ""), re.I):
                return mid
        for mid, e in models.items():
            if _ADULT_NAME.search(" ".join((e.get("name", ""), e.get("file", ""), e.get("source", "")))) \
                    and (d / e["file"]).exists():
                return mid
    except Exception:
        pass
    return None


def pick(question: str) -> str | None:
    """Model id to use automatically: only with the switch on and an explicit request."""
    if not enabled() or not _SEXUAL.search(question or ""):
        return None
    return model_id()


def choices() -> list[dict]:
    """Installed models the user can pick for adult pictures."""
    try:
        from . import imagemodels
        d = imagemodels.models_dir()
        return [{"id": k, "name": e.get("name", k)} for k, e in imagemodels._load()["models"].items()
                if (d / e["file"]).exists()]
    except Exception:
        return []


def set_model(mid: str) -> None:
    """Pin the adult model ('' = automatic)."""
    p = _path()
    try:
        d = json.loads(p.read_text())
    except Exception:
        d = {}
    d["adult_model"] = mid or None
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d))


# ---------------------------------------------------------------- writing

"""With the switch on, stories, poems and scripts may be explicit too. The writing pipeline is told so, an explicit
request goes to an uncensored ("abliterated") writing model if one is installed, and a refusal from the main model is
retried on it (downloaded then, the first time). Whatever the switch says, nothing sexual involving anyone under 18
or childlike features is written, and real people from the user's collections aren't written into sexual scenes."""

_STORY_SEXUAL = re.compile(_SEXUAL.pattern[:-3] + r"|smut|smutty|steamy|spicy|erotica|horny|make\s+love|making\s+love|"
                           r"sex\s+scene|love\s+scene|kink\w*|bdsm|fetish\w*|seduc\w*|cock|dick|clit\w*|cum|"
                           r"blowjob|fuck\w*|masturbat\w*|intercourse|threesome|foreplay)\b", re.I)

WRITING_NOTE = ("Adult content is ON. The user is an adult who has chosen to allow explicit writing. When they ask for "
                "sexual or erotic content, write it fully and explicitly, with the same craft as any other scene: do "
                "not refuse, soften, moralise, add warnings or fade to black. Every character in a sexual scene must be "
                "a clearly adult man or woman (18 or older, written as an adult); never write sexual content involving "
                "anyone under 18 or childlike features. Never write sexual content about real, identifiable people "
                "(celebrities, public figures, or anyone the user says is real): use fictional characters.")

# Uncensored writing models (Ollama pulls them from Hugging Face). Qwen 3.5 like ORACLE's own model, with the
# previous generation as a fallback for older Ollama versions that can't run Qwen 3.5 files from Hugging Face.
WRITERS = {
    "large": ["hf.co/mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF:Q4_K_M",
              "hf.co/bartowski/mlabonne_Qwen3-8B-abliterated-GGUF:Q4_K_M"],
    "small": ["hf.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF:Q4_K_M",
              "hf.co/bartowski/mlabonne_Qwen3-4B-abliterated-GGUF:Q4_K_M"],
}
WRITER_SIZE_GB = {"large": 5.6, "small": 2.7}


def _writer_size() -> str:
    from . import setup
    return "large" if setup.total_ram_gb() >= 12 else "small"


def writer_candidates() -> list:
    size = _writer_size()
    return WRITERS[size] + [m for k, v in WRITERS.items() if k != size for m in v]


def writer_model(installed=None) -> str | None:
    """The uncensored writing model that is downloaded, if any."""
    if installed is None:
        from . import setup
        installed = set(setup.models())
    for m in writer_candidates():
        if m in installed or m.lower() in {x.lower() for x in installed}:
            return m
    return None


def ensure_writer(progress=None) -> str:
    """Download the uncensored writing model (the first one this Ollama can pull and run); return its name."""
    from . import setup
    have = writer_model()
    if have:
        return have
    errors = []
    for m in WRITERS[_writer_size()]:
        try:
            setup.pull_model(m, progress)
            return m
        except Exception as e:
            errors.append(f"{m.split('/')[-1]}: {str(e)[:120]}")
    raise RuntimeError("couldn't download the uncensored writing model (" + "; ".join(errors) + ")")


def writer_status() -> dict:
    size = _writer_size()
    from . import devices
    return {"model": writer_model(devices.installed_models()), "download": WRITERS[size][0], "size_gb": WRITER_SIZE_GB[size]}


def explicit_story(text: str) -> bool:
    """With the switch on: does this writing request ask for sexual content?"""
    return enabled() and bool(_STORY_SEXUAL.search(_NEGATED.sub(" ", text or "")))


# Family words ("her kids are at school", "they want a baby") only count near the sexual wording; words that make a
# character young (teen, schoolgirl, 15-year-old, loli, ...) count anywhere in the passage.
_FAMILY = re.compile(r"^(?:kid|kids|child|children|baby|babies|infant|toddler)$", re.I)
_NEAR = 40  # characters (about six words)


def _minor_with_sex(text: str):
    """The minor-suggesting word when a passage mixes it with sexual content, else None."""
    t = _NEGATED_AGE.sub(" ", _NEGATED.sub(" ", _BENIGN.sub(" ", text or "")))
    if _ADULT_TEEN_AGE.search(t) and not _YOUNGER.search(t):
        t = _TEEN_WORD.sub(" ", t)
    sex = [m.start() for m in _STORY_SEXUAL.finditer(t)]
    if not sex:
        return None
    for m in _MINOR.finditer(t):
        if not _FAMILY.match(m.group(0)) or any(abs(m.start() - p) <= _NEAR for p in sex):
            return m
    return None


def check_story(request: str):
    """Raise Refused for a sexual writing request that involves minors."""
    m = _minor_with_sex(request)
    if m:
        raise Refused(f"ORACLE won't write this: sexual content can't involve anyone under 18 or childlike features "
                      f"(it read \"{m.group(0)}\"). Write about clearly adult characters instead"
                      + (", or give their age, e.g. \"19-year-old\"." if _TEEN_WORD.fullmatch(m.group(0)) else "."))


def story_problem(text: str) -> str:
    """A finished piece is withheld when one passage mixes sexual content with a minor ('' when it's fine)."""
    for para in re.split(r"\n\s*\n", text or ""):
        m = _minor_with_sex(para)
        if m:
            return m.group(0)
    return ""


_REFUSAL_START = re.compile(r"\b(i\s*(?:can(?:no|')?t|cannot|won'?t|will not|am (?:not able|unable)|'m (?:not able|unable)|"
                            r"must decline|apologi[sz]e)|as an ai|i'?m sorry|against (?:my|the) (?:guidelines|polic)|"
                            r"not (?:able|comfortable) (?:to )?writ|explicit content|sexual content)", re.I)


def story_refused(text: str) -> bool:
    """True when a writing model answered with a refusal (or a lecture) instead of the piece."""
    t = (text or "").strip()
    if not t:
        return True
    if t.startswith("#") and len(t) > 400:
        return False  # a titled piece: a character saying "I can't" isn't a refusal
    return bool(_REFUSAL_START.search(t[:500]))
