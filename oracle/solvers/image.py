"""Image requests: understand them, write a strong prompt, paint, return the picture."""
from __future__ import annotations

import json
import re

from .. import imagegen
from ..core import Answer

_VERB = r"(generate|create|make|draw|paint|render|produce|show me|give me|design|imagine|illustrate|sketch|picture)"
_NOUN = (r"(image|picture|pic|photo|photograph|illustration|painting|drawing|artwork|art piece|wallpaper|portrait|"
         r"landscape painting|render|sketch|concept art|poster art|album cover|book cover|watercolou?r|oil painting|"
         r"digital art|pixel art|anime art|3d render)")
_INTENT = re.compile(rf"\b{_VERB}\b.{{0,60}}\b{_NOUN}s?\b|^\s*(draw|paint|illustrate|sketch)\b|"
                     rf"^\s*(an? )?{_NOUN}s? of\b", re.I | re.S)
_NOT_IMAGE = re.compile(r"\b(function|class|script|python|javascript|code|api|program|algorithm|resize|crop|compress|"
                        r"convert|css|html|svg|pixels? array|numpy|opencv|pillow|dataset|classif\w*|detect\w*)\b", re.I)

SIZES = {"square": (1024, 1024), "portrait": (832, 1216), "landscape": (1216, 832), "wide": (1344, 768)}

PROMPT_SYSTEM = """You write prompts for an SDXL image model. Turn the user's request into one vivid, specific prompt:
subject, setting, composition, lighting, colour palette, medium/style, lens or brushwork where relevant, and quality cues.
Keep everything the user asked for; invent only tasteful details they didn't specify. Under 70 words.
Reply with JSON only: {"prompt": "...", "negative": "...", "shape": "square|portrait|landscape|wide"}"""


def wants_image(question: str) -> bool:
    return bool(_INTENT.search(question)) and not _NOT_IMAGE.search(question)


def shape_of(question: str) -> str:
    q = question.lower()
    if re.search(r"\b(phone wallpaper|portrait orientation|vertical|tall|poster|book cover|full[- ]body)\b", q):
        return "portrait"
    if re.search(r"\b(desktop wallpaper|banner|panorama|cinematic|ultrawide|wide ?screen|header)\b", q):
        return "wide"
    if re.search(r"\b(landscape orientation|horizontal|scenery|vista)\b", q):
        return "landscape"
    if re.search(r"\b(album cover|avatar|icon|profile picture|square)\b", q):
        return "square"
    return ""


def plain_prompt(question: str) -> str:
    q = re.sub(rf"^\s*(please\s+)?(can you\s+)?{_VERB}\s+(me\s+)?(an?\s+)?({_NOUN}s?\s+(of|showing|with)\s+)?", "",
               question.strip(), flags=re.I)
    return q.rstrip("?.! ") or question


class ImageSolver:
    name = "image"

    def __init__(self, llm=None):
        self.llm = llm

    def write_prompt(self, question: str) -> dict:
        """Ask the language model for a detailed prompt; fall back to the request itself."""
        base = {"prompt": plain_prompt(question), "negative": imagegen.DEFAULT_NEGATIVE, "shape": "square",
                "expanded": False}
        if self.llm is None or not self.llm.available():
            return base
        try:
            raw = self.llm.generate(f"Request: {question}", system=PROMPT_SYSTEM, temperature=0.6)
            m = re.search(r"\{.*\}", raw, re.S)
            data = json.loads(m.group(0)) if m else {}
            if isinstance(data.get("prompt"), str) and len(data["prompt"]) > 5:
                base.update(prompt=data["prompt"].strip(), expanded=True)
                if isinstance(data.get("negative"), str) and data["negative"].strip():
                    base["negative"] = data["negative"].strip() + ", " + imagegen.DEFAULT_NEGATIVE
                if data.get("shape") in SIZES:
                    base["shape"] = data["shape"]
        except Exception:
            pass
        return base

    def solve(self, question, on_status=None, init_image=None) -> Answer:
        say = on_status or (lambda m: None)
        say("writing a detailed image prompt")
        p = self.write_prompt(question)
        shape = shape_of(question) or p["shape"]
        w, h = SIZES.get(shape, SIZES["square"])
        strength = 0.6
        if init_image:  # keep the picture's own shape, and the user's sense of how far to go
            from ..videogen import probe
            info = probe(__import__("pathlib").Path(init_image))
            if info.get("width") and info.get("height"):
                ar = info["width"] / info["height"]
                w, h = min(SIZES.values(), key=lambda s: abs(s[0] / s[1] - ar))
            ql = question.lower()
            strength = 0.4 if re.search(r"\b(subtle|slight|light|gently|a bit|touch up)\b", ql) else \
                0.8 if re.search(r"\b(completely|totally|dramatic|very different|reimagine)\b", ql) else 0.6
        g = imagegen.gpu()
        trace = [f"Image model: {imagegen.MODEL['name']} · {w}×{h} · on {g.get('name')}",
                 ("Prompt written by the language model:\n" if p["expanded"] else "Prompt (taken from your request):\n")
                 + p["prompt"], "Avoiding: " + p["negative"]]
        if init_image:
            trace.append(f"Restyling your picture (strength {strength}: 0 keeps it, 1 ignores it)")
        try:
            img = imagegen.generate(p["prompt"], p["negative"], w, h, progress=on_status,
                                    init_image=init_image, strength=strength)
        except Exception as e:
            return Answer(f"I couldn't paint that: {e}", "image", 0.0, trace, meta={"kind": "unknown"})
        trace.append(f"Painted in {img['seconds']} s (seed {img['seed']}).")
        return Answer(p["prompt"], f"image:{imagegen.MODEL['name']}", 0.9, trace, format="image",
                      meta={"kind": "image", "prompt": p["prompt"], "negative": p["negative"], "width": w, "height": h,
                            "images": [{"file": img["path"].replace("\\", "/").rsplit("/", 1)[-1],
                                        "seed": img["seed"], "seconds": img["seconds"]}]})
