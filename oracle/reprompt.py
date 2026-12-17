"""Photo -> prompt: the vision model reads a picture and writes the prompt that would recreate it."""
from __future__ import annotations

import re
from pathlib import Path

ASK = """You are an expert prompt writer for image generators (Stable Diffusion, SDXL, Flux).
Study the photo and write ONE prompt that would recreate this exact shot. Cover, in this order:
subject (who/what, appearance, clothing, expression, pose), action, setting and background,
composition and framing (shot type, angle, subject placement), camera and lens (e.g. 85mm, f/1.8,
shallow depth of field), lighting (direction, quality, time of day), colour palette and grading,
mood, medium/style (photo, film stock, illustration…) and quality tags.
Be concrete and visual; describe only what is visible; no names of real people.
Reply in exactly this format and nothing else:
PROMPT: <one dense paragraph, comma-separated phrases>
NEGATIVE: <short comma-separated list of things to avoid>"""


def parse(raw: str) -> dict:
    raw = (raw or "").strip()
    m = re.search(r"PROMPT:\s*(.+?)(?:\n\s*NEGATIVE:\s*(.+))?$", raw, re.S | re.I)
    if not m:
        return {"prompt": raw.strip(), "negative": ""}
    return {"prompt": " ".join(m.group(1).split()), "negative": " ".join((m.group(2) or "").split())}


def from_photo(path, llm, hint: str = "", on_status=None) -> dict:
    from . import attachments, setup
    if llm is None:
        raise RuntimeError("no language model")
    model = setup.recommended_vision_model()
    if getattr(llm, "auto_setup", True):
        setup.ensure_llm(model, on_status)
    if on_status:
        on_status("studying the photo")
    ask = "Write the prompt for this photo." + (f" The user adds: {hint}" if hint else "")
    raw = llm.generate(ask, system=ASK, model=model, images=[attachments.vision_image(Path(path))], temperature=0.2)
    return parse(raw)
