"""Graphics with text (thumbnails, posters, covers, banners): plan, paint the picture, set the type."""
from __future__ import annotations

import shutil
from pathlib import Path

from .. import graphics, imagegen
from ..core import Answer


class GraphicSolver:
    name = "graphic"

    def __init__(self, llm=None):
        self.llm = llm

    def solve(self, question, on_status=None, background=None, fmt=None, model_id=None) -> Answer:
        say = on_status or (lambda m: None)
        say("planning the layout and the words")
        spec = graphics.plan(question, self.llm, fmt)
        w, h, label, paint = graphics.FORMATS[spec["format"]]
        trace = [f"Format: {label}, {w}×{h}",
                 ("Planned by the language model" if spec["expanded"] else "Planned from your request")
                 + f": headline “{spec['headline']}”, "
                 + (f"theme {spec['theme'].get('name', '')} ({spec['theme'].get('font')})" if spec.get("theme")
                    else f"style {graphics.STYLES[spec['style']]['label']}")]
        stamp = graphics.stamp()
        try:
            if background:
                bg = imagegen.images_dir() / f"graphic-bg-{stamp}.png"
                from PIL import Image
                Image.open(background).convert("RGB").save(bg)
                trace.append("Background: your picture")
            else:
                comp = graphics.composition(spec)
                prompt = spec["image_prompt"] + (f", {comp}" if comp else "")
                trace.append("Background prompt (the picture is painted without text; ORACLE sets the type):\n" + prompt)
                img = imagegen.generate(prompt, graphics.NO_TEXT + ", " + imagegen.DEFAULT_NEGATIVE, paint[0], paint[1],
                                        progress=lambda m: say(f"background · {m}"), model_id=model_id)
                bg = imagegen.images_dir() / f"graphic-bg-{stamp}.png"
                shutil.copy(img["path"], bg)
            say("setting the type")
            out = imagegen.images_dir() / f"oracle-graphic-{stamp}.png"
            used = graphics.render(bg, spec, out)
        except Exception as e:
            return Answer(f"I couldn't make that graphic: {e}", "graphic", 0.0, trace, meta={"kind": "unknown"})
        trace.append(f"Text placed {used['position']} (the calmer side of the picture"
                     + (", clear of YouTube's timestamp corner" if used["format"] in ("youtube", "channel") else "") + ").")
        return self.answer(out, bg, used, trace)

    @staticmethod
    def answer(out: Path, bg: Path, spec: dict, trace: list) -> Answer:
        w, h = graphics.FORMATS[spec["format"]][:2]
        look = (spec.get("theme") or {}).get("name") or spec["style"]
        return Answer(spec["headline"], f"graphic:{look}", 0.9, trace, format="image",
                      meta={"kind": "image", "prompt": spec.get("image_prompt", ""), "negative": "", "width": w,
                            "height": h, "images": [{"file": out.name, "seed": None, "seconds": 0}],
                            "graphic": dict(spec, background=bg.name)})

    def retext(self, graphic: dict, instruction: str) -> dict:
        """'make the text bigger', 'change it to SECRET REVEALED', 'use the gaming style'."""
        import json
        import re
        spec = dict(graphic)
        from .. import themes
        game = themes.match_game(instruction)  # "use the Halo style", "make it look like Fallout"
        if game:
            spec["theme"] = game
        if self.llm is not None and self.llm.available():
            try:
                raw = self.llm.generate(
                    "Current text settings (JSON):\n" + json.dumps({k: spec.get(k) for k in (
                        "headline", "emphasis", "subtext", "badge", "style", "position", "size", "scrim")})
                    + f"\n\nStyles: {', '.join(graphics.STYLES)}. Positions: {', '.join(graphics.POSITIONS)}. "
                    "size is 0.6-1.3 (1 = fill the space); scrim 0-0.9 darkens behind the text.\n"
                    f"User request: {instruction}\n\nReply with the updated JSON only, same keys.",
                    system="You adjust thumbnail text settings exactly as asked and change nothing else.", temperature=0.1)
                m = re.search(r"\{.*\}", raw, re.S)
                data = json.loads(m.group(0)) if m else {}
                for k in ("headline", "emphasis", "subtext", "badge"):
                    if isinstance(data.get(k), str):
                        spec[k] = data[k]
                if data.get("style") in graphics.STYLES and data.get("style") != graphic.get("style") and not game:
                    spec["style"] = data["style"]
                    spec.pop("theme", None)  # a built-in style replaces the theme
                if data.get("position") in graphics.POSITIONS:
                    spec["position"] = data["position"]
                for k in ("size", "scrim"):
                    if isinstance(data.get(k), (int, float)):
                        spec[k] = float(data[k])
                return spec
            except Exception:
                pass
        q = instruction.lower()
        from .. import themes
        game = themes.match_game(instruction)
        if game:
            spec["theme"] = game
        exact = graphics.quoted_text(instruction)
        if exact:
            spec["headline"] = exact
        if re.search(r"\b(bigger|larger)\b", q):
            spec["size"] = min(1.3, float(spec.get("size") or 1) + 0.15)
        if re.search(r"\bsmaller\b", q):
            spec["size"] = max(0.6, float(spec.get("size") or 1) - 0.15)
        for p in ("left", "right", "top", "bottom", "center"):
            if re.search(rf"\b(to|on|at) the {p}\b", q):
                spec["position"] = p
        for st in graphics.STYLES:
            if re.search(rf"\b{st}\b", q):
                spec["style"] = st
        return spec
