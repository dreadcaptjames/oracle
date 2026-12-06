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

    def solve(self, question, on_status=None, background=None, fmt=None, model_id=None, subject=None) -> Answer:
        """subject: a photo of the person to put in the thumbnail (cut out, optionally dressed in game gear)."""
        say = on_status or (lambda m: None)
        say("planning the layout and the words")
        spec = graphics.plan(question, self.llm, fmt)
        subject_note = None
        if subject:
            from .. import cutout
            photo = Path(subject)
            gear = cutout.gear_of(question)
            if gear:
                try:
                    say(f"dressing you in {gear}")
                    photo = cutout.dress(photo, gear, (spec.get("theme") or {}).get("name", ""), on_status)
                    subject_note = f"Dressed you in {gear} with the photo editor (same face), then cut you out."
                except Exception as e:
                    subject_note = f"Couldn't change the outfit ({e}); used your photo as it is."
            try:
                cut = cutout.cut(photo, on_status)
                spec["subject"] = cut.name
                spec["subject_side"] = "center"
                spec["layout"] = "pro" if spec.get("format") == "youtube" else spec.get("layout")
                spec["image_prompt"] = (spec.get("image_prompt", "") + ", epic wide background scene with no people in "
                                        "the centre, room for a person in the middle")
                subject_note = subject_note or "Cut you out of your photo and placed you in the middle."
            except Exception as e:
                subject_note = f"Couldn't cut you out of the photo ({e}); made the thumbnail without you."
        w, h, label, paint = graphics.FORMATS[spec["format"]]
        trace = ([f"Followed your learned style “{spec['style_profile']}” (Settings → Taste engine)."]
                 if spec.get("style_profile") else []) + [f"Format: {label}, {w}×{h}",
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
            elif spec.get("layout") == "pro":  # YouTube: epic key-art background (two scenes, best model)
                from .. import thumbbg
                bg, more = thumbbg.paint(spec, paint, on_status, model_id)
                trace += more
            else:
                comp = graphics.composition(spec)
                prompt = spec["image_prompt"] + (f", {comp}" if comp else "")
                trace.append("Background prompt (the picture is painted without text; ORACLE sets the type):\n" + prompt)
                loras = None
                if spec.get("style_profile"):  # a trained style add-on, when the picture model can use it
                    from .. import imagemodels, taste, taste_train
                    sty = next((x for x in taste.profiles() if x["name"] == spec["style_profile"]), None)
                    lo = taste_train.lora_for(sty, imagemodels.get(model_id)) if sty else None
                    if lo:
                        loras = [{"id": lo["id"], "weight": lo["weight"]}]
                        prompt = f"{lo['trigger']} style, " + prompt
                        trace.append(f"Used the trained style add-on for “{sty['name']}”.")
                img = imagegen.generate(prompt, graphics.NO_TEXT + ", " + imagegen.DEFAULT_NEGATIVE, paint[0], paint[1],
                                        progress=lambda m: say(f"background · {m}"), model_id=model_id, loras=loras)
                bg = imagegen.images_dir() / f"graphic-bg-{stamp}.png"
                shutil.copy(img["path"], bg)
            say("setting the type")
            out = imagegen.images_dir() / f"oracle-graphic-{stamp}.png"
            used = graphics.render(bg, spec, out)
        except Exception as e:
            return Answer(f"I couldn't make that graphic: {e}", "graphic", 0.0, trace, meta={"kind": "unknown"})
        if subject_note:
            trace.append(subject_note)
        trace.append(f"Text placed {used['position']} (the calmer side of the picture"
                     + (", clear of YouTube's timestamp corner" if used["format"] in ("youtube", "channel") else "") + ").")
        return self.answer(out, bg, used, trace)

    @staticmethod
    def answer(out: Path, bg: Path, spec: dict, trace: list) -> Answer:
        a = GraphicSolver._answer(out, bg, spec, trace)
        if spec.get("style_profile"):
            from .. import taste
            sty = next((p for p in taste.profiles() if p["name"] == spec["style_profile"]), None)
            if sty:
                a.meta["style"] = {"id": sty["id"], "name": sty["name"]}
        return a

    @staticmethod
    def _answer(out: Path, bg: Path, spec: dict, trace: list) -> Answer:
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
