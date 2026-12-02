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


TAGS_SYSTEM = """You write prompts for an anime-style SDXL model (Illustrious / NoobAI / Pony family) that understands
Danbooru tags. Turn the request into ONE comma-separated tag list, most important first: subject count (1girl, 1boy,
solo, no humans), named characters and series if given, appearance (hair, eyes, clothing), pose and expression,
setting and background, lighting, composition/camera (full body, close-up, from above), art style tags. Use real
Danbooru tag spellings, lowercase, underscores replaced by spaces. Keep everything the user asked for. Under 50 tags.
Do NOT add quality tags like masterpiece or best quality (they are added automatically).
Reply with JSON only: {"prompt": "tag, tag, ...", "negative": "extra things to avoid, comma-separated", "shape": "square|portrait|landscape|wide"}"""


def sizes_for(preset: dict) -> dict:
    if preset.get("base", 1024) <= 512:  # SD 1.5 models are trained around 512 px
        return {"square": (512, 512), "portrait": (512, 768), "landscape": (768, 512), "wide": (896, 512)}
    return SIZES


class ImageSolver:
    name = "image"

    def __init__(self, llm=None):
        self.llm = llm

    def write_prompt(self, question: str, style: str = "prose") -> dict:
        """Ask the language model for a detailed prompt (prose or Danbooru tags); fall back to the request itself."""
        base = {"prompt": plain_prompt(question), "negative": "", "shape": "square", "expanded": False}
        if self.llm is None or not self.llm.available():
            return base
        try:
            raw = self.llm.generate(f"Request: {question}", system=TAGS_SYSTEM if style == "tags" else PROMPT_SYSTEM,
                                    temperature=0.6)
            m = re.search(r"\{.*\}", raw, re.S)
            data = json.loads(m.group(0)) if m else {}
            if isinstance(data.get("prompt"), str) and len(data["prompt"]) > 3:
                base.update(prompt=data["prompt"].strip(), expanded=True)
                if isinstance(data.get("negative"), str):
                    base["negative"] = data["negative"].strip()
                if data.get("shape") in SIZES:
                    base["shape"] = data["shape"]
        except Exception:
            pass
        return base

    def plan(self, question, on_status=None, init_image=None, model_id=None, base=None) -> dict:
        """Everything needed to paint, without painting: the image studio shows this for editing.
        base: settings from an earlier picture in the conversation (model, sampler, LoRAs… are kept)."""
        from .. import imagemodels
        say = on_status or (lambda m: None)
        base = dict(base or {})
        m = imagemodels.get(model_id or base.get("model_id"))
        preset = imagemodels.PRESETS[m["preset"]]
        if (question or "").strip():
            say("writing the image prompt" + (" as tags" if preset["style"] == "tags" else ""))
            p = self.write_prompt(question, preset["style"])
        else:  # an empty studio: the user writes the prompt there
            p = {"prompt": "", "negative": "", "shape": "square", "expanded": False}
        prompt = p["prompt"]
        if prompt and preset["prefix"] and not prompt.lower().startswith(preset["prefix"].split(",")[0].strip().lower()):
            prompt = preset["prefix"] + prompt
        negative = ", ".join(x for x in (p["negative"], preset["negative"]) if x)
        sizes = sizes_for(preset)
        shape = shape_of(question) or p["shape"]
        w, h = sizes.get(shape, sizes["square"])
        strength = 0.6
        if init_image:  # keep the picture's own shape, and the user's sense of how far to go
            from ..videogen import probe
            info = probe(__import__("pathlib").Path(init_image))
            if info.get("width") and info.get("height"):
                ar = info["width"] / info["height"]
                w, h = min(sizes.values(), key=lambda s: abs(s[0] / s[1] - ar))
            ql = question.lower()
            strength = 0.4 if re.search(r"\b(subtle|slight|light|gently|a bit|touch up)\b", ql) else \
                0.8 if re.search(r"\b(completely|totally|dramatic|very different|reimagine)\b", ql) else 0.6
        same_model = base.get("model_id") == m["id"]
        return {"model_id": m["id"], "model": m["name"], "preset": m["preset"], "prompt": prompt, "negative": negative,
                "width": w, "height": h, "steps": base.get("steps") if same_model else preset["steps"],
                "cfg": base.get("cfg") if same_model else preset["cfg"],
                "sampler": base.get("sampler") if same_model else preset["sampler"],
                "clip_skip": base.get("clip_skip") if same_model else preset["clip_skip"],
                "seed": None, "batch": 1, "loras": base.get("loras", []) if same_model else [],
                "strength": strength, "init_image": init_image, "expanded": p["expanded"], "question": question,
                "fix_faces": None, "upscale": 0}

    def paint(self, st: dict, on_status=None) -> Answer:
        """Paint from (possibly user-edited) studio settings."""
        from .. import imagemodels
        g = imagegen.gpu()
        batch = max(1, min(int(st.get("batch") or 1), 4))
        trace = [f"Image model: {st.get('model', st.get('model_id'))} ({imagemodels.PRESETS.get(st.get('preset'), {}).get('label', '')})"
                 f" · {st['width']}×{st['height']} · {st['steps']} steps · CFG {st['cfg']} · {st['sampler']}"
                 + (f" · CLIP skip {st['clip_skip']}" if st.get("clip_skip") else "") + f" · on {g.get('name')}",
                 ("Prompt written by the language model:\n" if st.get("expanded") else "Prompt:\n") + st["prompt"],
                 "Avoiding: " + st["negative"]]
        if st.get("loras"):
            trace.append("LoRAs: " + ", ".join(f"{l.get('name', l['id'])} ×{l.get('weight', 0.8)}" for l in st["loras"]))
        if st.get("init_image"):
            trace.append(f"Restyling your picture (strength {st['strength']}: 0 keeps it, 1 ignores it)")
        images, settings = [], None
        seed = st.get("seed")
        for i in range(batch):
            def say(msg, i=i):
                if on_status:
                    on_status(f"image {i + 1} of {batch} · {msg}" if batch > 1 else msg)
            try:
                img = imagegen.generate(st["prompt"], st["negative"], st["width"], st["height"],
                                        seed=(int(seed) + i) if seed not in (None, "", -1) else None, progress=say,
                                        init_image=st.get("init_image"), strength=st.get("strength", 0.6),
                                        model_id=st["model_id"], steps=st["steps"], cfg=st["cfg"], sampler=st["sampler"],
                                        clip_skip=st.get("clip_skip"), loras=st.get("loras"))
            except imagemodels.ModelError as e:
                return Answer(f"I couldn't paint that: {e}", "image", 0.0, trace, meta={"kind": "unknown"})
            except Exception as e:
                if images:
                    trace.append(f"Stopped after {len(images)} image(s): {e}")
                    break
                return Answer(f"I couldn't paint that: {e}", "image", 0.0, trace, meta={"kind": "unknown"})
            settings = img["settings"]
            path, extra = self.finish(img["path"], st, settings, say, trace)
            images.append(dict({"file": path.replace("\\", "/").rsplit("/", 1)[-1], "seed": img["seed"],
                                "seconds": img["seconds"]}, **extra))
        trace.append("Painted " + ", ".join(f"seed {x['seed']} in {x['seconds']} s" for x in images) + ".")
        studio = {k: v for k, v in st.items() if k not in ("init_image", "expanded")}
        studio.update(model=settings["model"], loras=settings["loras"], seed=images[0]["seed"])
        return Answer(st["prompt"], f"image:{settings['model']}", 0.9, trace, format="image",
                      meta={"kind": "image", "prompt": st["prompt"], "negative": st["negative"],
                            "width": settings["width"], "height": settings["height"], "images": images,
                            "settings": studio})

    @staticmethod
    def finish(path, st, settings, say, trace) -> tuple:
        """Fix faces (automatic when the prompt has people in it) and upscale, as the settings ask."""
        from .. import enhance
        extra = {}
        ff = st.get("fix_faces")
        if ff is None:
            ff = enhance.has_people(st.get("prompt", ""))
        if ff:
            try:
                out = enhance.fix_faces(path, st["prompt"], st.get("negative", ""), dict(settings, seed=settings.get("seed")),
                                        say)
                if out["faces"]:
                    path, extra["faces"] = out["path"], out["faces"]
                    trace.append(f"Fixed {out['faces']} face(s): repainted each up close, then blended back in.")
            except Exception as e:
                if e.__class__.__name__ == "Cancelled":
                    raise
                trace.append(f"Face fix skipped: {e}")
        up = int(st.get("upscale") or 0)
        if up in (2, 4):
            try:
                out = enhance.upscale(path, up, say)
                path, extra["upscaled"] = out["path"], up
                extra.update(width=out["width"], height=out["height"])
                trace.append(f"Upscaled {up}× with Real-ESRGAN to {out['width']}×{out['height']}.")
            except Exception as e:
                if e.__class__.__name__ == "Cancelled":
                    raise
                trace.append(f"Upscale skipped: {e}")
        return path, extra

    def solve(self, question, on_status=None, init_image=None, model_id=None, base=None) -> Answer:
        try:
            st = self.plan(question, on_status, init_image, model_id, base)
        except Exception as e:
            return Answer(f"I couldn't paint that: {e}", "image", 0.0, [], meta={"kind": "unknown"})
        return self.paint(st, on_status)


# ---------------------------------------------------------------- editing existing photos

_EDIT = re.compile(
    r"\b(change|replace|swap|switch|remove|erase|get rid of|take out|add|put|place|insert|give (him|her|them|it)|"
    r"(make|have) (him|her|them|the \w+) wear|wear(ing)?|dress(ed)? (him|her|them)|recolou?r|"
    r"background|backdrop|outfit|clothes|clothing|shirt|jacket|dress|hat|hair ?colou?r|hairstyle|"
    r"(make|turn) (the|his|her|their) \w+( \w+)? (red|blue|green|black|white|gold|pink|purple|yellow|orange|brown|grey|gray))\b",
    re.I)
_RESTYLE = re.compile(r"\b(in the style of|as an? [\w -]{0,20}(painting|sketch|drawing|illustration|render)|watercolou?r|"
                      r"oil painting|anime|pixel art|cartoon|claymation|line art|restyle|reimagine)\b", re.I)

EDIT_SYSTEM = """You turn a user's request to change a photo into one clear instruction for an image-editing model
(FLUX Kontext). Say exactly what to change and how, with concrete visual detail, then say what must stay the same
(the person's face, identity, pose, expression, framing, lighting) unless the user asked to change those.
One or two sentences. Reply with JSON only: {"instruction": "..."}"""


def wants_edit(question: str) -> bool:
    """A request to change part of a photo (background, clothes, objects) rather than restyle all of it."""
    return bool(_EDIT.search(question)) and not _RESTYLE.search(question)


class EditSolver:
    name = "image-edit"

    def __init__(self, llm=None):
        self.llm = llm

    def instruction(self, question: str) -> tuple:
        q = re.sub(r"^\s*(please\s+)?(can you\s+|could you\s+)?", "", question.strip(), flags=re.I).rstrip("?")
        if self.llm is not None and self.llm.available():
            try:
                raw = self.llm.generate(f"Request: {question}", system=EDIT_SYSTEM, temperature=0.3)
                m = re.search(r"\{.*\}", raw, re.S)
                text = (json.loads(m.group(0)) if m else {}).get("instruction")
                if isinstance(text, str) and len(text) > 8:
                    return text.strip(), True
            except Exception:
                pass
        return q[:1].upper() + q[1:] + ". Keep the person's face, pose, framing and lighting unchanged.", False

    def _answer(self, img, prompt, trace, source, extra=None) -> Answer:
        name = img["path"].replace("\\", "/").rsplit("/", 1)[-1]
        st = dict(img["settings"], source=Path_name(source), **(extra or {}))
        trace.append(f"Done in {img['seconds']} s (seed {img['seed']}).")
        return Answer(prompt, f"image-edit:{st.get('model', '')}", 0.85, trace, format="image",
                      meta={"kind": "image", "prompt": prompt, "negative": st.get("negative", ""),
                            "width": st["width"], "height": st["height"],
                            "images": [{"file": name, "seed": img["seed"], "seconds": img["seconds"]}],
                            "edit": st})

    def solve(self, question, image, on_status=None, base=None, seed=None, steps=None, guidance=None) -> Answer:
        from .. import imageedit
        say = on_status or (lambda m: None)
        say("working out the edit")
        text, expanded = self.instruction(question)
        trace = [("Edit instruction written by the language model:\n" if expanded else "Edit instruction:\n") + text,
                 f"Editing with {imageedit.kontext()['name']} (keeps everything you didn't ask to change)"]
        try:
            img = imageedit.edit(__import__("pathlib").Path(image), text, seed=seed, steps=steps, guidance=guidance,
                                 progress=on_status)
        except Exception as e:
            return Answer(f"I couldn't edit that photo: {e}", "image-edit", 0.0, trace, meta={"kind": "unknown"})
        return self._answer(img, text, trace, image, {"question": question})

    def masked(self, st: dict, image, mask, on_status=None) -> Answer:
        """Repaint the masked area. st: {prompt, negative, model_id, strength, seed, steps, cfg, sampler, loras}."""
        from .. import imageedit
        trace = [f"Repainting the selected area: {st['prompt']}"]
        try:
            img = imageedit.inpaint(__import__("pathlib").Path(image), __import__("pathlib").Path(mask), st["prompt"],
                                    st.get("negative", ""), model_id=st.get("model_id"),
                                    strength=float(st.get("strength") or 0.9), seed=st.get("seed"),
                                    steps=st.get("steps"), cfg=st.get("cfg"), sampler=st.get("sampler"),
                                    clip_skip=st.get("clip_skip"), loras=st.get("loras"), progress=on_status)
        except Exception as e:
            return Answer(f"I couldn't repaint that area: {e}", "image-edit", 0.0, trace, meta={"kind": "unknown"})
        return self._answer(img, st["prompt"], trace, image, {"question": st.get("question", "")})


def Path_name(p) -> str:
    return str(p).replace("\\", "/").rsplit("/", 1)[-1]
