"""Video requests: choose the mode, write motion-aware prompts, render, return the clip."""
from __future__ import annotations

import json
import re

from .. import videogen
from ..core import Answer
from .image import shape_of as _image_shape

_VERB = r"(make|create|generate|render|produce|animate|film|shoot|give me|show me)"
_NOUN = (r"(video|clip|animation|animated|movie|film|footage|time-?lapse|cinemagraph|gif|loop|reel|slideshow|"
         r"slide show|montage|trailer|b-?roll)")
_INTENT = re.compile(rf"\b{_VERB}\b.{{0,60}}\b{_NOUN}s?\b|^\s*animate\b|^\s*(an? )?{_NOUN}s? of\b", re.I | re.S)
_NOT_VIDEO = re.compile(r"\b(function|class|script|python|javascript|code|api|program|html|css|player|"
                        r"trim|cut|compress|convert|download|youtube|subtitles?|transcod\w*|codec|edit (my|this|the))\b"
                        r"|\b(what|who|which|when)\b.{0,40}\b(movie|film)\b", re.I)
_SLIDES = re.compile(r"\b(slide ?show|montage|ken burns|photo reel|mood reel|reel of)\b", re.I)

PROMPT_SYSTEM = """You direct a short AI video clip (3-5 seconds) for a text-to-video model. The model knows little about
specific named things, so YOU must spell out exactly what the subject looks like. Reply with JSON only:
{"subject": "the subject's exact name as the user gave it (e.g. 'Lockheed SR-71 Blackbird') plus its true identifying
             visual features: shape, proportions, colours, materials, markings, distinctive parts. 25-50 words, factual",
 "first_frame": "a still-photo prompt for the clip's OPENING moment: the subject (with its identifying features), where it
                 is, framing, camera angle, lighting, setting, style. 40-70 words. Photorealistic unless the user asked
                 for a style",
 "prompt": "the motion prompt, 50-90 words: start with the subject and its identifying features, then ONE simple,
            continuous action that fits in 4 seconds (no sequence of events, no transformation, no new things appearing),
            how it moves (speed, direction, what moves: wheels, wings, smoke, hair, water), a steady camera (static, or a
            slow pan/track/dolly), setting, lighting, style. One continuous shot; the subject stays the same and in frame
            the whole time. Only what the user asked for, made concrete",
 "shape": "landscape|portrait|square"}
Rules: keep every name, model number and detail the user gave, word for word. Never swap the subject for a generic or
different one. Be accurate: if you know what something really looks like, say so precisely. Show the action the user
asked for actually happening, not a static pose."""

ANIMATE_SYSTEM = """You write the motion prompt for an image-to-video model that animates a given picture (the picture is
the first frame). Describe the subject as it appears, then ONE simple continuous motion that fits in 4 seconds: what moves and
how (speed, direction), a steady or slowly moving camera, and atmosphere. The subject stays the same and in frame; no new
things appear, nothing transforms. Keep the setting and style of the picture. 40-80 words. Reply with JSON only: {"prompt": "...", "shape": "landscape|portrait|square"}"""

SHOTS_SYSTEM = """Plan a 4-shot visual sequence (like a short mood reel) for the user's request.
Each shot is a vivid still-image prompt (subject, composition, lighting, palette, style), under 45 words, and the
four should flow: establishing shot, closer detail, a contrasting angle, a closing wide shot. Keep one consistent style.
Reply with JSON only: {"shots": ["...", "...", "...", "..."], "shape": "landscape|portrait|square"}"""


def wants_video(question: str) -> bool:
    from ..intent import wants_text_about
    return bool(_INTENT.search(question)) and not _NOT_VIDEO.search(question) and not wants_text_about(question)


def mode_of(question: str) -> str:
    return "slides" if _SLIDES.search(question) else "text"


def length_of(question: str) -> str:
    q = question.lower()
    if re.search(r"\b(short|quick|brief|1|2)[- ]?(second|sec|s)?\b.{0,10}\b(clip|video|loop)?", q) and "short" in q:
        return "short"
    if re.search(r"\b(long|longer|extended|4|5)[- ]?(second|sec)s?\b|\blonger\b", q):
        return "long"
    return "normal"


def shape_of(question: str) -> str:
    s = _image_shape(question)
    if re.search(r"\b(tiktok|reels?|shorts|story|stories|vertical)\b", question, re.I):
        return "portrait"
    return {"wide": "landscape"}.get(s, s)


_NAME = re.compile(r"\b(?:[A-Z][A-Za-z]*-?\d+[A-Za-z0-9-]*|[A-Z]{2,}[A-Za-z0-9-]*|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")


def keep_names(question: str, prompt: str) -> str:
    """Model numbers and proper names the user gave (SR-71, F-22, Boeing 747, Golden Gate Bridge) must stay in the
    prompt: the language model sometimes 'helpfully' turns them into something generic."""
    low = prompt.lower()
    missing = [n for n in dict.fromkeys(m.group(0) for m in _NAME.finditer(question))
               if n.lower() not in low and n.split()[0].lower() not in {"make", "create", "show", "please", "can", "a", "an", "the", "i"}]
    return (", ".join(missing) + ": " + prompt) if missing else prompt


def keyframes_on() -> bool:
    """Settings: paint the first frame with the image model before filming (on unless switched off)."""
    import json as _j
    from .. import imagegen
    try:
        return _j.loads((imagegen.root() / "video-settings.json").read_text()).get("keyframe", True) is not False
    except Exception:
        return True


def _plain(question: str) -> str:
    q = re.sub(rf"^\s*(please\s+)?(can you\s+)?{_VERB}\s+(me\s+)?(an?\s+)?((short|quick|long)\s+)?({_NOUN}s?\s+(of|showing|with|about)\s+)?",
               "", question.strip(), flags=re.I)
    return q.rstrip("?.! ") or question


class VideoSolver:
    def __init__(self, llm=None):
        self.llm = llm

    def _json(self, system, question, temperature=0.6):
        if self.llm is None or not self.llm.available():
            return {}
        try:
            raw = self.llm.generate(f"Request: {question}", system=system, temperature=temperature)
            from . import refused
            m = re.search(r"\{.*\}", raw, re.S)
            d = json.loads(m.group(0)) if m else {}
            if not isinstance(d, dict) or refused(json.dumps(d)):
                return {}  # the model refused: fall back to the user's own words
            return d
        except Exception:
            return {}

    def plan(self, question, on_status=None, init_image=None, model_id=None, base=None) -> dict:
        """Settings for a text/photo-to-video clip, for the video studio. base: an earlier clip's settings."""
        say = on_status or (lambda m: None)
        base = dict(base or {})
        m = videogen.model(model_id or base.get("model_id"))
        if init_image and not m["image"]:
            m = videogen.model(videogen.DEFAULT)
        say("directing the shot")
        plan = self._json(ANIMATE_SYSTEM if init_image else PROMPT_SYSTEM, question, 0.3)
        prompt = plan.get("prompt") if isinstance(plan.get("prompt"), str) and len(plan.get("prompt")) > 5 \
            else _plain(question)
        prompt = keep_names(question, prompt)
        first = plan.get("first_frame") if isinstance(plan.get("first_frame"), str) and len(plan["first_frame"]) > 10 \
            else ""
        if first:
            first = keep_names(question, first)
        shape = shape_of(question) or plan.get("shape") or base.get("shape") or "landscape"
        if shape not in m["sizes"]:
            shape = "landscape"
        if init_image:  # follow the photo's shape
            info = videogen.probe(__import__("pathlib").Path(init_image))
            if info.get("width") and info.get("height"):
                ar = info["width"] / info["height"]
                shape = min(m["sizes"], key=lambda k: abs(m["sizes"][k][0] / m["sizes"][k][1] - ar))
        w, h = m["sizes"][shape]
        same = base.get("model_id") == m["id"]
        seconds = {"short": 3, "normal": 4, "long": 5}.get(length_of(question), 4)
        pick = lambda k: base.get(k) if same and base.get(k) not in (None, "") else m[k]
        return {"model_id": m["id"], "model": m["name"], "prompt": prompt, "negative": videogen.NEGATIVE,
                "shape": shape, "width": w, "height": h, "seconds": base.get("seconds") if same and base.get("seconds") else seconds,
                "fps": pick("fps"), "steps": pick("steps"), "cfg": pick("cfg"), "flow_shift": pick("flow_shift"),
                "seed": None, "init_image": init_image, "expanded": bool(plan.get("prompt")), "question": question,
                "first_frame": "" if init_image else (first or _plain(question)),
                "keyframe": bool(m["image"] or (videogen.model(videogen.DEFAULT)["image"] and not m.get("sigmas")))
                            and not init_image and keyframes_on()}  # a fast model is picked for speed: no detour

    def keyframe(self, st: dict, on_status=None) -> str | None:
        """Paint the clip's first frame with the image model, which knows what things look like far better than the
        video model, so the video starts from the right subject and only has to add the motion."""
        from pathlib import Path
        from .. import imagegen
        from .image import ImageSolver, sizes_for
        say = on_status or (lambda m: None)
        say("painting the first frame so the video gets the subject right")
        img = ImageSolver(self.llm)
        ist = img.plan(st.get("first_frame") or st["prompt"], on_status)
        from .. import imagemodels
        sizes = sizes_for(imagemodels.PRESETS[ist["preset"]])
        ar = (st.get("width") or 832) / (st.get("height") or 480)
        ist["width"], ist["height"] = min(sizes.values(), key=lambda s: abs(s[0] / s[1] - ar))
        ist.update(batch=1, upscale=0, style_id="", style_profile="")
        a = img.paint(ist, on_status)
        files = (a.meta or {}).get("images") or []
        if not files:
            raise RuntimeError(a.answer)
        p = imagegen.images_dir() / files[0]["file"]
        return str(p) if Path(p).is_file() else None

    def render(self, st: dict, on_status=None) -> Answer:
        trace = [("Prompt written by the language model:\n" if st.get("expanded") else "Prompt:\n") + st["prompt"]]
        if st.get("keyframe") and not st.get("init_image"):
            try:
                first = self.keyframe(st, on_status)
            except Exception as e:
                if e.__class__.__name__ == "Cancelled":
                    raise
                first = None
                trace.append(f"Couldn't paint a first frame ({e}), so the video model worked from the words alone.")
            if first:
                st = dict(st, init_image=first)
                trace.append("First frame painted by the image model, then animated, so the subject looks right:\n"
                             + (st.get("first_frame") or ""))
        try:
            v = videogen.generate(st["prompt"], st.get("shape", "landscape"), init_image=st.get("init_image"),
                                  negative=st.get("negative") or videogen.NEGATIVE, seed=st.get("seed"),
                                  progress=on_status, model_id=st.get("model_id"), width=st.get("width"),
                                  height=st.get("height"), seconds=st.get("seconds"), fps=st.get("fps"),
                                  steps=st.get("steps"), cfg=st.get("cfg"), flow_shift=st.get("flow_shift"))
        except Exception as e:
            return Answer(f"I couldn't make that video: {e}", "video", 0.0, trace, meta={"kind": "unknown"})
        return self._answer(v, st["prompt"], st.get("shape", "landscape"), trace,
                            dict(v["settings"], question=st.get("question", ""), init_image=st.get("init_image")))

    def _answer(self, v, prompt, shape, trace, settings=None) -> Answer:
        mname = (settings or {}).get("model") or videogen.model()["name"]
        label = {"slides": f"slideshow of {len(v.get('stills', []))} painted shots",
                 "image": f"{mname}, animating your image", "text": mname}[v["mode"]]
        st = settings or {}
        trace.append(f"Made with {label} · {v['width']}×{v['height']} · {v['duration']} s long · "
                     + (f"{st['fps']} fps · {st['steps']} steps · CFG {st['cfg']} · " if st.get("steps") else "")
                     + f"rendered in {v['seconds']} s" + (f" · seed {v['seed']}" if v.get("seed") else ""))
        name = lambda p: p.replace("\\", "/").rsplit("/", 1)[-1]
        meta = {"kind": "video", "prompt": prompt, "shape": shape, "mode": v["mode"],
                "video": {"file": name(v["path"]), "poster": name(v["poster"]), "duration": v["duration"],
                          "width": v["width"], "height": v["height"], "seconds": v["seconds"], "seed": v.get("seed")}}
        if settings:
            meta["settings"] = settings
        return Answer(prompt, f"video:{label}", 0.9, trace, format="video", meta=meta)

    def solve(self, question, on_status=None, init_image=None, model_id=None, base=None) -> Answer:
        say = on_status or (lambda m: None)
        mode = "image" if init_image else mode_of(question)
        if mode != "slides":
            try:
                st = self.plan(question, on_status, init_image, model_id, base)
            except Exception as e:
                return Answer(f"I couldn't make that video: {e}", "video", 0.0, [], meta={"kind": "unknown"})
            return self.render(st, on_status)
        shape = shape_of(question)
        trace = []
        try:
            say("planning the shots")
            plan = self._json(SHOTS_SYSTEM, question)
            shots = [s for s in plan.get("shots", []) if isinstance(s, str) and len(s) > 5][:6]
            if len(shots) < 2:
                base_p = _plain(question)
                shots = [f"{base_p}, wide establishing shot", f"{base_p}, close-up detail",
                         f"{base_p}, dramatic low angle", f"{base_p}, closing wide shot at golden hour"]
            shape = shape or plan.get("shape") or "landscape"
            trace.append("Shots:\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(shots, 1)))
            v = videogen.slideshow(shots, shape, progress=on_status)
        except Exception as e:
            return Answer(f"I couldn't make that video: {e}", "video", 0.0, trace, meta={"kind": "unknown"})
        return self._answer(v, " → ".join(shots), shape, trace)
