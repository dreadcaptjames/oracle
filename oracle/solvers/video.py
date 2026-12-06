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

PROMPT_SYSTEM = """You write prompts for a text-to-video model that makes 2-3 second clips.
Describe ONE continuous shot: subject, its motion, camera movement (slow dolly, pan, orbit, static), setting,
lighting, colour, style. Concrete and visual; motion must be simple and physically plausible. Under 60 words.
Reply with JSON only: {"prompt": "...", "shape": "landscape|portrait|square"}"""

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


def _plain(question: str) -> str:
    q = re.sub(rf"^\s*(please\s+)?(can you\s+)?{_VERB}\s+(me\s+)?(an?\s+)?((short|quick|long)\s+)?({_NOUN}s?\s+(of|showing|with|about)\s+)?",
               "", question.strip(), flags=re.I)
    return q.rstrip("?.! ") or question


class VideoSolver:
    def __init__(self, llm=None):
        self.llm = llm

    def _json(self, system, question):
        if self.llm is None or not self.llm.available():
            return {}
        try:
            raw = self.llm.generate(f"Request: {question}", system=system, temperature=0.6)
            m = re.search(r"\{.*\}", raw, re.S)
            return json.loads(m.group(0)) if m else {}
        except Exception:
            return {}

    def plan(self, question, on_status=None, init_image=None, model_id=None, base=None) -> dict:
        """Settings for a text/photo-to-video clip, for the video studio. base: an earlier clip's settings."""
        say = on_status or (lambda m: None)
        base = dict(base or {})
        m = videogen.model(model_id or base.get("model_id"))
        if init_image and not m["image"]:
            m = videogen.model(videogen.DEFAULT)
        say("writing a motion prompt")
        plan = self._json(PROMPT_SYSTEM, question)
        prompt = plan.get("prompt") if isinstance(plan.get("prompt"), str) and len(plan.get("prompt")) > 5 \
            else _plain(question)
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
                "seed": None, "init_image": init_image, "expanded": bool(plan.get("prompt")), "question": question}

    def render(self, st: dict, on_status=None) -> Answer:
        trace = [("Prompt written by the language model:\n" if st.get("expanded") else "Prompt:\n") + st["prompt"]]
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
