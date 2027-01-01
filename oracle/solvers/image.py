"""Image requests: understand them, write a strong prompt, paint, return the picture."""
from __future__ import annotations

import json
import re
from pathlib import Path
import time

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

_LOOKUP = re.compile(r"\b(look(?:s|ing)? up|research|learn|study|search (?:for|up|the web)|find out|google|check (?:online|the web)|"
                     r"what (?:does |do |did )?.{1,60}? look(?:s)? like)\b", re.I)


def wants_lookup(question: str) -> bool:
    return bool(_LOOKUP.search(question or ""))


SUBJECT_SYSTEM = """The user wants a picture and asked you to look up what something looks like first. Reply with ONLY
the thing to look up, as a short web-search phrase (e.g. "Greek hoplite armor" or "1967 Shelby GT500"). No other words."""

LOOKS_SYSTEM = """From the sources, write concise visual reference notes for drawing the subject: overall silhouette,
shapes, materials, colours, markings, typical equipment or features, and typical setting. Concrete visual facts only,
no history or story, under 110 words, as one plain paragraph. If the sources don't describe its look, reply with nothing."""

MERGE_SYSTEM = """These are descriptions of several reference pictures of the same subject. Write one set of visual
reference notes for drawing it: what the pictures agree on (silhouette, shapes, materials, colours, markings, gear,
setting). Skip details only one picture shows. Under 110 words, one plain paragraph."""

PROMPT_SYSTEM = """You write prompts for an SDXL image model. Turn the user's request into one vivid, specific prompt:
subject, setting, composition, lighting, colour palette, medium/style, lens or brushwork where relevant, and quality cues.
Keep everything the user asked for; invent only tasteful details they didn't specify. Under 70 words.
Reply with JSON only: {"prompt": "...", "negative": "...", "shape": "square|portrait|landscape|wide"}"""


def wants_image(question: str) -> bool:
    from ..intent import wants_text_about
    return bool(_INTENT.search(question)) and not _NOT_IMAGE.search(question) and not wants_text_about(question)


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


def _defaults() -> dict:
    """The user's Settings defaults for face fixing and upscaling (both off unless they turn them on)."""
    try:
        from .. import taste
        st = taste.settings()
        return {"fix_faces": st["fix_faces"], "upscale": st["upscale"]}
    except Exception:
        return {"fix_faces": False, "upscale": 0}


class ImageSolver:
    name = "image"

    def __init__(self, llm=None):
        self.llm = llm

    def look_up(self, question: str, say) -> str:
        """For "look up what X looks like, then draw…": find pictures of it on the web and study them."""
        if not wants_lookup(question) or self.llm is None or not self.llm.available():
            return ""
        try:
            from .. import search
            if not search.enabled():
                return ""
            subject = self.llm.generate(f"Request: {question}", system=SUBJECT_SYSTEM, temperature=0).strip().strip('"')[:120]
            if not subject:
                return ""
            say(f"looking for pictures of {subject}")
            notes = self._study_pictures(subject, say)
            if notes:
                return notes
            say("no pictures to study; reading about it instead")  # SearXNG off or no image results
            found = search.research(f"{subject} appearance", on_status=say, n_read=3)
            if not found["sources"]:
                return ""
            return self.llm.generate(f"Subject: {subject}\n\nSources:\n{search.context_block(found['sources'])[:9000]}",
                                     system=LOOKS_SYSTEM, temperature=0.2).strip()[:1200]
        except Exception:
            return ""

    def _study_pictures(self, subject: str, say, want: int = 4) -> str:
        """Download a few image-search results and have the vision model describe them; merge into notes.
        The pictures that show the subject are kept in self.refs, so painting can use them directly."""
        from .. import refpaint
        tmp = refpaint.refs_dir() / time.strftime("%Y%m%d-%H%M%S")
        files = refpaint.fetch_pictures(subject, want, tmp)
        if not files:
            return ""
        from .vision import VisionSolver
        v, seen = VisionSolver(self.llm), []
        for i, f in enumerate(files, 1):
            say(f"studying reference picture {i} of {len(files)}")
            try:
                seen.append(v.describe([{"kind": "image", "path": f, "name": f.name}], say, ask=(
                    f"This should be a picture of: {subject}. If it isn't, reply only NOT. Otherwise describe how it "
                    "looks for an illustrator, in 3-5 sentences: silhouette, shapes, materials, colours, markings, "
                    "gear or features, and setting. Visual facts only.")).strip())
            except Exception:
                seen.append("")
        keep = [f for f, d in zip(files, seen) if d and not d.upper().startswith("NOT")]
        for f in files:
            if f not in keep:
                f.unlink(missing_ok=True)
        self.refs = [str(f) for f in keep]
        seen = [d for d in seen if d and not d.upper().startswith("NOT")]
        if not seen:
            return ""
        say("combining what the pictures show")
        listing = "\n".join(f"Picture {i}: {d}" for i, d in enumerate(seen, 1))
        return self.llm.generate(f"Subject: {subject}\n\n{listing}", system=MERGE_SYSTEM, temperature=0.2).strip()[:1200]

    def write_prompt(self, question: str, style: str = "prose") -> dict:
        """Ask the language model for a detailed prompt (prose or Danbooru tags); fall back to the request itself."""
        base = {"prompt": plain_prompt(question), "negative": "", "shape": "square", "expanded": False}
        if self.llm is None or not self.llm.available():
            return base
        try:
            from .. import adult
            system = TAGS_SYSTEM if style == "tags" else PROMPT_SYSTEM
            if adult.enabled():
                system += "\n" + adult.PROMPT_NOTE
            raw = self.llm.generate(f"Request: {question}", system=system,
                                    temperature=0.6)
            m = re.search(r"\{.*\}", raw, re.S)
            data = json.loads(m.group(0)) if m else {}
            from . import refused
            if isinstance(data.get("prompt"), str) and len(data["prompt"]) > 3 and not refused(data["prompt"]):
                base.update(prompt=data["prompt"].strip(), expanded=True)
                if isinstance(data.get("negative"), str):
                    base["negative"] = data["negative"].strip()
                if data.get("shape") in SIZES:
                    base["shape"] = data["shape"]
        except Exception:
            pass
        return base

    def revise_prompt(self, previous: str, negative: str, change: str, style: str = "prose") -> dict:
        """The earlier picture's prompt with the user's change worked in; everything else kept."""
        out = {"prompt": f"{previous}, {plain_prompt(change)}".strip(", "), "negative": negative or "",
               "shape": "square", "expanded": False}
        if self.llm is None or not self.llm.available():
            return out
        p = self.write_prompt(
            f"Revise an existing image prompt. Previous prompt: {previous}\nPrevious negative prompt: {negative or '(none)'}"
            f"\nThe user's change: {change}\nReturn the previous prompt with only this change applied: keep its subject, "
            "composition, style and wording wherever the change doesn't touch them; add, remove or replace only what the "
            "change needs. Keep the negative prompt unless the change affects it.", style)
        if p["expanded"]:
            out.update(prompt=p["prompt"], negative=p["negative"] or out["negative"], expanded=True)
        return out

    def plan(self, question, on_status=None, init_image=None, model_id=None, base=None, revise=False,
             verbatim: dict | None = None) -> dict:
        """Everything needed to paint, without painting: the image studio shows this for editing.
        base: settings from an earlier picture in the conversation (model, sampler, LoRAs… are kept)."""
        from .. import imagemodels
        say = on_status or (lambda m: None)
        base = dict(base or {})
        if not model_id and not base.get("model_id"):
            from .. import adult
            auto = adult.pick(question)
            if auto:
                model_id = auto
                say(f"using {imagemodels.get(auto)['name']} for adult content")
        m = imagemodels.get(model_id or base.get("model_id"))
        preset = imagemodels.PRESETS[m["preset"]]
        style = None
        col = {"notes": "", "loras": [], "faces": [], "said": [], "triggers": [], "blocked": [], "negative": ""}
        if (question or "").strip():
            try:  # collections the request names (oracle/vaults.py): a person's likeness, a subject's look
                from .. import vaults
                col = vaults.for_picture(question, m)
            except Exception:
                pass
            for line in col["said"]:
                say(line)
        if verbatim:  # a prompt the prompt writer already wrote: paint it as written (saves a second rewrite)
            say("painting the prompt as written")
            self.refs = []
            p = {"prompt": str(verbatim["prompt"]).strip()[:4000], "negative": str(verbatim.get("negative") or "")[:2000],
                 "shape": verbatim.get("shape") if verbatim.get("shape") in SIZES else "square", "expanded": True}
        elif revise and base.get("prompt") and (question or "").strip():  # a reply to a picture: change its prompt
            say("changing the picture's prompt")
            self.refs = []
            p = self.revise_prompt(base["prompt"], base.get("negative", ""), question, preset["style"])
        elif (question or "").strip():
            from .. import taste
            style = taste.for_request(question)
            say("writing the image prompt" + (" as tags" if preset["style"] == "tags" else "")
                + (f" in your “{style['name']}” style" if style else ""))
            self.refs = []
            looks = "" if col["faces"] else self.look_up(question, say)
            p = self.write_prompt(question + (f"\n\nVisual reference notes from the web (use them for the look):\n{looks}" if looks else "")
                                  + (f"\n\nFrom the user's own collections (use it: it is what they mean by these "
                                     f"names):\n{col['notes']}" if col["notes"] else "")
                                  + ("\n\n" + taste.brief(style) if style else ""), preset["style"])
            if style and not p["expanded"]:  # no language model: the request itself plus the style's words
                p["prompt"] = plain_prompt(question) + ", " + taste.prompt_words(style)
        else:  # an empty studio: the user writes the prompt there
            p = {"prompt": "", "negative": "", "shape": "square", "expanded": False}
        prompt = p["prompt"]
        if prompt and preset["prefix"] and not prompt.lower().startswith(preset["prefix"].split(",")[0].strip().lower()):
            prompt = preset["prefix"] + prompt
        negative = ", ".join(x for x in (p["negative"], preset["negative"], col.get("negative", "")) if x)
        if style:
            from .. import taste
            negative = ", ".join(x for x in (negative, taste.negative_words(style)) if x)
        sizes = sizes_for(preset)
        shape = (p["shape"] if verbatim and verbatim.get("shape") in SIZES else None) or shape_of(question) or p["shape"]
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
        from .. import subjects
        learned = [sj for sj in subjects.matching(question, m) if sj["subject"].lower() not in col["blocked"]]
        for nm in subjects.ensure_for(question, m, getattr(self, "llm", None)):
            say(f"{nm} was learned for another kind of picture model; learning it for this one in the background "
                "(it'll be used in pictures once that finishes)")
        for sj in learned:
            say(f"using what I learned about {sj['subject']}")
            if prompt and sj["trigger"] not in prompt:
                prompt = f"{sj['trigger']} {sj['subject']}, " + prompt
        have = {sj["id"] for sj in learned}
        col_loras = [x for x in col["loras"] if x["id"] not in have]
        for t in col["triggers"]:
            if prompt and t.split()[0] not in prompt:
                prompt = f"{t}, " + prompt
        if col["faces"] and __import__("oracle.refpaint", fromlist=["x"]).usable(m) and not init_image:
            self.refs = list(col["faces"])
        style_lora = None
        if style:
            from .. import taste_train
            style_lora = taste_train.lora_for(style, m)
            if style_lora and prompt and style_lora["trigger"] not in prompt:
                prompt = f"{style_lora['trigger']} style, " + prompt
        return {"model_id": m["id"], "model": m["name"], "preset": m["preset"], "prompt": prompt, "negative": negative,
                "width": w, "height": h, "steps": base.get("steps") if same_model else preset["steps"],
                "cfg": base.get("cfg") if same_model else preset["cfg"],
                "sampler": base.get("sampler") if same_model else preset["sampler"],
                "clip_skip": base.get("clip_skip") if same_model else preset["clip_skip"],
                "seed": None, "batch": (__import__("oracle.taste", fromlist=["x"]).settings()["variants"] if style else 1), "loras": ([x for x in (base.get("loras", []) if same_model else []) if x.get("id") != (style_lora or {}).get("id")]
                          + ([{k: style_lora[k] for k in ("id", "name", "weight")}] if style_lora else [])
                          + [{k: sj[k] for k in ("id", "name", "weight")} for sj in learned
                             if sj["id"] not in [x.get("id") for x in base.get("loras", [])]]
                          + [x for x in col_loras if x["id"] not in [y.get("id") for y in base.get("loras", [])]]),
                "strength": strength, "init_image": init_image, "expanded": p["expanded"], "question": question,
                "fix_faces": _defaults()["fix_faces"], "upscale": _defaults()["upscale"], "style_profile": style["name"] if style else "",
                "style_id": style["id"] if style else "",
                "refs": (list(getattr(self, "refs", []) or []) if __import__("oracle.refpaint", fromlist=["x"]).usable(m)
                         and not init_image else []),
                "ref_face": bool(col["faces"]),
                "ref_strength": __import__("oracle.refpaint", fromlist=["x"]).DEFAULT_STRENGTH}

    def paint(self, st: dict, on_status=None, on_image=None) -> Answer:
        """Paint from (possibly user-edited) studio settings."""
        from .. import imagemodels
        g = imagegen.gpu()
        batch = max(1, min(int(st.get("batch") or 1), 4))
        trace = [f"Image model: {st.get('model', st.get('model_id'))} ({imagemodels.PRESETS.get(st.get('preset'), {}).get('label', '')})"
                 f" · {st['width']}×{st['height']} · {st['steps']} steps · CFG {st['cfg']} · {st['sampler']}"
                 + (f" · CLIP skip {st['clip_skip']}" if st.get("clip_skip") else "") + f" · on {g.get('name')}",
                 ("Prompt written by the language model:\n" if st.get("expanded") else "Prompt:\n") + st["prompt"],
                 "Avoiding: " + st["negative"]]
        if st.get("style_profile"):
            trace.append(f"Followed your learned style “{st['style_profile']}” (Settings → Taste engine).")
        if st.get("loras"):
            trace.append("LoRAs: " + ", ".join(f"{l.get('name', l['id'])} ×{l.get('weight', 0.8)}" for l in st["loras"]))
        if st.get("init_image"):
            trace.append(f"Restyling your picture (strength {st['strength']}: 0 keeps it, 1 ignores it)")
        images, settings = [], None
        seed = st.get("seed")
        from .. import peers
        import threading
        talk = threading.Lock()  # pictures made on other computers report progress from their own threads
        cur = {"st": st}

        def sayer(i):
            def say(msg):
                if on_status:
                    with talk:
                        on_status(f"image {i + 1} of {batch} · {msg}" if batch > 1 else msg)
            return say

        def make(i):
            st, say = cur["st"], sayer(i)
            img = None
            if st.get("refs"):
                from .. import refpaint
                try:
                    img = refpaint.generate(st["prompt"], st["negative"], st["refs"], st["width"], st["height"],
                                            seed=(int(seed) + i) if seed not in (None, "", -1) else None,
                                            model_id=st["model_id"], steps=st["steps"], cfg=st["cfg"],
                                            strength=st.get("ref_strength", refpaint.DEFAULT_STRENGTH),
                                            loras=st.get("loras"), progress=say, face=bool(st.get("ref_face")))
                    if i == 0:
                        trace.append(f"Painted from {len(st['refs'])} {'face ' if st.get('ref_face') else ''}reference picture(s) with IP-Adapter "
                                     f"(strength {st.get('ref_strength', refpaint.DEFAULT_STRENGTH)}).")
                except Exception as e:
                    if i == 0:
                        trace.append(f"Couldn't paint from the reference pictures ({str(e)[:200]}); "
                                     "used the written notes instead.")
                    cur["st"] = st = dict(st, refs=[])
            if img is None:
                img = imagegen.generate(st["prompt"], st["negative"], st["width"], st["height"],
                                        seed=(int(seed) + i) if seed not in (None, "", -1) else None, progress=say,
                                        init_image=st.get("init_image"), strength=st.get("strength", 0.6),
                                        model_id=st["model_id"], steps=st["steps"], cfg=st["cfg"], sampler=st["sampler"],
                                        clip_skip=st.get("clip_skip"), loras=st.get("loras"))
            return img

        def done(i, img):
            if img.get("finished"):  # the other computer fixed faces / upscaled it already
                path, extra = img["path"], dict(img.get("extra") or {})
                trace.extend(img.get("notes") or [])
            else:
                path, extra = self.finish(img["path"], cur["st"], img["settings"], sayer(i), trace)
            entry = dict({"file": path.replace("\\", "/").rsplit("/", 1)[-1], "seed": img["seed"],
                          "seconds": img["seconds"]}, **extra)
            if img["settings"].get("computer"):
                entry["computer"] = img["settings"]["computer"]
            entry["_settings"] = img["settings"]
            if on_image:
                on_image(dict((k, v) for k, v in entry.items() if k != "_settings"))
            return entry

        def talk_plain(msg):
            if on_status:
                with talk:
                    on_status(msg)

        ff = st.get("fix_faces")
        opts = {"fix_faces": bool(_defaults()["fix_faces"] if ff is None else ff),
                "upscale": int(st.get("upscale") or 0) if int(st.get("upscale") or 0) in (2, 4) else 0}
        try:
            m = imagemodels.get(st["model_id"])
        except Exception:
            m = None
        share = batch > 1 and m is not None and not st.get("refs")
        with peers.finishing(opts):
            got = peers.spread(batch, make, done, "image",
                               {"loras": st.get("loras") or [], "model_id": st["model_id"]} if share else None,
                               m if share else None, talk_plain) if share else \
                  peers.spread(batch, make, done)
        errors = [r for r in got if isinstance(r, BaseException)]
        images = [r for r in got if not isinstance(r, BaseException)]
        if not images:
            e = errors[0] if errors else RuntimeError("nothing was painted")
            return Answer(f"I couldn't paint that: {e}", "image", 0.0, trace, meta={"kind": "unknown"})
        if errors:
            trace.append(f"Made {len(images)} of {batch} image(s); the rest failed: {errors[0]}")
        settings = images[0].pop("_settings")
        for x in images[1:]:
            x.pop("_settings", None)
        where = sorted({x["computer"] for x in images if x.get("computer")})
        if where and len(images) == 1:
            trace.append(f"Painted on {where[0]}.")
        elif where:
            trace.append(f"Shared the work: {sum(1 for x in images if x.get('computer'))} painted on "
                         + ", ".join(where) + f", {sum(1 for x in images if not x.get('computer'))} here.")
        trace.append("Painted " + ", ".join(f"seed {x['seed']} in {x['seconds']} s" for x in images) + ".")
        studio = {k: v for k, v in st.items() if k not in ("init_image", "expanded")}
        studio.update(model=settings["model"], loras=settings["loras"], seed=images[0]["seed"])
        meta = {"kind": "image", "prompt": st["prompt"], "negative": st["negative"],
                "width": settings["width"], "height": settings["height"], "images": images, "settings": studio}
        if st.get("style_id"):
            meta["style"] = {"id": st["style_id"], "name": st.get("style_profile", "")}
        return Answer(st["prompt"], f"image:{settings['model']}", 0.9, trace, format="image", meta=meta)

    @staticmethod
    def finish(path, st, settings, say, trace) -> tuple:
        """Fix faces (automatic when the prompt has people in it) and upscale, as the settings ask."""
        from .. import enhance
        extra = {}
        ff = st.get("fix_faces")
        if ff is None:
            ff = _defaults()["fix_faces"]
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

    def solve(self, question, on_status=None, init_image=None, model_id=None, base=None, revise=False,
              verbatim: dict | None = None) -> Answer:
        try:
            st = self.plan(question, on_status, init_image, model_id, base, revise=revise,
                           **({"verbatim": verbatim} if verbatim else {}))
        except Exception as e:
            return Answer(f"I couldn't paint that: {e}", "image", 0.0, [], meta={"kind": "unknown"})
        a = self.paint(st, on_status)
        if st.get("style_id") and a.meta.get("images"):
            a = self.critic(st, a, on_status)
        return a

    def critic(self, st: dict, a: Answer, on_status=None) -> Answer:
        """Score the results against the learned style; if the best one misses, paint once more with the critic's
        fixes and keep whichever matches better."""
        from .. import taste
        style = taste.load(st["style_id"])
        if not style or not taste.settings()["critic"]:
            return a
        say = on_status or (lambda m: None)
        say("checking the result against your style")
        files = a.meta["images"]
        verdicts = []
        for img in files:
            try:
                v = taste.critique(style, imagegen.images_dir() / img["file"], self.llm)
            except Exception:
                continue
            img["style_score"] = v["score"]
            verdicts.append((v["score"], img, v))
        if not verdicts:
            return a
        verdicts.sort(key=lambda x: -x[0])
        best, _, v = verdicts[0]
        if best >= taste.PASS or not v["fixes"]:
            a.reasoning.append(f"Style check: {best}/100 against “{style['name']}”"
                               + (" (best of the variants)." if len(files) > 1 else "."))
            return a
        say("the critic asked for another try")
        retry = dict(st, prompt=st["prompt"] + ", " + ", ".join(dict.fromkeys(v["fixes"]))[:400], seed=None, batch=1)
        b = self.paint(retry, on_status)
        if not b.meta.get("images"):
            a.reasoning.append(f"Style check: {best}/100; another try failed, so kept the first.")
            return a
        try:
            v2 = taste.critique(style, imagegen.images_dir() / b.meta["images"][0]["file"], self.llm)
        except Exception:
            v2 = {"score": 0}
        b.meta["images"][0]["style_score"] = v2["score"]
        note = (f"Style check: the first try scored {best}/100 against “{style['name']}” ("
                + "; ".join(v["issues"][:3]) + f"), so ORACLE painted again with: {', '.join(v['fixes'][:5])}. "
                f"The new one scored {v2['score']}/100")
        if v2["score"] > best:
            b.meta["images"] += [x for x in files]  # the better one first, the others still there to pick from
            b.reasoning = a.reasoning + b.reasoning[-1:] + [note + ", so it's shown first."]
            return b
        a.meta["images"] = [x[1] for x in verdicts] + b.meta["images"]
        a.reasoning.append(note + ", so the first stays first.")
        return a


# ---------------------------------------------------------------- editing existing photos

_EDIT = re.compile(
    r"\b(change|replace|swap|switch|remove|erase|get rid of|take out|add|put|place|insert|give (him|her|them|it)|"
    r"(make|have) (him|her|them|the \w+) wear|wear(ing)?|dress(ed)? (him|her|them)|recolou?r|"
    r"background|backdrop|outfit|clothes|clothing|shirt|jacket|dress|hat|hair ?colou?r|hairstyle|"
    r"(make|turn) (the|his|her|their) \w+( \w+)? (red|blue|green|black|white|gold|pink|purple|yellow|orange|brown|grey|gray))\b",
    re.I)
_RESTYLE = re.compile(r"\b(in the style of|as an? [\w -]{0,20}(painting|sketch|drawing|illustration|render)|watercolou?r|"
                      r"oil painting|anime|pixel art|cartoon|claymation|line art|restyle|reimagine)\b", re.I)

EDIT_SYSTEM = """You turn a user's request to change a photo into one instruction for an image-editing model (FLUX Kontext).
Kontext follows short, direct commands and ignores vague ones, so:
- start with an action verb and the change itself ("Change the sky to a stormy sunset", "Replace the red car with a
  black motorbike", "Give the man a full beard"), naming exactly what changes and what it becomes, with concrete
  visual detail (colours, materials, style);
- then at most ONE short clause keeping the person's face and identity, only if there is a person and the user didn't
  ask to change them. Don't list everything that stays the same.
Max 40 words. Reply with JSON only: {"instruction": "..."}"""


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
                from . import refused
                if isinstance(text, str) and len(text) > 8 and not refused(text):
                    return text.strip(), True
            except Exception:
                pass
        return q[:1].upper() + q[1:] + ".", False

    def _answer(self, img, prompt, trace, source, extra=None) -> Answer:
        name = img["path"].replace("\\", "/").rsplit("/", 1)[-1]
        st = dict(img["settings"], source=Path_name(source), **(extra or {}))
        trace.append(f"Done in {img['seconds']} s (seed {img['seed']}).")
        return Answer(prompt, f"image-edit:{st.get('model', '')}", 0.85, trace, format="image",
                      meta={"kind": "image", "prompt": prompt, "negative": st.get("negative", ""),
                            "width": st["width"], "height": st["height"],
                            "images": [{"file": name, "seed": img["seed"], "seconds": img["seconds"]}],
                            "edit": st})

    def solve(self, question, image, on_status=None, base=None, seed=None, steps=None, guidance=None,
              quality=None) -> Answer:
        from .. import imageedit
        say = on_status or (lambda m: None)
        say("working out the edit")
        text, expanded = self.instruction(question)
        trace = [("Edit instruction written by the language model:\n" if expanded else "Edit instruction:\n") + text,
                 f"Editing with {imageedit.kontext()['name']} (keeps everything you didn't ask to change)"]
        try:
            plain = re.sub(r"^\s*(please\s+)?(can you\s+|could you\s+)?", "", question.strip(), flags=re.I).rstrip("?.")
            img = imageedit.edit(__import__("pathlib").Path(image), text, seed=seed, steps=steps, guidance=guidance,
                                 progress=on_status, retry_instruction=plain[:1].upper() + plain[1:] + ".",
                                 quality=quality)
        except Exception as e:
            return Answer(f"I couldn't edit that photo: {e}", "image-edit", 0.0, trace, meta={"kind": "unknown"})
        if img.get("retried"):
            trace.append("The first try came back almost unchanged, so I ran it again with a stronger push.")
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


_COMBINE = re.compile(r"\b(combine|merge|composite|blend|mash ?up|fuse|join|together|into one|in one (photo|picture|image)|"
                      r"same (photo|picture|image|scene|frame)|group (photo|shot)|put (him|her|them|us|me|the \w+)|"
                      r"place (him|her|them|us|me|the \w+)|add (him|her|them|us|me|the \w+)|with (him|her|them)|"
                      r"swap|replace|collage|side by side|before and after|grid|mood ?board)\b", re.I)
_COLLAGE = re.compile(r"\b(collage|side by side|before and after|grid|mood ?board|photo board|contact sheet)\b", re.I)


def wants_combine(question: str) -> bool:
    return bool(_COMBINE.search(question or ""))


DIRECTOR_SYSTEM = """You are an award-winning photo editor and art director combining several photos into ONE new image
with FLUX Kontext. The photos are given to the model side by side, in order: image 1 is the leftmost, then image 2, and
so on. You are told what each photo contains and what the user wants.

Decide, like a professional:
- what to take from each photo (people, objects, the setting, a style) and what to leave out;
- the composition: where each element sits, scale and perspective that make physical sense, a clear focal point,
  rule of thirds or strong symmetry, breathing room; people interacting naturally if there are several;
- integration: one consistent light direction and colour temperature, matching shadows and reflections, matching
  grain, sharpness and depth of field, a unified colour grade with tasteful artistic flair that fits the request;
- what must stay exactly the same: every person's face and identity, hairstyle, skin tone, distinctive clothing,
  logos/text on objects, unless the user asked otherwise.

Write the Kontext instruction as one rich paragraph (60-120 words) that refers to the sources as "the person in the
first image", "the dog from the second image", "the beach from the third image" etc., and describes the finished
picture concretely. Do NOT mention side-by-side panels in the result: the result is one seamless picture.

Reply with JSON only:
{"aspect": "landscape|portrait|square|wide", "instruction": "...",
 "must_include": ["short names of every element that must appear, e.g. 'the woman in the red coat', 'the golden retriever'"],
 "plan": "two sentences on the creative choices"}"""

THUMBNAIL_BRIEF = """
THIS PICTURE BECOMES A YOUTUBE THUMBNAIL (16:9). The sources are usually game screenshots. Design for a tiny phone
screen: one big, instantly readable focal subject (a character, boss, vehicle or moment) filling a good part of the
frame; dramatic, high-contrast cinematic lighting; rich saturated colour; clear depth (sharp subject, softer
background); energy and tension that make people click. Keep the game's own look: its art style, characters,
gear, colours and world, so viewers recognise the game. Keep ONE side (the left or right third) calmer and darker
for a big title that is added afterwards. Paint NO text, letters, logos, UI, HUD, health bars, menus or watermarks
(ignore any words the user wants on the thumbnail: they're set later). Aspect must be "wide"."""

CHECK_SYSTEM = """You check a finished composite against a list of things that must appear in it. Reply with JSON only:
{"missing": ["items from the list that are absent or unrecognisable"], "problems": ["obvious visual errors: duplicated
people, panels or seams, extra limbs, mismatched lighting"]}"""


class CombineSolver(EditSolver):
    """Several photos -> one picture, planned like an art director and painted by FLUX Kontext
    (or laid out as a collage when that's what was asked)."""
    name = "image-combine"

    def _see(self, images, say) -> list:
        from .vision import VisionSolver
        out = []
        try:
            v = VisionSolver(self.llm)
            for i, p in enumerate(images, 1):
                say(f"studying photo {i} of {len(images)}")
                out.append(v.describe([{"kind": "image", "path": Path(p), "name": Path(p).name}], say,
                                      ask="Describe this photo for a photo editor in 3-4 sentences: the main subjects "
                                          "(people: apparent age, hair, clothing, pose), the setting, the light "
                                          "(direction, warmth, time of day), the camera angle, and the style.").strip())
        except Exception:
            return []
        return out

    def plan(self, question, images, say, purpose: str | None = None) -> dict:
        seen = self._see(images, say) if self.llm is not None and self.llm.available() else []
        listing = "\n".join(f"Image {i}: {d}" for i, d in enumerate(seen, 1)) or \
            "\n".join(f"Image {i}: (not described)" for i in range(1, len(images) + 1))
        plan = {}
        if self.llm is not None and self.llm.available():
            say("planning the composition")
            try:
                from .. import taste
                style = taste.for_request(question)
                plan["style_profile"] = style["name"] if style else ""
                raw = self.llm.generate(f"User's request: {question}\n\nThe photos:\n{listing}"
                                        + ("\n\n" + taste.brief(style) if style else ""),
                                        system=DIRECTOR_SYSTEM + (THUMBNAIL_BRIEF if purpose else ""), temperature=0.5)
                m = re.search(r"\{.*\}", raw, re.S)
                plan = dict(json.loads(m.group(0)) if m else {}, style_profile=plan.get("style_profile", ""))
            except Exception:
                plan = {}
        if not isinstance(plan.get("instruction"), str) or len(plan["instruction"]) < 20:
            n = len(images)
            plan["instruction"] = (f"Combine the {n} images into one seamless, professionally composed photograph: "
                                   f"{question.strip().rstrip('.')}. Match the lighting, colour and perspective so "
                                   "everything looks like it was photographed together, and keep every person's face "
                                   "and identity exactly the same.")
        plan.setdefault("aspect", "landscape")
        plan.setdefault("must_include", [])
        plan["seen"] = seen
        return plan

    def _check(self, path, must, say) -> dict:
        if not must or self.llm is None or not self.llm.available():
            return {}
        from .vision import VisionSolver
        try:
            say("checking the result")
            raw = VisionSolver(self.llm).describe([{"kind": "image", "path": Path(path), "name": Path(path).name}], say,
                                                  ask=CHECK_SYSTEM + "\n\nMust appear: " + json.dumps(must))
            m = re.search(r"\{.*\}", raw, re.S)
            return json.loads(m.group(0)) if m else {}
        except Exception:
            return {}

    def solve(self, question, images, on_status=None, base=None, seed=None, steps=None, guidance=None,
              purpose: str | None = None) -> Answer:
        """purpose: "youtube" (or another graphic format) when the picture becomes a thumbnail/poster."""
        from .. import imageedit, imagegen
        say = on_status or (lambda m: None)
        images = [str(p) for p in images][:4]
        if _COLLAGE.search(question) and not purpose:
            say("laying out the collage")
            title = ""
            m = re.search(r"(?:titled|called|title|caption)\s+[\"“']([^\"”']{1,60})", question, re.I)
            if m:
                title = m.group(1)
            dark = bool(re.search(r"\b(dark|black|night|moody)\b", question, re.I))
            aspect = "portrait" if re.search(r"\b(portrait|vertical|story|phone)\b", question, re.I) else "landscape"
            dest = imagegen.images_dir() / f"oracle-collage-{time.strftime('%Y%m%d-%H%M%S')}.png"
            try:
                imageedit.collage(images, dest, title, "dark" if dark else "light", aspect)
            except Exception as e:
                return Answer(f"I couldn't make the collage: {e}", "image-combine", 0.0, [], meta={"kind": "unknown"})
            from PIL import Image
            w, h = Image.open(dest).size
            return Answer(question, "image-combine", 0.9, [f"Collage of {len(images)} photos, laid out in justified rows "
                                                          "with even gutters (nothing repainted)."], format="image",
                          meta={"kind": "image", "prompt": question, "negative": "", "width": w, "height": h,
                                "images": [{"file": dest.name, "seed": None, "seconds": 0}],
                                "edit": {"mode": "collage", "question": question, "width": w, "height": h}})
        plan = self.plan(question, images, say, purpose)
        if purpose:
            plan["aspect"] = {"youtube": "wide", "channel": "wide", "poster": "portrait", "cover": "square"}.get(purpose,
                                                                                                             "wide")
            if not plan.get("instruction", "").lower().count("no text"):
                plan["instruction"] += " No text, logos or game UI anywhere in the picture."
        trace = [f"Combining {len(images)} photos with {imageedit.kontext()['name']}."]
        if plan["seen"]:
            trace.append("What's in each photo:\n" + "\n".join(f"{i}. {d}" for i, d in enumerate(plan["seen"], 1)))
        if plan.get("plan"):
            trace.append("Creative plan: " + str(plan["plan"]))
        trace.append("Instruction for the editor:\n" + plan["instruction"])
        text, img = plan["instruction"], None
        for attempt in range(2):
            say("painting the combined picture" + (" (second try)" if attempt else ""))
            try:
                img = imageedit.compose(images, text, plan["aspect"], seed=seed, steps=steps, guidance=guidance,
                                        progress=on_status)
            except Exception as e:
                return Answer(f"I couldn't combine those photos: {e}", "image-combine", 0.0, trace,
                              meta={"kind": "unknown"})
            verdict = self._check(img["path"], plan["must_include"], say)
            missing, problems = verdict.get("missing") or [], verdict.get("problems") or []
            if not missing and not problems:
                if verdict:
                    trace.append("Checked: everything planned is in the picture.")
                break
            trace.append(f"Check after try {attempt + 1}: " + "; ".join(
                [f"missing {', '.join(map(str, missing))}"] * bool(missing) + [", ".join(map(str, problems))] * bool(problems)))
            if attempt == 0:
                text = plan["instruction"] + " Make sure the picture clearly includes " + ", ".join(
                    map(str, plan["must_include"])) + ". One seamless photograph, no panels, no duplicated people."
                seed = None
        return self._answer(img, text, trace, images[0], {"question": question, "sources": [Path_name(p) for p in images],
                                                          "mode": "combine"})


def Path_name(p) -> str:
    return str(p).replace("\\", "/").rsplit("/", 1)[-1]


CLONE_SEE = """You are a character continuity supervisor. Study the MAIN subject of this picture (the person, character,
creature or object the picture is about) so it can be redrawn in a new scene with zero changes to its design.
Reply with JSON only:
{"subject": "short name, e.g. 'armoured soldier', 'woman with red hair', 'golden retriever'",
 "details": ["8-16 precise identifying details: face/helmet, hair, exact colours, armour/clothing pieces, markings,
              insignia, decals, damage, accessories, weapons, build and proportions, art style/medium"],
 "style": "photo / 3D render / game screenshot / illustration… and its look"}"""


class CloneSolver(EditSolver):
    """The exact subject of a picture, redrawn doing something new (Qwen-Image-Edit, else FLUX Kontext)."""
    name = "image-clone"
    _check = CombineSolver._check

    def study(self, image, say) -> dict:
        if self.llm is None or not self.llm.available():
            return {}
        from .vision import VisionSolver
        try:
            say("studying the subject")
            raw = VisionSolver(self.llm).describe([{"kind": "image", "path": Path(image), "name": Path(image).name}],
                                                  say, ask=CLONE_SEE)
            m = re.search(r"\{.*\}", raw or "", re.S)
            d = json.loads(m.group(0)) if m else {}
        except Exception:
            return {}
        det = [str(x).strip() for x in d.get("details") or [] if str(x).strip()][:16]
        return {"subject": str(d.get("subject") or "").strip()[:80], "details": det, "style": str(d.get("style") or "")[:160]}

    @staticmethod
    def instruction(question: str, seen: dict) -> str:
        who = seen.get("subject") or "main subject"
        text = (f"Take the exact same {who} from the reference image - the very same individual, not a lookalike - and "
                f"show them in a completely new picture: {question.strip().rstrip('.')}. ")
        if seen.get("details"):
            text += "Keep every identifying detail identical: " + "; ".join(seen["details"]) + ". "
        text += ("Do not change the design, colours, markings, materials, proportions or face in any way; only the pose, "
                 "action, setting, camera and lighting change as described. ")
        if seen.get("style"):
            text += f"Same rendering style as the reference: {seen['style']}. "
        return text + "One single coherent image, no panels, no copies of the subject."

    FACE = ("The person is the exact individual shown in the reference photos - the very same face, not a lookalike: "
            "identical face shape, eyes, brows, nose, mouth, jaw, skin tone and texture, hairline, age and every mark. "
            "Paint a brand-new photograph, not a copy of the reference: {scene}. {style}One person, sharp focus on the "
            "eyes, natural skin texture.")

    def solve_face(self, question, image, face, tries, say, on_status, seed, portrait, square, seen) -> Answer | None:
        """A person: the face crop and the whole photo go in as references; several tries, kept by face match."""
        from .. import imageedit, qwenedit, sketch
        import random as _r
        scene = question.strip().rstrip(".") or "a natural, photorealistic portrait photo"
        style = f"Style: {seen['style']}. " if seen.get("style") and not re.search(r"\b(style|painting|anime|cartoon|illustration|render)\b", question, re.I) else ""
        text = self.FACE.format(scene=scene, style=style)
        if seen.get("details"):
            text += " Identifying details to keep: " + "; ".join(seen["details"][:10]) + "."
        fmt = "poster" if portrait else "square" if square else "wide"
        size = {"poster": (832, 1216), "square": (1024, 1024), "wide": (1216, 832)}[fmt]
        refs = [str(face), str(image)]
        engines = ([("qwen", qwenedit.NAME)] if qwenedit.usable() else []) + [("kontext", imageedit.kontext()["name"])]
        trace = [f"Cloning the face: the face close-up and the whole photo go straight into the model as references "
                 f"({tries} tr{'y' if tries == 1 else 'ies'}, each scored by face recognition against your photo).",
                 "Instruction:\n" + text]
        shots, errs = [], []
        base = int(seed) if seed not in (None, "", -1) else _r.randint(1, 2**31 - 1)
        for eng, name in engines:
            for j in range(tries):
                say(f"painting clone {j + 1} of {tries} with {name}")
                try:
                    if eng == "qwen":
                        img = qwenedit.remix(refs, text, fmt, seed=base + j, progress=on_status)
                    else:
                        img = imageedit.multi_ref(refs, text, *size, seed=base + j, progress=on_status)
                except Exception as e:
                    if e.__class__.__name__ == "Cancelled":
                        raise
                    errs.append(f"{name}: {str(e)[:200]}")
                    break
                if sketch.is_copy(img["path"], [image, face]):
                    trace.append(f"Try {j + 1} came back as a copy of your photo; discarded.")
                    continue
                img.setdefault("settings", {}).update(model=name)
                shots.append(img)
            if shots:
                break
        if not shots:
            return Answer("I couldn't clone that face: " + ("; ".join(errs) or "every try came back as a copy of the photo"),
                          self.name, 0.0, trace, meta={"kind": "unknown"})
        say("matching the faces")
        scores = sketch.likeness(face, [x["path"] for x in shots], on_status) or [None] * len(shots)
        k = max(range(len(shots)), key=lambda n: scores[n] if scores[n] is not None else -1)
        trace += [f"Try {n + 1} (seed {x['seed']}): " + (f"face match {scores[n]:g}/10" if scores[n] is not None
                  else "face match not measured") + (" ← kept" if n == k else "") for n, x in enumerate(shots)]
        for n, x in enumerate(shots):
            if n != k:
                Path(x["path"]).unlink(missing_ok=True)
        img = shots[k]
        img["settings"].setdefault("width", size[0])
        img["settings"].setdefault("height", size[1])
        a = self._answer(img, text, trace, image, {"question": question, "mode": "clone",
                                                    "clone_source": Path_name(image), "likeness": scores[k]})
        if scores[k] is not None:
            a.answer = (f"**Face match: {scores[k]:g}/10** (best of {len(shots)}; 6+ is usually recognisably the same "
                        f"person)\n\n") + a.answer
        return a

    def solve(self, question, image, on_status=None, seed=None, tries: int = 3) -> Answer:
        from .. import imageedit, qwenedit, sketch
        say = on_status or (lambda m: None)
        src = Path(image)
        if src.parent.resolve() != imagegen.images_dir().resolve():  # keep the original so later clones start from it
            import shutil
            keep = imagegen.images_dir() / f"oracle-clone-source-{time.strftime('%Y%m%d-%H%M%S')}{src.suffix.lower() or '.png'}"
            try:
                shutil.copyfile(src, keep)
                image = str(keep)
            except OSError:
                pass
        say("looking for a face")
        face = sketch.face_crop(Path(image), on_status)
        is_face = str(face) != str(image)
        seen = self.study(image, say)
        text = self.instruction(question, seen)
        portrait = bool(re.search(r"\b(portrait|vertical|full[- ]body|standing|phone|story)\b", question, re.I))
        square = bool(re.search(r"\b(square|avatar|profile pic)\b", question, re.I))
        if is_face:
            return self.solve_face(question, image, face, max(1, tries), say, on_status, seed,
                                   portrait or not square, square, seen)
        use_qwen = qwenedit.usable()
        engine = qwenedit.NAME if use_qwen else imageedit.kontext()["name"]
        trace = [f"Cloning the subject with {engine} (the photo is passed in as a reference, not just described)."]
        if seen.get("details"):
            trace.append(f"Locked details of the {seen.get('subject') or 'subject'}:\n- " + "\n- ".join(seen["details"]))
        trace.append("Instruction:\n" + text)
        img = None
        for attempt in range(2):
            say("painting the clone" + (" (second try)" if attempt else ""))
            try:
                if use_qwen:
                    img = qwenedit.remix([image], text, "poster" if portrait else "square" if square else "wide",
                                         seed=seed, progress=on_status)
                    img["settings"].update(mode="clone")
                else:
                    img = imageedit.compose([image], text, "portrait" if portrait else "square" if square else "landscape",
                                            seed=seed, progress=on_status)
            except Exception as e:
                return Answer(f"I couldn't clone that subject: {e}", self.name, 0.0, trace, meta={"kind": "unknown"})
            verdict = self._check(img["path"], seen.get("details", [])[:8], say) if seen.get("details") else {}
            missing = verdict.get("missing") or []
            if not missing:
                if verdict:
                    trace.append("Checked against the original: the identifying details are there.")
                break
            trace.append(f"Check after try {attempt + 1}: drifted on {', '.join(map(str, missing))}")
            if attempt == 0:
                text += " Pay special attention to keeping: " + ", ".join(map(str, missing)) + "."
                seed = None
        return self._answer(img, text, trace, image, {"question": question, "mode": "clone",
                                                       "clone_source": Path_name(image)})
