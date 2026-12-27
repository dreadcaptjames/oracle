"""Core orchestration: route a question through every solver, rank answers."""
from __future__ import annotations

import re

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Answer:
    answer: str
    solver: str
    confidence: float  # 0..1
    reasoning: List[str] = field(default_factory=list)
    format: str = "text"          # "text" (math-prettified) or "markdown" (code; shown verbatim)
    meta: dict = field(default_factory=dict)  # e.g. {"kind": "tested", "tests": "5/5"}

    def __str__(self) -> str:
        return self.answer


class Solver:
    """Base class. `solve` returns an Answer or None if not applicable."""
    name = "base"

    def solve(self, question: str) -> Optional[Answer]:  # pragma: no cover
        raise NotImplementedError


class Oracle:
    def __init__(self, use_llm: bool = True, llm_model: Optional[str] = None,
                 samples: int = 3, auto_setup: bool = True, web: Optional[bool] = None):
        from . import search
        self.web = search.enabled() if web is None else web
        from . import setup
        self.auto_setup = auto_setup and setup.enabled()
        if self.auto_setup:
            setup.ensure_packages({"sympy": "sympy>=1.12"})
        from .solvers import default_solvers
        self.solvers: List[Solver] = default_solvers()
        self.llm = None
        if use_llm:
            from .solvers.llm import LocalLLMSolver
            self.llm = LocalLLMSolver(model=llm_model, samples=samples)

    def candidates(self, question: str) -> List[Answer]:
        out: List[Answer] = []
        for s in self.solvers:
            try:
                a = s.solve(question)
            except Exception as e:  # a solver failing must never sink the oracle
                a = None
                _ = e
            if a is not None:
                out.append(a)
        out.sort(key=lambda a: a.confidence, reverse=True)
        return out

    def coding_model(self, on_status=None):
        """The coding model (fetched if needed), else the general model; None if no model can run."""
        import os
        from . import setup
        model = os.environ.get("ORACLE_CODE_MODEL") or setup.recommended_code_model()
        if self.auto_setup:
            if not setup.ensure_llm(model, on_status):
                model = self.llm.model  # coding model unavailable: use the general one
                setup.ensure_llm(model, on_status)
        elif not (self.llm.available() and setup.has_model(model)):
            model = self.llm.model
        return model if self.llm.available() else None

    def _no_model(self, what):
        return Answer(f"I can't {what} without the local model, and it isn't available.",
                      solver="none", confidence=0.0,
                      reasoning=["Run `oracle setup` to see why the local model could not start."])

    def _research(self, question, on_status):
        """Web sources for an open question, or (None, note) when search is skipped or fails."""
        from . import search
        given = list(dict.fromkeys(u.rstrip(".,;:!?") for u in search.URL_IN_TEXT.findall(question)))[:3]
        if given:  # pages the user pasted come first, read in full (the parts that matter for the question)
            return self._given_pages(question, given, on_status)
        if not search.needs_search(question):
            return None, None
        c = self.candidates(question)
        if c and c[0].confidence >= 0.9:  # plain math/logic/units: nothing to look up
            return None, None
        try:
            from . import effort as eff, webanswer
            e = eff.get(getattr(self, "_effort", None))
            kind = webanswer.intent(question)
            self._web_kind = kind
            deep = kind in ("howto", "opinion")
            planner = None
            if e["name"] != "instant" and self.llm is not None and self.llm.available():
                from . import devices
                helper = devices.helper_model() or None
                planner = lambda p: self.llm.generate(p, system="You write web search queries.", temperature=0.2,
                                                      model=helper)
            found = search.research(question, on_status, n_results=e["web_results"] + (2 if deep else 0),
                                    n_read=e["web_read"] + (2 if deep else 1), llm=planner)
            self._search_log = found.get("log", [])
            rounds = {"instant": 0, "think": 2 if deep else 0, "deep": 3 if deep else 1}[e["name"]]
            if rounds and self.llm is not None and self.llm.available():
                found = webanswer.deepen(question, found, self.llm, rounds, on_status=on_status)
        except Exception as e:
            if on_status:
                on_status("web search unavailable; answering from the model's own knowledge")
            return None, f"Web search failed ({e}); answered from the model's own knowledge."
        n = len(found["sources"])
        read = sum(bool(s["text"]) for s in found["sources"])
        if found.get("rounds"):
            return found["sources"], (f"Searched {found['provider']}, then {found['rounds']} more round(s) of research "
                                      f"to fill gaps: {n} sources, read {read} pages.")
        qs = "; ".join(found.get("queries", [])[:4])
        return found["sources"], f"Searched {found['provider']} for: {qs} — {n} results, read {read} pages."

    def _given_pages(self, question, urls, on_status):
        from . import search
        ask = search.URL_IN_TEXT.sub(" ", question).strip()
        sources, failed = [], []
        for u in urls:
            if on_status:
                on_status(f"reading the page you gave: {search.domain(u)}")
            try:
                text = search.read(u, ask, 24000)
            except Exception:
                text = ""
            if text:
                sources.append({"n": len(sources) + 1, "title": f"The page you gave ({search.domain(u)})", "url": u,
                                "snippet": "", "text": text})
            else:
                failed.append(u)
        if len(ask.split()) >= 3 and search.needs_search(ask):
            try:
                more = search.research(ask, on_status, n_results=4, n_read=2)["sources"]
                for m in more:
                    if m["url"] not in urls:
                        sources.append(dict(m, n=len(sources) + 1))
            except Exception:
                pass
        note = f"Read {len(sources) - 0} source(s), starting with the page(s) you gave."
        if failed:
            note += " Couldn't open: " + ", ".join(failed) + "."
        return (sources or None), note

    def _model_for_effort(self, on_status):
        """The language model for this question's effort level (downloaded the first time it's used)."""
        from . import effort as eff, setup
        level = getattr(self, "_effort", eff.DEFAULT)
        base = getattr(self.llm, "model", None)
        want = eff.instant_model() if level == "instant" else eff.deep_model(base) if level == "deep" else base
        if want == base:
            return base
        try:
            if setup.has_model(want) or (self.auto_setup and setup.ensure_llm(want, on_status)):
                return want
        except Exception:
            pass
        if on_status:
            on_status(f"{want} isn't available; using {base}")
        return base

    def _code(self, question, on_token, on_status):
        from .solvers.code import CodeSolver
        model = self.coding_model(on_status)
        if not model:
            return self._no_model("write code")
        from . import effort as eff
        rounds = eff.get(getattr(self, "_effort", None))["code_rounds"]
        return CodeSolver(self.llm, model, rounds=rounds).solve(question, on_token=on_token, on_status=on_status)

    COMMANDS = ("image", "studio", "video", "slideshow", "animate", "edit", "song", "music", "thumbnail", "poster",
                "cover", "design", "game", "code", "search", "noweb", "write", "research", "library", "browse", "prompt", "clone", "cut", "sketch", "schedule", "watch")

    def _sketch(self, q, images, on_status):
        """Sketch artist: a face from an attached photo or a link -> a prompt that paints that face, checked against
        test paintings the way a witness checks a composite (sketch.py)."""
        from pathlib import Path as _P
        from . import sketch, imagegen, effort as eff, adult
        bad = lambda t: Answer(t, "command", 0.0, [], meta={"kind": "unknown"})
        url = sketch.find_url(q)
        hint = q.replace(url, "").strip() if url else q
        try:
            if images:
                src = _P(images[0])
            elif url:
                if on_status:
                    on_status("downloading the picture")
                src = sketch.fetch(url, imagegen.images_dir() / "work")
            else:
                return bad("Attach a photo of the person (📎), or paste a link to their picture after /sketch.")
        except ValueError as e:
            return bad(str(e))
        except Exception as e:
            return bad(f"I couldn't download that picture: {e}")
        level = getattr(self, "_effort", None) or eff.DEFAULT
        rounds, per_round = {"instant": (0, 1), "think": (3, 2)}.get(level, (4, 4))
        import shutil, time as _t
        from . import imagemodels
        keep = imagegen.images_dir() / f"oracle-sketch-source-{_t.strftime('%Y%m%d-%H%M%S')}{src.suffix.lower() or '.jpg'}"
        try:  # kept with the pictures so Likeness boost (/clone) can start from the real face
            if src.resolve().parent != imagegen.images_dir().resolve():
                shutil.copyfile(src, keep)
                src = keep
        except OSError:
            pass
        try:
            m = sketch.pick_model(imagemodels.listing())
        except Exception:
            m = {"id": None, "arch": "sdxl", "preset": "lightning"}
        sd = not sketch.long_prompt(m)
        if on_status:
            on_status(f"painting the drafts with {m.get('name') or 'the default model'}"
                      + ("" if m.get("installed", True) else " (it downloads once)"))
        fell = {}
        # FLUX/Qwen first; if the chosen one fails, the other long-prompt models, and SDXL only after all of them.
        try:
            lst = imagemodels.listing()
            chain = [m] + [x for k in sketch.LONG_PROMPT for x in lst.get("models", [])
                           if x["id"] == k and x["id"] != m.get("id")]
        except Exception:
            lst, chain = {}, [m]
        why = []

        def paint(prompt, negative, seed=None):
            while chain:
                cur = chain[0]
                long_ = sketch.long_prompt(cur)
                try:
                    return imagegen.generate(prompt if long_ else sketch.tighten(prompt, 70),
                                             negative or imagegen.DEFAULT_NEGATIVE, width=832, height=1024, seed=seed,
                                             model_id=cur.get("id"), progress=on_status)["path"]
                except Exception as e:
                    if e.__class__.__name__ == "Cancelled" or not long_:
                        raise
                    why.append(f"{cur.get('name') or cur.get('id')}: {str(e)[:200]}")
                    chain.pop(0)
                    if not chain:
                        fell["m"] = sketch.short_model(lst)
                        chain.append(fell["m"])
                    fell["why"] = "; ".join(why)
                    if on_status:
                        on_status(f"{cur.get('name')} couldn't paint ({str(e)[:160]}); trying "
                                  f"{chain[0].get('name') or 'SDXL'}")
            raise RuntimeError("no painter could run")

        try:
            r = sketch.run(src, self.llm, hint, rounds=rounds, paint=paint, on_status=on_status, per_round=per_round,
                           words=70 if sd else 0, weights=sd, deep=level != "instant")
        except adult.Refused as e:
            return bad(str(e))
        except ValueError as e:
            return bad(str(e))
        except Exception as e:
            if e.__class__.__name__ == "Cancelled":
                raise
            return bad(f"I couldn't sketch that face: {e}")
        lines = ["**Sketch artist's prompt** (paste after /image, or into the Image studio):", "",
                 "```", r["prompt"], "```"]
        if r["negative"]:
            lines += ["", "**Negative prompt:**", "", "```", r["negative"], "```"]
        if r["drafts"]:
            how = "face-recognition match" if r["scorer"] == "face" else "the vision model's judgement"
            lines += ["", f"**Likeness of the best draft:** {r['score']:g}/10 ({how}) after {len(r['drafts'])} draft(s)"
                      + (f", seed {r['seed']}" if r.get("seed") else "") + "."]
            if r["off"]:
                lines += ["Still not quite right: " + "; ".join(r["off"][:6])]
        if r.get("full_prompt") and r["full_prompt"] != r["prompt"]:
            lines += ["", "**Full forensic prompt** (every recorded detail, for FLUX or other long-prompt models):", "",
                      "```", r["full_prompt"], "```"]
        groups = {}
        for k, v in r["sheet"].items():
            g, _, f = k.partition(".")
            groups.setdefault(g if f else "overview", []).append((f or k, v))
        lines += ["", f"**Forensic dossier** ({len(r['sheet'])} recorded details):"]
        for g, items in groups.items():
            lines += ["", f"*{g.replace('_', ' ').capitalize()}*"] + [f"- **{f.replace('_', ' ')}:** {v}" for f, v in items]
        trace = [f"Round {d['round']}, seed {d['seed']}: likeness "
                 + (f"{d['score']:g}/10" if d["score"] is not None else "not measured (no face found)")
                 + (" — off: " + "; ".join(d["off"][:5]) if d["off"] else "") for d in r["drafts"]]
        used = chain[0] if chain else m
        trace.append(f"Drafts painted with {used.get('name') or used.get('id') or 'the default model'}."
                     + (f" Failed first: {fell['why']}" if fell else ""))
        if fell and "m" in fell:
            lines += ["", f"⚠️ No long-prompt model could run, so the drafts fell back to SDXL, which reads only ~70 "
                      f"words. Why: {fell['why']}"]
        elif fell:
            lines += ["", f"ℹ️ Drafts painted with {used.get('name')} after: {fell['why']}"]
        meta = {"kind": "prompt", "prompt": r["prompt"], "negative": r["negative"],
                "sketch": {"score": r["score"], "seed": r.get("seed"), "scorer": r["scorer"], "model": (chain[0] if chain else m).get("id"),
                           "face": _P(r["face"]).name, "source": src.name,
                           "full_prompt": r.get("full_prompt", ""), "full_negative": r.get("full_negative", "")},
                "edit": {"clone_source": src.name}}
        if r["best"]:
            meta["images"] = [{"file": _P(r["best"]).name}]
        return Answer("\n".join(lines), "vision", 0.8, trace, format="markdown", meta=meta)

    def _sketch_boost(self, history, on_status):
        """Likeness boost: the latest sketch's prompt + the real face (IP-Adapter Face) on its best seed."""
        from pathlib import Path as _P
        from . import sketch, imagegen, imagemodels, refpaint, effort as eff
        bad = lambda t: Answer(t, "command", 0.0, [], meta={"kind": "unknown"})
        sk = None
        for turn in reversed(history or []):
            m_ = turn.get("meta") or {}
            if m_.get("sketch"):
                sk = m_
                break
        if not sk:
            return bad("Run /sketch on a photo first, then use Likeness boost.")
        d = imagegen.images_dir()
        info = sk["sketch"]
        face = next((d / _P(str(f)).name for f in (info.get("face"), info.get("source"),
                                                   (sk.get("edit") or {}).get("clone_source"))
                     if f and (d / _P(str(f)).name).is_file()), None)
        if not face:
            return bad("The reference photo from that sketch is gone. Run /sketch on it again.")
        level = getattr(self, "_effort", None) or eff.DEFAULT
        tries = {"instant": 1, "think": 3}.get(level, 6)
        seed = int(info.get("seed") or 1)
        prompt, negative = sk.get("prompt") or "", sk.get("negative") or ""
        draft = next((d / _P(str(i.get("file", ""))).name for i in (sk.get("images") or [])
                      if (d / _P(str(i.get("file", ""))).name).is_file()), None)
        qwen_first = str(info.get("model") or "").startswith("qwen")
        say = on_status or (lambda m_: None)

        def via_flux():
            """FLUX: Kontext takes the best draft and the real face together and repaints the draft's face to match."""
            from . import imageedit
            desc = info.get("full_prompt") or prompt
            base = draft or face

            def paint_ref(p, n, s, guidance):
                return imageedit.multi_ref([str(base), str(face)], sketch.KONTEXT_BOOST.format(desc=sketch.unweight(desc)),
                                           832, 1024, seed=s, guidance=guidance, progress=on_status)["path"]
            r = sketch.boost(face, desc, negative, paint_ref, seed, tries=tries, on_status=on_status,
                             strengths=(2.5, 3.5, 4.5), copies=[face, draft])
            r["how"] = (f"FLUX Kontext painted a new portrait from the real photo and the best draft as separate references (guidance {r['strength']}), "
                        f"seed {r['seed']}")
            return r, {"name": "FLUX.1 Kontext"}

        def via_qwen():
            """Qwen-Image-Edit: the best draft and the real face as two references, with the full dossier."""
            from . import qwenedit
            desc = info.get("full_prompt") or prompt
            base = draft or face

            def paint_ref(p, n, s, _):
                return qwenedit.remix([str(base), str(face)], sketch.QWEN_BOOST.format(desc=sketch.unweight(desc)),
                                      fmt="poster", seed=s, progress=on_status)["path"]
            r = sketch.boost(face, desc, negative, paint_ref, seed, tries=tries, on_status=on_status, strengths=("-",),
                             copies=[face, draft])
            r["how"] = f"Qwen-Image-Edit painted a new portrait from the real photo and the best draft as separate references, seed {r['seed']}"
            return r, {"name": "Qwen-Image-Edit"}

        def via_sdxl():
            try:
                m = sketch.sdxl_model(imagemodels.listing())
            except Exception:
                m = {"id": None, "arch": "sdxl", "preset": "lightning"}
            pr = prompt if m.get("id") == info.get("model") else sketch.tighten(prompt, 70)

            def paint_ref(p, n, s, strength):
                return refpaint.generate(p, n or imagegen.DEFAULT_NEGATIVE, [str(face)], width=832, height=1024, seed=s,
                                         model_id=m.get("id"), strength=strength, progress=on_status, face=True)["path"]
            r = sketch.boost(face, pr, negative, paint_ref, seed, tries=tries, on_status=on_status, copies=[face, draft])
            r["how"] = (f"Painted from the sketch's prompt with the real face fed into the model (IP-Adapter Face, "
                        f"strength {r['strength']}), seed {r['seed']}")
            return r, m

        # FLUX and Qwen read the whole forensic prompt; SDXL (77 tokens) is only the last resort.
        order = (via_qwen, via_flux, via_sdxl) if qwen_first else (via_flux, via_qwen, via_sdxl)
        r, err = None, None
        for way in order:
            try:
                r, m = way()
                break
            except Exception as e:
                if e.__class__.__name__ == "Cancelled":
                    raise
                err = e
                if way is not order[-1]:
                    say(f"that way didn't work ({str(e)[:100]}); trying the next painter")
        if r is None:
            return bad(f"Likeness boost couldn't paint: {err}")
        before = info.get("score")
        how = f"{r['score']:g}/10 (face match)" if r["score"] is not None else "not measured (no face found)"
        lines = [f"**Likeness boost:** {how}" + (f", up from {before:g}/10 for the prompt alone" if r["score"] is not None and isinstance(before, (int, float))
                                                  and info.get("scorer") == "face" and r["score"] > before else "") + ".",
                 "", f"{r['how']}, with {m.get('name') or 'the default model'}."]
        trace = [f"Seed {x['seed']}, strength {x['strength']}: " + (f"{x['score']:g}/10" if x["score"] is not None else "no face found")
                 for x in r["drafts"]]
        return Answer(" ".join(x for x in lines if x), "image:" + (m.get("name") or "sdxl"), 0.8, trace, format="image",
                      meta={"kind": "image", "images": [{"file": _P(r["best"]).name, "seed": r["seed"]}],
                            "prompt": r["prompt"], "negative": negative, "width": 832, "height": 1024})

    def _schedule(self, cmd, q):
        from . import schedules
        try:
            t, hint = schedules.from_text(cmd, q)
        except ValueError as e:
            t, hint = None, str(e)
        if t is None:
            return Answer(hint, "schedule", 0.0, [], meta={"kind": "unknown"})
        from datetime import datetime
        first = ("I'll take a first look in a moment and tell you here when it changes" if t["url"] else
                 f"First run: {datetime.fromtimestamp(t['next']):%A at %H:%M}")
        txt = (f"**Scheduled: {t['name']}**  \n{schedules.describe(t['when']).capitalize()}"
               + (f", watching {t['url']}" if t["url"] else "") + f". {first}.\n\n"
               "The answers appear in a conversation called ⏰ " + t["name"] + " in your sidebar. "
               "ORACLE needs to be open for them to run; one missed while it was closed runs soon after it opens. "
               "Pause, run or delete it in Settings → Scheduled tasks.")
        return Answer(txt, "schedule", 1.0, [], format="markdown", meta={"kind": "schedule", "schedule": t["id"]})

    def _browse(self, q, on_status):
        """Go to a website and find what was asked (browse.py), with direct links."""
        from .browse import BrowseSolver, site_of
        if not site_of(q)[0]:  # "/browse civitai.com comic models": the site comes first
            q = "go to " + q
        llm = self.llm if self.llm is not None and self.llm.available() else None
        if llm is None and self.llm is not None and self.auto_setup:
            from . import setup
            if setup.ensure_llm(self.llm.model, on_status):
                llm = self.llm
        model = self._model_for_effort(on_status) if llm is not None else None
        return BrowseSolver(llm, model).solve(q, on_status)

    def _thumb(self, question, paths, on_status, fmt=None):
        """A thumbnail/poster from attached pictures: a photo of the user (when they say "me") is cut out and put
        in the middle; the other pictures become the background (combined into one shot if several)."""
        from .solvers.graphic import GraphicSolver
        from . import cutout
        paths = [str(p) for p in paths]
        if len(paths) >= 2 and (fmt or "youtube") in ("youtube", "channel", "banner", "poster"):
            # several photos: composite the real photos (not repainted), then letter it
            hero = None
            if cutout.wants_me(question):
                hero = min(max(0, cutout.pick_subject(paths, on_status)), len(paths) - 1)
            return self._montage(question, paths, on_status, fmt=fmt, hero=hero)
        subject = None
        if cutout.wants_me(question) and paths:
            subject = paths.pop(min(max(0, cutout.pick_subject(paths, on_status)), len(paths) - 1))
        if len(paths) >= 2:
            return self._graphic_from(question, paths, on_status, fmt, subject=subject)
        return GraphicSolver(self.llm).solve(question, on_status=on_status, background=paths[0] if paths else None,
                                             fmt=fmt, subject=subject)

    def _graphic_from(self, question, images, on_status, fmt=None, subject=None):
        """Several screenshots/photos -> one new picture (combined for a thumbnail) -> lettering on top."""
        from pathlib import Path as _P
        from . import graphics, imagegen
        from .solvers.graphic import GraphicSolver
        from .solvers.image import CombineSolver
        fmt = fmt or graphics.format_of(question)
        say = on_status or (lambda m: None)
        say(f"combining your {len(images)} pictures into one shot")
        combined = CombineSolver(self.llm).solve(question, [str(p) for p in images], on_status=on_status, purpose=fmt)
        files = (combined.meta or {}).get("images") or []
        if not files:
            return combined  # the combining step explained what went wrong
        bg = imagegen.images_dir() / _P(files[0]["file"]).name
        say("adding the lettering")
        a = GraphicSolver(self.llm).solve(question, on_status=on_status, background=str(bg), fmt=fmt, subject=subject)
        a.reasoning = ["Step 1: combined your pictures into one new shot."] + list(combined.reasoning) + \
            ["Step 2: lettering."] + [r for r in a.reasoning if r != "Background: your picture"]
        a.meta["combined_from"] = [_P(str(p)).name for p in images]
        a.meta["combined"] = bg.name
        return a

    def _recall(self, question, force=False, budget=6000):
        """Passages from the library and the user's other conversations that bear on the question."""
        try:
            from . import library
            c = getattr(self, "_conv", None) or {}
            if c.get("temporary"):  # a temporary conversation starts from a clean slate
                return "", [], None
            return library.recall(question, exclude=c.get("id"), budget=budget, force=force, space=c.get("space"))
        except Exception:
            return "", [], None

    def _collections(self, q, on_status=None, budget=9000):
        """The request with the background of any collection it names (oracle/vaults.py): (text, sources, note)."""
        try:
            from . import vaults
            c = getattr(self, "_conv", None) or {}
            if c.get("temporary"):
                return q, [], None
            out = vaults.with_context(q, budget)
            if out[2] and on_status:
                on_status("drawing on your collection")
            return out
        except Exception:
            return q, [], None

    def _creative(self, kind, q, on_token, on_status):
        """Creative writing, songwriting or deep research (needs the language model)."""
        from . import conversation as conv
        if self.llm is None:
            return self._no_model({"write": "write", "lyrics": "write lyrics", "research": "research"}[kind])
        if self.auto_setup and not self.llm.available():
            from . import setup
            setup.ensure_llm(self.llm.model, on_status)
        if not self.llm.available():
            return self._no_model("write" if kind != "research" else "research")
        model = self._model_for_effort(on_status)
        hist = conv.messages(getattr(self, "_history", []) or [])
        eff = getattr(self, "_effort", None)
        q2, col_srcs, col_note = self._collections(q, on_status, 12000)
        if kind == "research":
            from .research import DeepResearch
            know = conv.knowledge(getattr(self, "_history", []) or [], 6000)
            if col_note:
                know = (know + "\n\n" + q2[len(q):]).strip()
            a = DeepResearch(self.llm, model, eff, on_token, on_status, hist).run(q, know)
        else:
            from .writing import LyricsSolver, WritingSolver
            from . import adult
            cls = LyricsSolver if kind == "lyrics" else WritingSolver
            explicit, fallback = adult.explicit_story(q), None
            if explicit:
                try:
                    adult.check_story(q)
                except adult.Refused as e:
                    return Answer(str(e), solver="writing", confidence=0.0, reasoning=["Under-18 check."])
                from . import vaults
                real = vaults.real_people(q)
                if real:
                    return Answer(f"ORACLE won't write sexual content about {', '.join(real)}: they're a real person "
                                  "(from your collections). Use fictional characters instead.", solver="writing",
                                  confidence=0.0, reasoning=["Real-person check."])
                writer = adult.writer_model()
                if writer:
                    if on_status:
                        on_status(f"writing with the uncensored model ({writer.split('/')[-1]})")
                    model = writer
                elif self.auto_setup:
                    fallback = lambda: adult.ensure_writer(on_status)
            a = cls(self.llm, model, hist, eff, on_token, on_status, adult=adult.enabled(),
                    fallback=fallback).solve(q2)
        if a is not None and col_note:
            a.reasoning.insert(0, col_note)
            a.meta["library"] = col_srcs + list(a.meta.get("library") or [])
        return a

    def _reason(self, method, q, on_token, on_status, web):
        """A named reasoning method (/cot, /tot, /oracle …) over the conversation so far."""
        from . import conversation as conv
        from .reasoning import Reasoner
        if method != "exact":
            if self.llm is None:
                return self._no_model("reason with " + method)
            if self.auto_setup and not self.llm.available():
                from . import setup
                setup.ensure_llm(self.llm.model, on_status)
            if not self.llm.available():
                return self._no_model("reason with " + method)
        use_web = self.web if web is None else web
        r = Reasoner(self.llm, self._model_for_effort(on_status) if self.llm is not None else None,
                     conv.messages(getattr(self, "_history", []) or []), getattr(self, "_effort", None), on_token,
                     on_status, web=use_web is not False, oracle=self)
        return r.run(method, q)

    def _conversation_docs(self, q, attachments, history, on_status) -> str:
        """Text of the documents attached with this message or earlier in the conversation ('' if none)."""
        from . import attachments as att
        from . import conversation as conv
        ids = list(attachments or []) or conv.carried_attachments(history or [])
        items = [i for i in att.load(ids) if i["kind"] == "document"]
        if not items:
            return ""
        room = None
        if self.llm is not None and hasattr(self.llm, "room_for_text"):
            try:
                room = int(self.llm.room_for_text(used_chars=len(q) + 4000) * 0.6)  # the method adds its own prompts
            except Exception:
                room = None
        last = str((history or [{}])[-1].get("question", "")) if history else ""
        try:
            docs, _ = att.documents_block(items, f"{q} {last}".strip(), room, on_status)
        except Exception as e:
            if e.__class__.__name__ == "Cancelled":
                raise
            return ""
        return docs or ""

    def _cut(self, q, videos, history, on_status):
        from pathlib import Path
        from . import videoedit, videogen
        src = videos[0] if videos else None
        for turn in reversed(history or []):  # else the last video in this conversation
            if src:
                break
            f = ((turn.get("meta") or {}).get("video") or {}).get("file")
            if f and (videogen.videos_dir() / f).exists():
                src = str(videogen.videos_dir() / f)
        if not src:
            return Answer("Attach a video (📎) and say what you want, e.g. /cut a 60 second highlight for Shorts, "
                          "/cut remove the dead air, or /cut under 10 MB for Discord.", "command", 0.0, [],
                          meta={"kind": "unknown"})
        try:
            r = videoedit.edit(self.llm, Path(src), q, on_status)
        except Exception as e:
            return Answer(f"I couldn't edit that video: {e}", "video", 0.0, [], meta={"kind": "unknown"})
        m = lambda x: f"{int(x // 60)}:{x % 60:04.1f}"
        o = r["options"]
        lines = [f"**{r['title']}**: {m(r['source_seconds'])} → {m(r['duration'])} in {len(r['segments'])} pieces "
                 f"({r['mb']} MB" + (", 9:16 vertical" if o["vertical"] else "") + ")", ""]
        lines += [f"- {m(s['start'])}–{m(s['end'])}" + (f" · {s['why']}" if s['why'] else "") for s in r["segments"]]
        name = lambda p: p.replace("\\", "/").rsplit("/", 1)[-1]
        lines += ["", f"Saved beside it: `{name(r['path'])[:-4]}.edl` (open in Resolve or Premiere to fine-tune)"
                  + (" and `.srt` captions." if r["speech"] else ".")]
        trace = [f"Cut: {r['how']}" + ("" if r["speech"] else " · no speech heard")
                 + ("" if r["looked"] else " · frames not checked (no vision model)") + f" · took {r['seconds']} s"]
        meta = {"kind": "video", "prompt": q, "shape": "portrait" if o["vertical"] else "landscape", "mode": "edit",
                "video": {"file": name(r["path"]), "poster": name(r["poster"]), "duration": r["duration"],
                          "width": r["width"], "height": r["height"], "seconds": r["seconds"]},
                "cut": {"segments": r["segments"], "source": name(src)}}
        return Answer("\n".join(lines), "video:edit", 0.85, trace, format="video", meta=meta)

    def _forced(self, cmd, q, on_token, on_status, web, attachments, history):
        """Run one engine directly. Returns None to fall back to normal routing."""
        from pathlib import Path
        from .reasoning import METHODS
        if cmd in METHODS:
            self._history = list(history or [])
            if not q:
                return Answer(f"Write the question after the command, e.g. /{cmd} how many weighings find the odd coin "
                              "among 12?", "command", 0.0, [], meta={"kind": "unknown"})
            if cmd == "exact" and history:  # "now integrate it" -> the earlier expression
                from . import conversation as conv
                q = conv.resolve(q, history, self.llm if self.llm is not None and hasattr(self.llm, "generate") else None,
                                 None).standalone or q
            docs = self._conversation_docs(q, attachments, history, on_status)
            if docs:  # an attached document (now or earlier in this conversation) goes with the question
                q = f"{q}\n\nDocuments attached in this conversation (use them as the primary source):\n{docs}"
            return self._reason(cmd, q, on_token, on_status, web)
        if cmd not in self.COMMANDS:
            return None
        self._context = ""
        self._history = list(history or [])
        self._asked = q
        images, videos = [], []
        if attachments:
            from . import attachments as att
            _items = att.load(attachments)
            images = [str(i["path"]) for i in _items if i["kind"] == "image"]
            videos = [str(i["path"]) for i in _items if i["kind"] == "video"]
        if not images and cmd in ("edit", "animate", "clone") and history:  # the latest picture in this conversation
            from . import imagegen
            for turn in reversed(history):
                m_ = turn.get("meta") or {}
                imgs = m_.get("images") or []
                src = (m_.get("edit") or {}).get("clone_source") if cmd == "clone" else None
                if src and (imagegen.images_dir() / Path(str(src)).name).is_file():  # clone from the original, not a copy
                    images = [str(imagegen.images_dir() / Path(str(src)).name)]
                    break
                if imgs:
                    p = imagegen.images_dir() / Path(str(imgs[-1].get("file", ""))).name
                    if p.is_file():
                        images = [str(p)]
                    break
        need = lambda what: Answer(f"Tell me what {what} after the command, e.g. /{cmd} a fox in the snow.", "command",
                                   0.0, [], meta={"kind": "unknown"})
        if cmd == "sketch" and re.match(r"\s*boost\b", q or "", re.I):  # old button: clone the sketch's face
            cmd, q = "clone", re.sub(r"^\s*boost\b", "", q, flags=re.I).strip()
        if cmd == "sketch":
            return self._sketch(q, images, on_status)
        if cmd == "prompt" and not images:  # the prompt writer: a few words in, a finished prompt out
            from . import adult, promptcraft
            if not (q or "").strip():
                return Answer("Tell me what the prompt is for, e.g. /prompt super car, neon lights, wet pavement, or "
                              "/prompt code: a budget tracker in python. Attach a photo to get a prompt that recreates "
                              "it.", "command", 0.0, [], meta={"kind": "unknown"})
            try:
                r = promptcraft.write(q, self.llm, on_status=on_status)
            except (adult.Refused, ValueError) as e:
                return Answer(str(e), "command", 0.0, [], meta={"kind": "unknown"})
            return Answer(promptcraft.as_markdown(r), "prompt", 0.8, [], format="markdown",
                          meta={"kind": "prompt", "target": r["target"], "prompt": r["prompt"],
                                "negative": r["negative"], "shape": r["shape"], "lyrics": r["lyrics"],
                                "title": r["title"], "alternates": r["alternates"]})
        if cmd == "prompt":
            from . import reprompt
            try:
                r = reprompt.from_photo(images[0], self.llm, q, on_status)
            except ValueError as e:
                return Answer(str(e), "command", 0.0, [], meta={"kind": "unknown"})
            except Exception as e:
                return Answer(f"I couldn't read that photo: {e}", "command", 0.0, [], meta={"kind": "unknown"})
            text = f"**Prompt to recreate this shot:**\n\n```\n{r['prompt']}\n```"
            if r["negative"]:
                text += f"\n\n**Negative prompt:**\n\n```\n{r['negative']}\n```"
            text += "\n\nPaste it after /image (or into the Image studio) to paint it."
            return Answer(text, "vision", 0.8, [], format="markdown", meta={"kind": "prompt", "prompt": r["prompt"], "negative": r["negative"]})
        if cmd == "cut":
            return self._cut(q, videos, history, on_status)
        if not q and cmd not in ("animate", "studio"):
            return need("you'd like")
        if cmd in ("write", "research"):
            return self._creative(cmd, q, on_token, on_status)
        if cmd == "browse":
            return self._browse(q, on_status)
        if cmd in ("schedule", "watch"):
            return self._schedule(cmd, q)
        if cmd == "library":
            if on_status:
                on_status("searching your library and conversations")
            text, srcs, note = self._recall(q, force=True, budget=12000)
            if not text:
                return Answer("I couldn't find anything about that in your library or your other conversations. "
                              "Files go in Settings → Library → Open folder; private (🔒) conversations aren't searched.",
                              "library", 0.3, [], meta={"kind": "unknown"})
            a = self._read(q, "Passages from the user's library and earlier conversations (cite them as [L1], [L2]…):"
                              f"\n\n{text}", on_token, on_status)
            a.reasoning.insert(0, note)
            a.meta.update(sources=[dict(s, url="") for s in srcs], library=srcs)
            return a
        if cmd in ("image", "studio"):
            self._image_mode = "plan" if cmd == "studio" else None
            return self._image(q, on_status, init_image=images[0] if images else None)
        if cmd in ("video", "slideshow"):
            return self._video(("slideshow: " if cmd == "slideshow" else "") + q, on_status,
                               init_image=images[0] if images and cmd == "video" else None)
        if cmd == "animate":
            if not images:
                return Answer("Attach a photo (📎) or make a picture first, then use /animate.", "command", 0.0, [],
                              meta={"kind": "unknown"})
            return self._video(q or "bring this picture to life with gentle natural motion", on_status, init_image=images[0])
        if cmd == "clone":
            if not images:
                return Answer("Attach a photo (📎) or make a picture first, then use /clone and say what the subject "
                              "should be doing, e.g. /clone having a coffee in a diner.", "command", 0.0, [],
                              meta={"kind": "unknown"})
            from .solvers.image import CloneSolver
            from . import effort as eff
            lvl = getattr(self, "_effort", None) or eff.DEFAULT
            return CloneSolver(self.llm).solve(q, images[0], on_status=on_status,
                                               tries={"instant": 1, "think": 3}.get(lvl, 5))
        if cmd == "edit":
            if not images:
                return Answer("Attach a photo (📎) or make a picture first, then use /edit and say what to change.",
                              "command", 0.0, [], meta={"kind": "unknown"})
            if len(images) >= 2:
                from .solvers.image import CombineSolver
                return CombineSolver(self.llm).solve(q, images, on_status=on_status)
            return self._edit(q, on_status, images[0])
        if cmd in ("song", "music"):
            from .solvers.music import MusicSolver
            return MusicSolver(self.llm).solve(self._inform(q, on_status), on_status=on_status, mode="compose" if cmd == "music" else "song")
        if cmd in ("thumbnail", "poster", "cover"):
            from .solvers.graphic import GraphicSolver
            fmt = {"thumbnail": "youtube", "poster": "poster", "cover": "cover"}[cmd]
            if images:
                return self._thumb(q, images, on_status, fmt)
            return GraphicSolver(self.llm).solve(self._inform(q, on_status), on_status=on_status, background=images[0] if images else None, fmt=fmt)
        if self.llm is None:
            return None
        if cmd == "design":
            return self._design(q, on_token, on_status)
        if cmd == "game":
            return self._project(q if re.search(r"\bgame\b", q, re.I) else f"{q} (an HTML5 game)", on_token, on_status)
        if cmd == "code":
            return self._code(q, on_token, on_status)
        if cmd in ("search", "noweb"):
            return self._ask_plain(q, on_token, on_status, web=(cmd == "search"))
        return None

    def _project(self, question, on_token, on_status):
        from .projects import ProjectSolver
        model = self.coding_model(on_status)
        if not model:
            return self._no_model("build web projects")
        return ProjectSolver(self.llm, model).solve(question, on_token=on_token, on_status=on_status,
                                                    effort=getattr(self, "_effort", None),
                                                    direction=getattr(self, "_direction", None))

    def _design(self, question, on_token, on_status):
        question = self._inform(question, on_status)
        from .solvers.design import DesignSolver
        model = self.coding_model(on_status)
        if not model:
            return self._no_model("design")
        return DesignSolver(self.llm, model).solve(question, on_token=on_token, on_status=on_status,
                                                   effort=getattr(self, "_effort", None),
                                                   direction=getattr(self, "_direction", None))

    def fix_design(self, question, html, issues):
        from .solvers.design import DesignSolver
        model = self.coding_model()
        if not model:
            return {"html": html, "notes": "", "changed": False, "error": "local model unavailable"}
        return DesignSolver(self.llm, model).fix(question, html, issues)

    def ask(self, question: str, on_token=None, on_status=None, web: Optional[bool] = None,
            attachments: Optional[list] = None, history: Optional[list] = None,
            reply_to: Optional[int] = None, image_mode: Optional[str] = None,
            effort: Optional[str] = None, direction: Optional[dict] = None, force: Optional[str] = None) -> Answer:
        """on_token(str) receives live model output; on_status(str) receives progress notes.
        attachments: upload ids (see oracle.attachments).
        history: earlier turns of this conversation (answers as returned to the window), oldest first;
        reply_to: index into history of the turn the user is replying to, if any."""
        from . import perf
        if perf.current() is not None:  # an answer inside an answer: its time counts toward the outer one
            return self._ask_timed(question, on_token, on_status, web, attachments, history, reply_to, image_mode,
                                   effort, direction, force)
        rec = perf.start(question)
        try:
            a = self._ask_timed(question, on_token, on_status, web, attachments, history, reply_to, image_mode,
                                effort, direction, force)
        finally:
            timing = perf.finish(rec)
        if a is not None and a.meta is not None and timing:
            a.meta["timing"] = timing
        return a

    def _ask_timed(self, question, on_token, on_status, web, attachments, history, reply_to, image_mode, effort,
                   direction, force):
        from . import effort as eff
        self._effort = eff.level(effort or getattr(self, "default_effort", None))
        v = direction.get("verbatim") if isinstance(direction, dict) else None
        self._verbatim = v if isinstance(v, dict) and isinstance(v.get("prompt"), str) and v["prompt"].strip() else None
        if v is not None:  # "Paint it" on a written prompt: paint it as written, not a design concept
            direction = None
        self._direction = direction if isinstance(direction, dict) else None  # a design concept the user picked
        if force:  # a slash command (/image, /video, …): go straight to that engine
            a = self._forced(force, question.strip(), on_token, on_status, web, attachments, history)
            if a is not None:
                a.meta.setdefault("effort", self._effort)
                a.meta.setdefault("command", force)
                return a  # instant | think | deep: how hard to work when a model is needed
        a = self._ask_effort(question, on_token, on_status, web, attachments, history, reply_to, image_mode)
        if a is not None and a.meta is not None:
            a.meta.setdefault("effort", self._effort)
        return a

    def _ask_effort(self, question, on_token, on_status, web, attachments, history, reply_to, image_mode):
        self._context = ""
        self._doc_query = None
        self._history = list(history or [])
        self._reply = reply_to is not None
        self._asked = question.strip()  # the user's own words (follow-ups are also rewritten for the engines)
        self._image_mode = image_mode  # "plan": stop before painting so the image studio can be shown
        if history and not self._direction:  # a chosen design concept is a fresh design, not an edit
            from . import conversation as conv
            if on_status:
                on_status("following the conversation")
            f = conv.resolve(question, history, self.llm, reply_to)
            kind = conv.artifact_kind(f.target) if f.target else None
            if kind and (f.edits or f.again):
                a = self._continue(kind, f, on_token, on_status)
                if a is not None:
                    a.reasoning.insert(0, f"Follow-up understood as: {f.standalone}")
                    return a
            if f.standalone != question.strip():
                question = f.standalone
            self._context = conv.transcript(history)  # the whole conversation, not just the last few turns
            if not attachments and f.carry:
                attachments = f.carry  # "what about page 3?" still has the PDF
                last = str(history[-1].get("question", "")) if history else ""
                self._doc_query = f"{question} {last}".strip()  # "go back and check" searches where the last answer came from
        if attachments:
            from . import attachments as att
            items = att.load(attachments)
            if items:
                a = self._ask_with(question.strip(), items, on_token, on_status)
                a.meta["attachments"] = [{k: i[k] for k in ("id", "name", "kind", "url", "size")} for i in items]
                return a
        return self._ask_plain(question, on_token, on_status, web)

    def _ask_with(self, question, items, on_token, on_status) -> Answer:
        """Questions that come with photos, videos or documents."""
        import re
        from . import attachments as att
        from .solvers.code import wants_code
        from .solvers.design import wants_design
        from .solvers.image import wants_image
        notes = [f"{i['name']} is a file type ORACLE can't read; it was not used." for i in items if i["kind"] == "other"]
        from . import transcribe as tr
        av = [i for i in items if i["kind"] in ("video", "audio")]
        if av and tr.wants_transcript(question):  # "transcribe this video": the words themselves, plus subtitle files
            return self._transcript(question, av, on_status, notes)
        heard = {}
        for i in av:  # what's said in a video or recording is part of what it's about
            if not (self.auto_setup or tr.installed()):
                notes.append(f"Didn't listen to {i['name']}: the transcription engine isn't installed and automatic "
                             "setup is off.")
                continue
            try:
                t = tr.transcribe(i["path"], on_status)
                if t["segments"]:
                    heard[i["name"]] = tr.to_text(t["segments"])
                    notes.append(f"Listened to {i['name']} ({t['language']}, {len(heard[i['name']].split()):,} words).")
                else:
                    notes.append(f"{i['name']} has no speech to transcribe.")
            except Exception as e:
                if e.__class__.__name__ == "Cancelled":
                    raise
                notes.append(f"Couldn't listen to {i['name']}: {e}")
        for i in [i for i in items if i["kind"] == "document" and i["path"].suffix.lower() == ".pdf"]:
            try:
                att.text_of(i["path"], limit=200)
            except att.AttachmentError as e:
                if "no selectable text" not in str(e):
                    continue
                pages = att.scanned_pages(i["path"])
                if pages:  # a scan: the vision model reads the page pictures
                    i["scanned"] = True
                    notes.append(f"{i['name']} is a scan: reading {len(pages)} page picture(s) with the vision model")
                    items = items + [{"id": i["id"], "name": f"{i['name']} page {n}", "kind": "image", "path": p, "size": 0,
                               "url": ""} for n, p in enumerate(pages, 1)]
        media = [i for i in items if i["kind"] in ("image", "video")]
        images = [i for i in items if i["kind"] == "image" and i.get("url") != ""]
        room = None
        if self.llm is not None and hasattr(self.llm, "room_for_text"):
            try:  # documents get what's left of the model's memory after the question and the conversation
                room = self.llm.room_for_text(used_chars=len(question) + len(getattr(self, "_context", "") or "") + 1500)
            except Exception:
                room = None
        docs, doc_notes = None, []
        doc_items = [i for i in items if i["kind"] == "document" and not i.get("scanned")]
        if room and doc_items and self.llm is not None:
            from . import rag
            big = att._too_big(doc_items, room) if rag.wants_overview(question) else []
            if big:  # a question about the whole of a document too big to read at once: map-reduce
                try:
                    if self.auto_setup and not self.llm.available():
                        from . import setup
                        setup.ensure_llm(self.llm.model, on_status)
                    idx = [rag.index(i["path"], i["name"], att.text_of, on_status) for i in big]
                    docs, doc_notes = rag.overview(idx, question, self.llm, max(8000, int(room * 0.8)), on_status,
                                                   self._model_for_effort(on_status))
                    docs = "=== Notes taken while reading all of " + ", ".join(i["name"] for i in big) + " ===\n" + docs
                except Exception as e:
                    if e.__class__.__name__ == "Cancelled":
                        raise
                    docs, doc_notes = None, [f"Reading the whole document failed ({e}); searched it instead"]
        if docs is None:
            more = doc_notes
            docs, doc_notes = att.documents_block(items, getattr(self, "_doc_query", None) or question, room, on_status)
            doc_notes = more + doc_notes
        notes += doc_notes
        if heard:
            spoken = "\n\n".join(f"=== What is said in {n} (transcript, [m:ss] times) ===\n{t[:60000]}"
                                   for n, t in heard.items())
            docs = (docs + "\n\n" + spoken) if docs else spoken
        if self.llm is None:
            return Answer("Attachments need the local model, which is turned off.", "none", 0.0, notes)

        def done(a):
            a.reasoning = notes + list(a.reasoning)
            return a
        q = question or ("What is this?" if media else "Summarise this.")
        if images and re.search(r"\b(animate|bring (it|this|them) to life|make (it|this) (move|come alive)|"
                                r"(turn|make) (it|this) into a (video|clip|animation)|video|clip)\b", q, re.I):
            return done(self._video(q, on_status, init_image=str(images[0]["path"])))
        if images and re.search(r"\blogo\b", q, re.I):  # "save this as the Helldivers 2 logo"
            from . import logos
            try:
                saved = logos.save_from_request(q, images[0]["path"])
            except Exception:
                saved = None
            if saved:
                name = saved.rsplit(".", 1)[0].replace("-", " ")
                return done(Answer(f"Saved as the **{name}** logo. Thumbnails that mention {name} (or its game) will put "
                                   "it in the top-left corner; you can also pick it under **Aa edit text**.", "logos", 0.95,
                                   [], format="markdown", meta={"kind": "likely"}))
        from .montage import wants_montage
        if len(images) >= 2 and wants_montage(q):  # several photos spliced into one movie-poster montage
            return done(self._montage(q, [str(i["path"]) for i in images], on_status))
        from .graphics import wants_graphic
        if images and wants_graphic(q) and (len(images) >= 2 or __import__("oracle.cutout", fromlist=["x"]).wants_me(q)):
            # several screenshots -> one combined shot; a photo of "me" -> cut out into the middle; then lettering
            return done(self._thumb(q, [str(i["path"]) for i in images], on_status))
        if images and wants_graphic(q):  # "make a thumbnail from this photo"
            from .solvers.graphic import GraphicSolver
            return done(GraphicSolver(self.llm).solve(self._inform(q, on_status), on_status=on_status, background=str(images[0]["path"])))
        from .solvers.image import wants_combine, wants_edit
        if len(images) >= 2 and (wants_combine(q) or wants_edit(q)):  # several photos -> one picture
            from .solvers.image import CombineSolver
            return done(CombineSolver(self.llm).solve(q, [str(i["path"]) for i in images], on_status=on_status))
        if images and wants_edit(q):
            return done(self._edit(q, on_status, str(images[0]["path"])))
        if images and (wants_image(q) or re.search(
                r"\b(restyle|re-?style|reimagine|redraw|repaint|variation|in the style of|turn (it|this) into|"
                r"make (it|this) (look|into)|as an? [\w -]{0,20}(painting|sketch|drawing|illustration|render|photo)|"
                r"watercolou?r|oil painting|anime|pixel art|cartoon|cyberpunk|ghibli|claymation|line art)\b", q, re.I)):
            return done(self._image(q, on_status, init_image=str(images[0]["path"])))
        if media and wants_design(q):
            from .solvers.vision import VisionSolver
            if on_status:
                on_status("studying the reference picture")
            seen = VisionSolver(self.llm, self.auto_setup).describe(media, on_status)
            notes.append("Reference described by the vision model.")
            return done(self._design(f"{q}\n\nReference (described from the attached picture):\n{seen}"
                                     + (f"\n\n{docs}" if docs else ""), on_token, on_status))
        if media:
            from .solvers.vision import VisionSolver
            return done(VisionSolver(self.llm, self.auto_setup).solve(q, media, docs, on_token, on_status))
        if not docs:
            return Answer("None of the attachments could be read.", "none", 0.0, notes)
        full = f"{q}\n\n{docs}"
        if wants_design(q):
            return done(self._design(full, on_token, on_status))
        if wants_code(q) or re.search(r"\b(fix|debug|refactor|review|optimi[sz]e|explain|test|convert|port)\b", q, re.I) \
                and any(i["path"].suffix.lower() in att.TEXT - {".txt", ".md", ".csv", ".log"} for i in items):
            return done(self._code(full, on_token, on_status))
        return done(self._read(q, docs, on_token, on_status))

    def _transcript(self, question, av, on_status, notes) -> Answer:
        """The spoken words of attached videos/recordings, with times, and .srt/.vtt/.txt files to download."""
        import re as _re
        from . import transcribe as tr
        m = _re.search(r"\b(?:in|into|to) (english|spanish|french|german|italian|portuguese|japanese|chinese|korean|"
                       r"russian|dutch|arabic|hindi)\b", question, _re.I)
        parts, trace = [], list(notes)
        for i in av:
            try:
                t = tr.transcribe(i["path"], on_status)
            except Exception as e:
                if e.__class__.__name__ == "Cancelled":
                    raise
                parts.append(f"**{i['name']}**: I couldn't transcribe it: {e}")
                continue
            if not t["segments"]:
                parts.append(f"**{i['name']}**: no speech found.")
                continue
            base = f"/api/upload/{i['id']}"
            body = tr.to_text(t["segments"])
            if m and self.llm is not None and m.group(1).lower()[:2] != (t["language"] or "")[:2]:
                if on_status:
                    on_status(f"translating into {m.group(1)}")
                try:
                    body = self.llm.generate(body[:40000], system=f"Translate this transcript into {m.group(1)}. "
                                             "Keep every [m:ss] time mark where it is. Output only the translation.",
                                             temperature=0.1).strip()
                except Exception:
                    pass
            parts.append(f"### {i['name']}\n*{t['language']} · {tr.clock(t.get('duration') or 0)} · "
                         f"Download: [subtitles (.srt)]({base}/transcript.srt) · [.vtt]({base}/transcript.vtt) · "
                         f"[text]({base}/transcript.txt)*\n\n{body}")
            trace.append(f"Transcribed {i['name']} on this computer with Whisper ({t.get('model')}).")
        return Answer("\n\n".join(parts), "transcribe", 0.9, trace, format="markdown", meta={"kind": "sourced"})

    def _remix(self, question, paths, on_status, fmt):
        """Photos -> one repainted key-art picture (Qwen-Image-Edit, every photo as a reference). None if it
        can't run here, so the caller falls back to the montage."""
        import re
        from . import qwenedit
        if re.search(r"\b(collage|montage|don'?t (re)?paint|keep (the|my) photos|no ai)\b", question, re.I) \
                or not qwenedit.usable():
            return None
        from .montage import MontageSolver
        say = on_status or (lambda m: None)
        paths = [str(p) for p in paths][:4]
        try:
            seen = MontageSolver(self.llm).see(paths, say)
            say("art-directing the picture")
            prompt = qwenedit.direct(self.llm, question, seen, fmt)
            say("painting it (this takes a few minutes)")
            res = qwenedit.remix(paths, prompt, fmt, progress=on_status)
        except Exception as e:
            if e.__class__.__name__ == "Cancelled":
                raise
            say(f"the repaint didn't work ({e}); building a montage instead")
            return None
        from pathlib import Path as _P
        st = res["settings"]
        trace = ["What I saw in each photo:"] + [
            f"{i}. {(s or {}).get('what') or (s or {}).get('subject') or '(no description)'}" for i, s in enumerate(seen, 1)]
        trace += ["Art direction given to Qwen-Image-Edit (all photos as references): " + prompt,
                  f"Painted in {res['seconds']:.0f}s. Ask for a 'montage' instead if you want your photos kept untouched."]
        return Answer(question, "image", 0.85, trace, format="image",
                      meta={"kind": "image", "prompt": prompt, "negative": "", "width": st["width"], "height": st["height"],
                            "images": [{"file": _P(res["path"]).name, "seed": res["seed"], "seconds": res["seconds"]}],
                            "remix": {"model": st["model"], "photos": len(paths)}})

    def _montage(self, question, paths, on_status, fmt=None, hero=None):
        """Photos -> a blockbuster-style poster montage (the photos kept, not repainted), lettered if a title is asked."""
        import re
        from pathlib import Path as _P
        from . import imagegen
        from .montage import MontageSolver
        from .montage import wants_wide
        from .graphics import format_of
        fmt = fmt or (format_of(question) if wants_wide(question) else "poster")
        wide = fmt != "poster"
        title = wide or bool(re.search(r"\b(title[ds]?|called|named|text|words|tag ?line|credits|lettering|that says)\b",
                                       question, re.I))
        r = self._remix(question, paths, on_status, fmt)
        if r is not None:
            return r
        a = MontageSolver(self.llm).solve(question, paths, on_status, title_room=title, wide=wide, hero=hero)
        files = (a.meta or {}).get("images") or []
        if not title or not files:
            return a
        from .solvers.graphic import GraphicSolver
        (on_status or (lambda m: None))("adding the title")
        bg = imagegen.images_dir() / _P(files[0]["file"]).name
        about = (a.meta.get("montage") or {}).get("about")
        brief = question + (f"\n\nWhat the photos show (make the headline specific to this, never generic like "
                            f"'BIG UPDATE' unless asked): {about}" if about else "")
        g = GraphicSolver(self.llm).solve(brief, on_status=on_status, background=str(bg), fmt=fmt)
        if not (g.meta or {}).get("images"):
            return a
        g.reasoning = list(a.reasoning) + ["Then the lettering:"] + [r for r in g.reasoning if r != "Background: your picture"]
        g.meta["montage"] = a.meta.get("montage")
        return g

    def _youtube(self, question, on_status):
        """A YouTube link: read the video (transcript, chapters, description; frames if no captions) and summarise it."""
        from . import conversation as conv
        from .youtube import YouTubeSolver
        say = on_status or (lambda m: None)
        if self.auto_setup and not self.llm.available():
            from . import setup
            setup.ensure_llm(self.llm.model, on_status)

        def look(items, ask):
            from .solvers.vision import VisionSolver
            return VisionSolver(self.llm, self.auto_setup).describe(items, on_status, ask)
        return YouTubeSolver(self.llm, look).solve(
            question, say, conv.knowledge(getattr(self, "_history", []) or [], 4000))

    def _inform(self, question, on_status):
        """Fold this conversation's research into a creative request (birds researched -> accurate birds)."""
        from . import conversation as conv
        hist = getattr(self, "_history", []) or []
        if self.llm is None or not conv.knowledge(hist, 100):
            return question
        try:
            if not self.llm.available():
                return question
        except Exception:
            return question
        on_status("drawing on this conversation's research")
        return conv.inform(question, hist, self.llm, getattr(self.llm, "model", None))

    def _image(self, question, on_status, init_image=None, base=None, revise=False):
        question = self._inform(question, on_status)
        from .solvers.image import ImageSolver
        solver = ImageSolver(self.llm)
        if getattr(self, "_image_mode", None) == "plan":
            try:
                st = solver.plan(question, on_status, init_image=init_image, base=base, **({"revise": True} if revise else {}))
            except Exception as e:
                return Answer(f"I couldn't plan that picture: {e}", "image", 0.0, [], meta={"kind": "unknown"})
            return Answer(st["prompt"], "image:studio", 0.5, ["Waiting for you to adjust the settings and paint."],
                          format="image_plan", meta={"kind": "plan", "settings": st})
        verbatim = getattr(self, "_verbatim", None)
        self._verbatim = None
        return solver.solve(question, on_status=on_status, init_image=init_image, base=base,
                            **({"revise": True} if revise else {}), **({"verbatim": verbatim} if verbatim else {}))

    def _learn_subject(self, question, on_status):
        """"Learn what X looks like": train an add-on for X in the background; paint now too if asked."""
        from . import subjects
        from .solvers.image import wants_image
        name = subjects.learn_request(question)
        try:
            subjects.start(name, self.llm)
            note = (f"I'm learning what {name} {'look' if name.lower().endswith('s') else 'looks'} like: collecting about {subjects.WANT} pictures from the web, then "
                    f"training a small add-on on them in the background (about 10–30 minutes; progress is in Settings → "
                    f"Learned subjects). Once it's done, any picture that mentions {name} uses it automatically.")
        except Exception as e:
            note = f"I couldn't start learning {name}: {e}"
        paint_too = wants_image(re.sub(r"(?i)^.*?\b(?:then|and then|after that)\b", "", question)) and \
            re.search(r"(?i)\b(then|and then|after that)\b", question)
        if not paint_too:
            return Answer(note, "subjects", 0.9, [note], meta={"kind": "learning" if note.startswith("I'm") else "unknown"})
        a = self._image(question, on_status)
        a.reasoning = [note] + list(a.reasoning or [])
        a.answer = note + "\n\n" + a.answer if a.format == "text" else a.answer
        return a

    def _video(self, question, on_status, init_image=None, base=None):
        question = self._inform(question, on_status)
        from .solvers.video import VideoSolver, mode_of
        solver = VideoSolver(self.llm)
        if getattr(self, "_image_mode", None) == "plan" and (init_image or mode_of(question) != "slides"):
            try:
                st = solver.plan(question, on_status, init_image=init_image, base=base)
            except Exception as e:
                return Answer(f"I couldn't plan that video: {e}", "video", 0.0, [], meta={"kind": "unknown"})
            return Answer(st["prompt"], "video:studio", 0.5, ["Waiting for you to adjust the settings and film."],
                          format="video_plan", meta={"kind": "plan", "settings": st})
        return solver.solve(question, on_status=on_status, init_image=init_image, base=base)

    def _edit(self, question, on_status, image, base=None):
        """Change part of an existing photo by instruction ("change the background to a beach")."""
        from .solvers.image import EditSolver
        return EditSolver(self.llm).solve(question, image, on_status=on_status, base=base)

    def _continue(self, kind, f, on_token, on_status):
        """Change (or redo) the result of an earlier turn."""
        from pathlib import Path
        meta = f.target.get("meta") or {}
        if kind == "image":
            from . import imagegen
            from .solvers.image import ImageSolver
            last = imagegen.images_dir() / Path(str(meta["images"][-1].get("file", ""))).name
            base = meta.get("settings")  # keep the model, sampler, LoRAs… of the earlier picture
            g = meta.get("graphic")
            if g and not f.again:  # a thumbnail/poster: change its text and layout without repainting
                import re as _re
                if _re.search(r"\b(text|title|headline|words?|font|style|bigger|smaller|larger|move|left|right|top|"
                              r"bottom|cent(er|re)|badge|subtext|caption|say|says|colou?r|darker|brighter|letters?)\b",
                              f.standalone, _re.I):
                    from . import graphics
                    from .solvers.graphic import GraphicSolver
                    solver = GraphicSolver(self.llm)
                    spec = solver.retext(g, f.standalone)
                    bg = imagegen.images_dir() / Path(str(g.get("background", ""))).name
                    if bg.is_file():
                        out = imagegen.images_dir() / f"oracle-graphic-{graphics.stamp()}.png"
                        try:
                            used = graphics.render(bg, spec, out)
                        except Exception as e:
                            return Answer(f"I couldn't re-set the text: {e}", "graphic", 0.0, [], meta={"kind": "unknown"})
                        return solver.answer(out, bg, used, ["Re-set the text on the same picture."])
            if f.again or not last.is_file():
                return self._image(f.standalone, on_status, base=base)
            from .solvers.image import wants_edit
            if f.edits and wants_edit(f.standalone):  # "now change the background": edit, don't repaint
                return self._edit(f.standalone, on_status, str(last))
            if getattr(self, "_reply", False) and meta.get("prompt"):
                base = dict(base or {}, prompt=meta["prompt"], negative=meta.get("negative", ""))
                # a reply to the picture: the next step for that picture, from its own prompt, changed as asked
                return self._image(self._asked, on_status, init_image=str(last), base=base, revise=True)
            return self._image(f.standalone, on_status, init_image=str(last), base=base)
        if kind == "video":
            return self._video(f.standalone, on_status, base=meta.get("settings"))
        if kind == "audio":
            from .solvers.music import MusicSolver
            prev = (f"\n\nPrevious version: \"{meta.get('title', '')}\" — style: {meta.get('tags', '')}"
                    + (f"\nLyrics:\n{meta['lyrics']}" if meta.get("lyrics") not in (None, "", "[instrumental]") else "")
                    + "\nKeep everything the user didn't ask to change.")
            return MusicSolver(self.llm).solve(f.standalone + ("" if f.again else prev), on_status=on_status,
                                               mode=meta.get("mode"))
        if kind == "project" and self.llm is not None:
            from .projects import ProjectSolver
            model = self.coding_model(on_status)
            if model:
                pid = (meta.get("project") or {}).get("id")
                return ProjectSolver(self.llm, model).revise(pid, f.standalone, f.target.get("question", ""),
                                                             on_token, on_status)
        if kind == "design" and self.llm is not None:
            from .solvers.design import DesignSolver
            model = self.coding_model(on_status)
            if model:
                return DesignSolver(self.llm, model).revise(f.standalone, meta["html"], on_token, on_status)
        if kind == "code" and self.llm is not None:
            return self._code(f"{f.standalone}\n\nCurrent code:\n{f.target.get('answer', '')}", on_token, on_status)
        return None

    def _read(self, question, docs, on_token, on_status) -> Answer:
        """Answer from attached documents: one careful pass that quotes and cites them."""
        if self.auto_setup and not self.llm.available():
            from . import setup
            setup.ensure_llm(self.llm.model, on_status)
        if on_status:
            on_status(f"reading your files with {self.llm.model}")
        system = ("You are ORACLE, answering from documents the user attached. Use them as the primary source; "
                  "quote short passages and cite them as (file name, page N) where pages are marked. If they don't "
                  "contain the answer, say so plainly before adding anything from general knowledge. Use Markdown.")
        ctx = getattr(self, "_context", "")
        text = self.llm.generate((f"Conversation so far:\n{ctx}\n\n" if ctx else "") + f"{docs}\n\nQuestion: {question}",
                                 system=system, temperature=0.2, on_token=on_token)
        return Answer(text.strip(), f"local-llm:{self.llm.model}", 0.75, [], format="markdown", meta={"kind": "read"})

    def _ask_plain(self, question: str, on_token=None, on_status=None, web: Optional[bool] = None) -> Answer:
        question = question.strip()
        from .youtube import wants_youtube
        if wants_youtube(question) and self.llm is not None:
            return self._youtube(question, on_status)
        from .solvers.video import wants_video
        if wants_video(question) and getattr(self, "images", True):
            return self._video(question, on_status)
        from .browse import wants_browse
        if wants_browse(question):  # "go to Civitai and find …"
            return self._browse(question, on_status)
        if self.llm is not None:
            from .research import wants_research
            from .writing import wants_writing  # questions about real song lyrics go to normal search
            for kind, test in (("research", wants_research), ("write", wants_writing)):
                if test(question):
                    return self._creative(kind, question, on_token, on_status)
        from .solvers.music import wants_music
        if wants_music(question) and getattr(self, "images", True):
            from .solvers.music import MusicSolver
            return MusicSolver(self.llm).solve(self._inform(question, on_status), on_status=on_status)
        from .graphics import wants_graphic
        if wants_graphic(question) and getattr(self, "images", True):
            from .solvers.graphic import GraphicSolver
            return GraphicSolver(self.llm).solve(self._inform(question, on_status), on_status=on_status)
        from .solvers.image import wants_image
        from .subjects import wants_learn
        if wants_learn(question) and getattr(self, "images", True):
            return self._learn_subject(question, on_status)
        if wants_image(question) and getattr(self, "images", True):
            return self._image(question, on_status)
        if self.llm is not None:
            from .solvers.code import wants_code
            from .solvers.design import wants_design
            from .projects import wants_project
            if wants_project(question):
                return self._project(question, on_token, on_status)
            if wants_design(question):
                return self._design(question, on_token, on_status)
            if wants_code(question):
                return self._code(question, on_token, on_status)
        # By default ORACLE answers like a regular assistant: the language model, with the conversation.
        # Structured reasoning (/cot, /tot, /oracle …) and the exact engines (/exact) are used when asked for;
        # the exact engines also answer on their own when no language model is available.
        llm_ok = False
        if self.llm is not None:
            if self.auto_setup and not self.llm.available():
                from . import setup
                setup.ensure_llm(self.llm.model, on_status)
            llm_ok = self.llm.available()
        cands = [] if llm_ok else self.candidates(question)
        if cands and cands[0].confidence >= 0.9:
            return cands[0]
        if llm_ok:
            hint = None
            use_web = self.web if web is None else web
            sources, web_note = self._research(question, on_status) if use_web else (None, None)
            extra = {"context": self._context} if getattr(self, "_context", "") else {}
            model = self._model_for_effort(on_status)
            if not sources and hasattr(self.llm, "converse"):
                # a chat, like ChatGPT/Claude/Gemini: the whole conversation, then the new message
                from . import conversation as conv
                asked = getattr(self, "_asked", "") or question
                mem, mem_srcs, mem_note = self._recall(question)
                asked, col_srcs, col_note = self._collections(asked, on_status)
                if mem:
                    if on_status:
                        on_status("remembering")
                    asked += ("\n\n(Background from my library and earlier conversations, in case it helps; cite "
                              "as [L1], [L2]… when you use it, ignore it if it doesn't apply:\n\n" + mem + ")")
                msgs = conv.messages(getattr(self, "_history", []) or []) + [{"role": "user", "content": asked}]
                saved = self.llm.model
                self.llm.model = model or saved
                try:
                    a = self.llm.converse(msgs, effort=self._effort, on_token=on_token, on_status=on_status,
                                          hint=hint, style="plain")
                finally:
                    self.llm.model = saved
                if a is not None and mem:
                    a.reasoning.insert(0, mem_note)
                    a.meta["library"] = mem_srcs
                if a is not None and col_note:
                    a.reasoning.insert(0, col_note)
                    a.meta["library"] = col_srcs + list(a.meta.get("library") or [])
            else:
                a = self.llm.solve(question, hint=hint, on_token=on_token, on_status=on_status, sources=sources,
                                   effort=self._effort, model=model, web_kind=getattr(self, "_web_kind", "fact"), **extra)
            if a is not None and web_note:
                a.reasoning.insert(0, web_note)
            if a is not None:
                return a
            cands = self.candidates(question)
        if cands:
            return cands[0]
        return Answer(
            "I cannot determine that with the reasoning engines available.",
            solver="none", confidence=0.0,
            reasoning=["No exact engine matched this question.",
                       "The local reasoning model could not be reached or installed "
                       "(run `oracle setup` to see why)." if self.llm else
                       "The local reasoning model is turned off."])
