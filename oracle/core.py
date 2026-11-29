"""Core orchestration: route a question through every solver, rank answers."""
from __future__ import annotations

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
        if not search.needs_search(question):
            return None, None
        try:
            found = search.research(question, on_status)
        except Exception as e:
            if on_status:
                on_status("web search unavailable; answering from the model's own knowledge")
            return None, f"Web search failed ({e}); answered from the model's own knowledge."
        n = len(found["sources"])
        read = sum(bool(s["text"]) for s in found["sources"])
        return found["sources"], f"Searched {found['provider']}: {n} results, read {read} pages."

    def _code(self, question, on_token, on_status):
        from .solvers.code import CodeSolver
        model = self.coding_model(on_status)
        if not model:
            return self._no_model("write code")
        return CodeSolver(self.llm, model).solve(question, on_token=on_token, on_status=on_status)

    def _design(self, question, on_token, on_status):
        from .solvers.design import DesignSolver
        model = self.coding_model(on_status)
        if not model:
            return self._no_model("design")
        return DesignSolver(self.llm, model).solve(question, on_token=on_token, on_status=on_status)

    def fix_design(self, question, html, issues):
        from .solvers.design import DesignSolver
        model = self.coding_model()
        if not model:
            return {"html": html, "notes": "", "changed": False, "error": "local model unavailable"}
        return DesignSolver(self.llm, model).fix(question, html, issues)

    def ask(self, question: str, on_token=None, on_status=None, web: Optional[bool] = None) -> Answer:
        """on_token(str) receives live model output; on_status(str) receives progress notes."""
        question = question.strip()
        from .solvers.video import wants_video
        if wants_video(question) and getattr(self, "images", True):
            from .solvers.video import VideoSolver
            return VideoSolver(self.llm).solve(question, on_status=on_status)
        from .solvers.music import wants_music
        if wants_music(question) and getattr(self, "images", True):
            from .solvers.music import MusicSolver
            return MusicSolver(self.llm).solve(question, on_status=on_status)
        from .solvers.image import wants_image
        if wants_image(question) and getattr(self, "images", True):
            from .solvers.image import ImageSolver
            return ImageSolver(self.llm).solve(question, on_status=on_status)
        if self.llm is not None:
            from .solvers.code import wants_code
            from .solvers.design import wants_design
            if wants_design(question):
                return self._design(question, on_token, on_status)
            if wants_code(question):
                return self._code(question, on_token, on_status)
        if on_status:
            on_status("consulting the exact engines")
        cands = self.candidates(question)
        # Exact solvers are trusted; LLM is consulted only when they abstain
        # or are uncertain.
        if cands and cands[0].confidence >= 0.9:
            return cands[0]
        if self.llm is not None:
            hint = cands[0] if cands else None
            if self.auto_setup and not self.llm.available():
                from . import setup
                setup.ensure_llm(self.llm.model, on_status)
            use_web = self.web if web is None else web
            sources, web_note = self._research(question, on_status) if use_web else (None, None)
            a = self.llm.solve(question, hint=hint, on_token=on_token, on_status=on_status, sources=sources)
            if a is not None and web_note:
                a.reasoning.insert(0, web_note)
            if a is not None and (not cands or a.confidence > cands[0].confidence):
                return a
        if cands:
            return cands[0]
        return Answer(
            "I cannot determine that with the reasoning engines available.",
            solver="none", confidence=0.0,
            reasoning=["No exact engine matched this question.",
                       "The local reasoning model could not be reached or installed "
                       "(run `oracle setup` to see why)." if self.llm else
                       "The local reasoning model is turned off."])
