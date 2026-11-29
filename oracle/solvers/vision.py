"""Looking at attached photos and video frames with a local vision model."""
from __future__ import annotations

from .. import attachments, setup
from ..core import Answer

SYSTEM = ("You are ORACLE's eyes: a careful visual analyst. Describe only what is actually visible; say when "
          "something is unclear, too small or cut off instead of guessing. Read any visible text exactly. When "
          "several frames from a video are given, treat them as moments in time and describe what changes. "
          "Answer the user's question directly, then add useful detail. Use Markdown for structure.")


def collect(items: list) -> tuple:
    """(image paths for the model, human-readable notes about what was sent)."""
    paths, notes = [], []
    for a in items:
        if a["kind"] == "image":
            paths.append(attachments.vision_image(a["path"]))
            notes.append(f"Looked at {a['name']}")
        elif a["kind"] == "video":
            frames = attachments.video_frames(a["path"])
            paths += [f for _, f in frames]
            notes.append(f"Watched {a['name']}: {len(frames)} frames at " + ", ".join(f"{t}s" for t, _ in frames))
    return paths[:12], notes


class VisionSolver:
    def __init__(self, llm, auto_setup=True):
        self.llm, self.auto_setup = llm, auto_setup

    def model(self, on_status=None):
        import os
        m = os.environ.get("ORACLE_VISION_MODEL") or setup.recommended_vision_model()
        if self.auto_setup:
            setup.ensure_llm(m, on_status)
        return m

    def describe(self, items, on_status=None, ask="Describe this in detail for a designer: layout, sections, "
                                                  "colours, typography, components and all visible text."):
        images, _ = collect(items)
        return self.llm.generate(ask, system=SYSTEM, model=self.model(on_status), images=images, temperature=0.2)

    def solve(self, question, items, docs="", on_token=None, on_status=None) -> Answer:
        say = on_status or (lambda m: None)
        model = self.model(on_status)
        say("looking at your attachments")
        images, notes = collect(items)
        prompt = question.strip() or "What is this? Describe it."
        if docs:
            prompt += "\n\nAlso attached:\n" + docs
        say(f"reading the pictures with {model}")
        text = self.llm.generate(prompt, system=SYSTEM, model=model, images=images, temperature=0.2, on_token=on_token)
        return Answer(text.strip(), f"vision:{model}", 0.75, [f"Vision model: {model}"] + notes,
                      format="markdown", meta={"kind": "vision"})
