"""How hard ORACLE works on a question: instant, think, or all in.

Exact engines (arithmetic, algebra, logic, units…) answer instantly at every level.
The level only changes what happens when a language model is needed.

  instant  a small, fast model; one direct answer, no step-by-step; quick web look-up;
           code is written but not tested; designs get one check
  think    the main model reasons step by step and checks itself once (the default);
           code is tested and repaired up to 3 rounds; designs up to 2 repair rounds
  deep     ("all in") the biggest model this computer can run, five independent lines of
           reasoning with a majority vote, then a separate verification pass that hunts for
           mistakes; more web pages read; up to 5 code repair rounds, 3 design rounds
"""
from __future__ import annotations

LEVELS = {
    "instant": {"label": "Instant", "samples": 1, "steps": False, "verify": False, "code_rounds": 0,
                "design_rounds": 1, "web_results": 4, "web_read": 2},
    "think": {"label": "Think", "samples": 1, "steps": True, "verify": False, "code_rounds": 3,
              "design_rounds": 2, "web_results": 6, "web_read": 3},
    "deep": {"label": "All in", "samples": 5, "steps": True, "verify": True, "code_rounds": 5,
             "design_rounds": 3, "web_results": 10, "web_read": 6},
}
ORDER = ["instant", "think", "deep"]
DEFAULT = "think"


def level(name: str | None) -> str:
    name = str(name or "").lower().strip()
    aliases = {"fast": "instant", "quick": "instant", "normal": "think", "harder": "think", "all": "deep",
               "all in": "deep", "all-in": "deep", "max": "deep", "hard": "deep"}
    name = aliases.get(name, name)
    return name if name in LEVELS else DEFAULT


def get(name: str | None) -> dict:
    return dict(LEVELS[level(name)], name=level(name))


def instant_model() -> str:
    """Small and fast: answers in a second or two even on modest graphics cards."""
    import os
    return os.environ.get("ORACLE_INSTANT_MODEL") or "qwen3.5:2b"


def deep_model(base: str) -> str:
    """The biggest model that fits this computer comfortably; else the main model."""
    import os
    if os.environ.get("ORACLE_DEEP_MODEL"):
        return os.environ["ORACLE_DEEP_MODEL"]
    from . import setup
    try:
        from .imagegen import gpu
        g = gpu()
    except Exception:
        g = {}
    vram = g.get("vram_mb") or 0
    if vram >= 20000 or (g.get("vendor") == "apple" and setup.total_ram_gb() >= 48) or setup.total_ram_gb() >= 60:
        return "qwen3.5:27b"  # ~17 GB: a 24 GB card such as the Radeon 7900 XTX runs it fully on the GPU
    return base
