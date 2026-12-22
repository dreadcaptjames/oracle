"""Design review: ORACLE looks at screenshots of the page it built and critiques it like a design lead.

The coding agent's checks catch errors (broken scripts, missing files, blank pages). They can't tell a page that
works from one that looks good. This module shows the desktop and phone screenshots to a model that can see, asks
for a score and the specific changes that would lift it most, and hands those back to the agent to polish."""
from __future__ import annotations

import json
import re

PASS_SCORE = 8

SYSTEM = """You are the design director at a top product studio (the people behind Linear, Stripe, Vercel and Apple's
sites). You are reviewing screenshots of a web page a developer just built. Be demanding and concrete: your job is to
find what makes it look amateur, dated, generic or broken, and say exactly how to fix it.

Judge: visual hierarchy, typography (scale, weight, line length, tracking), spacing rhythm and alignment, colour
(a coherent palette, one confident accent, contrast), depth and surfaces, imagery and icons, the quality and
specificity of the copy, how complete and real it feels (no empty sections, no placeholder text, no broken layout),
and the phone layout (nothing cramped, cut off or overflowing).

A 10 is indistinguishable from a top 2025 product site. 7 is clean but generic. 5 looks like a template from 2010.
3 or less is broken or barely styled.

Reply with ONLY a JSON object:
{"score": 1-10, "verdict": "one sentence", "strengths": ["..."],
 "fixes": ["specific change, naming the element and the CSS/content to change", ... up to 8, most impactful first]}"""


def vision_model(coding_model: str) -> str | None:
    """A model that can see: the coding model when it can, else the vision model if it's installed."""
    from . import setup
    if re.search(r"qwen3\.5|vl\b|-vl|llava|gemma3|vision|minicpm-v|llama3\.2-vision|mistral-small3", coding_model or "", re.I):
        return coding_model
    m = setup.recommended_vision_model()
    try:
        return m if setup.has_model(m) else None
    except Exception:
        return None


def parse(text: str) -> dict | None:
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return None
    try:
        o = json.loads(m.group(0))
    except ValueError:
        return None
    try:
        score = max(1, min(10, int(round(float(o.get("score", 0))))))
    except (TypeError, ValueError):
        return None
    fixes = [str(x).strip() for x in (o.get("fixes") or []) if str(x).strip()][:8]
    return {"score": score, "verdict": str(o.get("verdict") or "").strip()[:300], "fixes": fixes,
            "strengths": [str(x).strip() for x in (o.get("strengths") or []) if str(x).strip()][:4]}


def review(llm, model: str, task: str, shots: list, brief: str = "") -> dict | None:
    """{score, verdict, fixes, strengths} for the page in `shots` (desktop first, then phone), or None."""
    shots = [s for s in shots if s]
    if not shots:
        return None
    prompt = (f"The user asked for: {task[:1500]}\n" + (f"\nThe intended design direction:\n{brief[:1500]}\n" if brief else "")
              + "\nImage 1 is the page on a desktop (1280px wide, top to bottom)."
              + ("\nImage 2 is the same page on a phone (390px wide)." if len(shots) > 1 else "")
              + "\nReview it. JSON only.")
    try:
        out = llm.generate(prompt, system=SYSTEM, model=model, temperature=0.2, images=shots)
    except Exception:
        return None
    return parse(out)


def feedback(r: dict, round_no: int) -> str:
    """The review, as a message to the coding agent."""
    return (f"DESIGN REVIEW (round {round_no}) of screenshots of your page. Score {r['score']}/10: {r['verdict']}\n"
            + ("Keep: " + "; ".join(r["strengths"]) + "\n" if r.get("strengths") else "")
            + "Make these improvements (read the files first, then edit; change real CSS/HTML/content, not comments):\n- "
            + "\n- ".join(r["fixes"])
            + "\nWhen they're all done, call done again. Aim for a page a top studio would ship.")


def report(r: dict) -> str:
    return (f"Design score {r['score']}/10: {r['verdict']}" + ("\n\nTo improve:\n- " + "\n- ".join(r["fixes"]) if r["fixes"] else ""))
