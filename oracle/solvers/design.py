"""Design engine: interfaces, pages, components and graphics as self-contained HTML.

The model writes one complete HTML document following a design brief. The ORACLE
window renders it in a locked-down preview, runs visual and accessibility checks
at phone/tablet/desktop widths, and sends any problems back here (`fix`) for
repair. In the terminal the page is saved to a file instead.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

from ..core import Answer
from .code import blocks, prose

_INTENT = re.compile(
    r"\b(design|redesign|mock ?up|wireframe|prototype|landing page|home ?page|web ?page|website|web ?site|"
    r"user interface|\bui\b|\bux\b|dashboard|login (page|form|screen)|sign ?up (page|form)|pricing (page|table)|"
    r"portfolio|navbar|nav bar|hero section|card component|modal|dropdown menu|settings (page|screen)|"
    r"app screen|onboarding|checkout|form layout|email template|logo|icon set|\bicon\b|banner|poster|"
    r"infographic|style guide|color palette|colour palette|html|css|tailwind)\b", re.I)
_MAKE = re.compile(r"\b(design|redesign|make|create|build|draw|generate|give me|write|mock|sketch|style|improve|"
                   r"layout|prototype|need)\b", re.I)

DESIGN_SYSTEM = """You are ORACLE's design engine: a senior product designer who also writes production-quality front-end code.
Produce ONE complete, self-contained HTML document in a single ```html code block, then at most 4 short bullet points of design rationale.

Hard requirements (the result is machine-checked):
- Self-contained: inline <style> and <script> only. NO external URLs of any kind: no CDNs, frameworks, font links or remote images. Use the font-family names you are given (ORACLE embeds those fonts itself) with system fallbacks, CSS gradients, inline SVG and data: URIs.
- <html lang="en">, a <title>, and <meta name="viewport" content="width=device-width, initial-scale=1">.
- Responsive from 360px to 1440px wide with no horizontal scrolling: fluid widths, max-width containers, flex/grid with wrapping, clamp() type. Never fixed widths larger than 360px.
- Accessible: semantic landmarks (header/nav/main/footer), one <h1>, logical heading order, every input has a <label>, every button/link has a readable name, every <img> has alt, text contrast at least 4.5:1 (3:1 for large text), visible :focus-visible styles, tap targets at least 44px tall, honour prefers-reduced-motion.
- No text smaller than 12px.

Craft:
- Define design tokens as CSS custom properties: a 4/8px spacing scale, a modular type scale, radii, shadows, and a restrained palette (1 primary, 1 accent, neutrals; semantic success/warning/error if needed).
- Clear visual hierarchy, generous whitespace, aligned grid, consistent component styling.
- Interactive states: hover, focus-visible, active, disabled. Smooth but subtle transitions.
- Realistic, specific content (no lorem ipsum). Make interactive parts actually work with small vanilla JS where it helps.
- For logos, icons or graphics: build them as inline SVG presented on a simple showcase page."""
from ..uxdesign import CRAFT as _CRAFT, REVIEW as _REVIEW
DESIGN_SYSTEM += "\n\n" + _CRAFT + "\n\n" + _REVIEW + "\n(Do this review silently and output only the final page.)"


_NOT_VISUAL = re.compile(r"\bdesign patterns?\b|\bsystem design\b|\bdatabase design\b|\bapi design\b|"
                         r"\bschema design\b|\bdesign (an?|the) (algorithm|database|schema|api|class hierarchy)\b", re.I)


def wants_design(question: str) -> bool:
    q = question.strip()
    from ..intent import wants_text_about
    if _NOT_VISUAL.search(q) or not _INTENT.search(q) or wants_text_about(q):
        return False
    # "what is css", "explain flexbox" -> not a request to make something
    return bool(_MAKE.search(q)) or bool(re.search(r"```html", q, re.I))


def first_html(text: str) -> str | None:
    for lang, code in blocks(text):
        if lang in ("html", "htm", "xhtml", "") and "<" in code:
            return code.strip()
    m = re.search(r"(<!DOCTYPE html.*?</html>)", text, re.S | re.I)
    return m.group(1) if m else None


class DesignSolver:
    name = "design"

    def __init__(self, llm, model: str):
        self.llm, self.model = llm, model

    def _ask(self, prompt, on_token=None, temperature=0.4):
        return self.llm.generate(prompt, system=DESIGN_SYSTEM, model=self.model,
                                 temperature=temperature, on_token=on_token)

    def solve(self, question, on_token=None, on_status=None, effort=None, direction=None) -> Answer:
        """direction: a concept the user chose (skips exploring); otherwise the creativity engine sets one."""
        from .. import creative
        status = on_status or (lambda m: None)
        trace = [f"Design model: {self.model}"]
        if direction and isinstance(direction.get("chosen"), dict):
            d = dict(direction, chosen=creative._clean_concept(direction["chosen"]))
            d.setdefault("concepts", [d["chosen"]])
            d.setdefault("pick", 0)
        else:
            d = creative.direct(question, self.llm, self.model, effort or "think", on_status)
        from .. import taste
        style, purpose = taste.for_design(question)
        prompt = question
        if d:
            c = d["chosen"]
            prompt = f"{question}\n\n{creative.brief(d)}"
            trace.insert(0, f"Creative direction: “{c['name']}” — {c['idea']}"
                         + (f" (chosen from {len(d['concepts'])} concepts)" if len(d.get("concepts", [])) > 1 else ""))
            if c.get("palette_notes"):
                trace.append("Palette made accessible: " + "; ".join(c["palette_notes"]))
        if style:
            prompt += "\n\n" + taste.brief(style, purpose) + ("\\n\\nThe saved style above wins over the creative direction's colours, fonts and shapes where they disagree." if d else "")
            trace.insert(0, f"Followed your learned {'logo' if purpose == 'logo' else 'design'} style “{style['name']}” "
                            "(Settings → Taste engine).")
        status(f"designing with {self.model}")
        reply = self._ask(prompt, on_token=on_token)
        html = first_html(reply)
        if not html:
            return Answer(reply.strip(), f"design:{self.model}", 0.5, ["The model did not return an HTML page."],
                          format="markdown", meta={"kind": "likely"})
        meta = {"kind": "draft", "html": html.strip()}
        if style:
            meta["style"] = {"id": style["id"], "name": style["name"]}
        if d:
            status("embedding the chosen fonts")
            meta["html"] = creative.embed_fonts(meta["html"], d["chosen"], on_status)
            meta["creative"] = creative.summary(d)
        return Answer(prose(reply), f"design:{self.model}", 0.6, trace, format="design", meta=meta)

    def revise(self, request: str, html: str, on_token=None, on_status=None) -> Answer:
        """Apply a follow-up change ("make the header blue") to an earlier page."""
        if on_status:
            on_status(f"revising the page with {self.model}")
        html, fonts = strip_fonts(html)
        reply = self._ask("Current page:\n```html\n" + html + "\n```\n\nChange requested: " + request +
                          "\n\nApply exactly that change, keep everything else (content, structure, quality, "
                          "accessibility). Return the complete revised document in one ```html block, then one short "
                          "line per change.", on_token=on_token, temperature=0.3)
        new = first_html(reply)
        if not new:
            return Answer(reply.strip(), f"design:{self.model}", 0.5, ["The model did not return a revised page."],
                          format="markdown", meta={"kind": "likely"})
        return Answer(prose(reply), f"design:{self.model}", 0.6, [f"Design model: {self.model}", "Revised the earlier page"],
                      format="design", meta={"kind": "draft", "html": put_fonts(new.strip(), fonts)})

    def fix(self, question: str, html: str, issues: list) -> dict:
        """Repair a page given machine-found issues. Returns {html, notes}."""
        listing = "\n".join(f"- {i}" for i in issues[:25])
        html, fonts = strip_fonts(html)
        reply = self._ask(
            "Original request:\n" + question + "\n\nCurrent page:\n```html\n" + html + "\n```\n\n"
            "Automated checks of the rendered page at 375px, 768px and 1280px found these problems:\n"
            + listing + "\n\nFix every problem while keeping the design intent and quality. Return the complete "
            "corrected document in one ```html block, then one short line per fix.", temperature=0.2)
        new = first_html(reply)
        return {"html": put_fonts((new or html).strip(), fonts), "notes": prose(reply), "changed": bool(new)}


_FONT_TAG = re.compile(r"<style id=\"oracle-fonts\">.*?</style>\s*", re.S)


def strip_fonts(html: str) -> tuple:
    """Take ORACLE's embedded fonts out (hundreds of KB the model doesn't need to read or copy)."""
    m = _FONT_TAG.search(html or "")
    return (_FONT_TAG.sub("", html), m.group(0).strip()) if m else (html, "")


def put_fonts(html: str, tag: str) -> str:
    if not tag or "oracle-fonts" in html:
        return html
    if re.search(r"</head>", html, re.I):
        return re.sub(r"</head>", tag + "\n</head>", html, count=1, flags=re.I)
    return tag + html


def designs_dir() -> Path:
    home = Path.home()
    base = home / "Documents" if (home / "Documents").is_dir() else home
    d = base / "ORACLE Designs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_design(html: str, title_hint: str = "design") -> Path:
    m = re.search(r"<title>(.*?)</title>", html, re.S | re.I)
    name = (m.group(1) if m else title_hint).strip() or "design"
    slug = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()[:60] or "design"
    path = designs_dir() / f"{slug}-{time.strftime('%Y%m%d-%H%M%S')}.html"
    path.write_text(html, encoding="utf-8")
    return path
