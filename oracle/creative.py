"""The creativity engine: creative direction before anything is designed.

A good designer doesn't start drawing. They work out who it's for and what it must achieve,
explore several genuinely different ideas, judge them honestly, and develop the strongest one.
ORACLE does the same:

  1. understand  the request: what it is, audience, goal, tone, constraints, and the sensible
                 assumptions where the request is silent (stated, so you can correct them);
  2. diverge     several distinct concepts, each a complete direction: idea, why it fits,
                 palette, type pairing, layout, imagery, motifs, real copy;
  3. converge    a critic scores each concept on relevance, clarity, audience fit, originality
                 and feasibility, picks one, and says how to make it stronger;
  4. refine      (All in) the chosen concept is developed with the critic's notes;
  5. guarantee   the palette is adjusted until text meets WCAG contrast, and the fonts come from
                 a real catalogue, embedded into the page so it renders exactly as intended.

The level of effort decides the depth: Instant goes straight to one direction, Think explores
three, All in explores five and refines the winner. The other concepts are kept, so any of
them can be tried with one click.
"""
from __future__ import annotations

import base64
import json
import re

DIRECTOR_SYSTEM = """You are an award-winning creative director. Before anything is designed, you set the creative
direction. Read the request carefully and infer what is not said, the way an expert would (industry norms, audience
expectations, the brand's likely personality, practical constraints). Then propose {n} GENUINELY DIFFERENT concepts:
different ideas, moods and visual languages, not variations of one. Every concept must be relevant and appropriate
for the audience and goal; originality must serve the message, never fight it.

Fonts: choose heading and body fonts ONLY from this list (family: look):
{fonts}
Body fonts must be highly readable (e.g. Inter, Poppins, Montserrat, Space Grotesk, Cormorant Garamond for elegant
long-form, Barlow Condensed only for short UI). Colours as #rrggbb.

Reply with JSON only:
{{"understanding": {{"what": "...", "audience": "...", "goal": "...", "tone": "...",
  "constraints": ["..."], "assumptions": ["..."]}},
 "concepts": [{{"name": "2-4 word name", "idea": "the core idea in one sentence", "why": "why it fits this audience and goal",
   "mood": "3-5 adjectives", "palette": {{"bg": "#", "surface": "#", "text": "#", "muted": "#", "primary": "#", "accent": "#"}},
   "fonts": {{"heading": "...", "body": "..."}}, "layout": "the page structure and grid in one or two sentences",
   "imagery": "illustration/photo/icon approach (built with CSS/SVG)", "motifs": "signature visual details",
   "copy": {{"headline": "...", "subhead": "...", "cta": "..."}}}}]}}"""

CRITIC_SYSTEM = """You are a demanding design critic. Score each concept 1-10 on: relevance (does it answer the request
and suit the subject), clarity (instantly understood, clear hierarchy), audience (fits who it's for), originality
(memorable without being gimmicky) and feasibility (can be built well as one responsive HTML page with CSS/SVG).
Be honest; penalise anything generic, off-brand, inaccessible or confusing. Pick the best overall (relevance and
audience fit matter most). Reply with JSON only:
{"scores": [{"name": "...", "relevance": n, "clarity": n, "audience": n, "originality": n, "feasibility": n,
  "note": "one sentence"}], "pick": <index of the best concept, 0-based>, "improve": "how to make the pick stronger"}"""

REFINE_SYSTEM = """You are the creative director again. Develop the chosen concept using the critic's notes: sharpen
the idea, make the copy more specific and compelling, and make the palette/type/layout choices more deliberate.
Keep the same JSON shape as the concept. Reply with the improved concept as JSON only."""

FALLBACK_BODY = "Inter"
SYSTEM_STACK = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
SERIF_STACK = "Georgia, 'Times New Roman', serif"


# ---------------------------------------------------------------- colour

def _rgb(h: str) -> tuple:
    h = str(h or "").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        raise ValueError(h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _hex(rgb) -> str:
    return "#" + "".join(f"{max(0, min(255, round(c))):02x}" for c in rgb)


def luminance(h: str) -> float:
    def ch(c):
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = _rgb(h)
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def contrast(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def ensure_contrast(fg: str, bg: str, target: float = 4.5) -> str:
    """Nudge fg toward black or white (whichever direction helps) until it meets the target on bg."""
    try:
        if contrast(fg, bg) >= target:
            return fg
        r, g, b = _rgb(fg)
    except ValueError:
        return "#111111" if luminance(bg) > 0.4 else "#f5f5f5"
    toward = (0, 0, 0) if luminance(bg) > 0.4 else (255, 255, 255)
    for i in range(1, 21):
        t = i / 20
        cand = _hex((r + (toward[0] - r) * t, g + (toward[1] - g) * t, b + (toward[2] - b) * t))
        if contrast(cand, bg) >= target:
            return cand
    return _hex(toward)


def fix_palette(p: dict) -> tuple:
    """Make the palette accessible. Returns (palette, notes)."""
    notes = []
    out = {}
    defaults = {"bg": "#ffffff", "surface": "#f4f4f6", "text": "#111111", "muted": "#555555",
                "primary": "#3b5bdb", "accent": "#e8590c"}
    for k, v in defaults.items():
        try:
            _rgb(p.get(k))
            out[k] = "#" + str(p[k]).strip().lstrip("#").lower()
        except Exception:
            out[k] = v
    for key, on, target in (("text", "bg", 7.0), ("text", "surface", 4.5), ("muted", "bg", 4.5)):
        fixed = ensure_contrast(out[key], out[on], target)
        if fixed != out[key]:
            notes.append(f"{key} darkened/lightened to {fixed} for contrast on {on}")
            out[key] = fixed
    # text on the primary button
    on_primary = "#ffffff" if contrast("#ffffff", out["primary"]) >= contrast("#111111", out["primary"]) else "#111111"
    if contrast(on_primary, out["primary"]) < 4.5:
        fixed = ensure_contrast(out["primary"], on_primary, 4.5)
        notes.append(f"primary adjusted to {fixed} so button text reads")
        out["primary"] = fixed
    out["on_primary"] = on_primary
    if contrast(out["primary"], out["bg"]) < 3:  # links and focus rings must stand out from the page
        fixed = ensure_contrast(out["primary"], out["bg"], 3.0)
        notes.append(f"primary adjusted to {fixed} to stand out from the background")
        out["primary"] = fixed
        out["on_primary"] = "#ffffff" if contrast("#ffffff", fixed) >= contrast("#111111", fixed) else "#111111"
    return out, notes


# ---------------------------------------------------------------- fonts

def _catalog_names() -> dict:
    from .typefaces import catalog
    return {re.sub(r"[^a-z0-9]", "", k.lower()): k for k in catalog()}


def fix_fonts(f: dict) -> dict:
    names = _catalog_names()
    out = {}
    for role in ("heading", "body"):
        want = re.sub(r"[^a-z0-9]", "", str((f or {}).get(role, "")).lower())
        out[role] = names.get(want) or (FALLBACK_BODY if role == "body" else None)
    if not out["heading"]:
        out["heading"] = out["body"]
    return out


def font_face_css(families: list, progress=None) -> str:
    """@font-face rules with the font files embedded (data: URIs), so the page needs nothing online."""
    from .typefaces import find
    css = []
    for fam in dict.fromkeys(f for f in families if f):
        try:
            path, weight = find(fam, progress=progress)
            if not path:
                continue
            data = base64.b64encode(open(path, "rb").read()).decode()
            fmt = "opentype" if path.lower().endswith(".otf") else "truetype"
            w = "100 900" if "[" in path else "400 700" if not weight else "100 900"
            css.append(f"@font-face{{font-family:'{fam}';src:url(data:font/{'otf' if fmt == 'opentype' else 'ttf'};"
                       f"base64,{data}) format('{fmt}');font-weight:{w};font-display:swap}}")
        except Exception:
            continue
    return "\n".join(css)


def embed_fonts(html: str, direction: dict, progress=None) -> str:
    fonts = (direction or {}).get("fonts") or {}
    css = font_face_css([fonts.get("heading"), fonts.get("body")], progress)
    if not css:
        return html
    tag = f"<style id=\"oracle-fonts\">\n{css}\n</style>"
    if re.search(r"</head>", html, re.I):
        return re.sub(r"</head>", tag + "\n</head>", html, count=1, flags=re.I)
    return tag + html


# ---------------------------------------------------------------- the engine

def _json(raw: str):
    m = re.search(r"\{.*\}", raw or "", re.S)
    return json.loads(m.group(0)) if m else {}


def _clean_concept(c: dict) -> dict:
    c = dict(c or {})
    c["palette"], c["palette_notes"] = fix_palette(c.get("palette") or {})
    c["fonts"] = fix_fonts(c.get("fonts") or {})
    c["copy"] = {k: str((c.get("copy") or {}).get(k, ""))[:200] for k in ("headline", "subhead", "cta")}
    for k in ("name", "idea", "why", "mood", "layout", "imagery", "motifs"):
        c[k] = str(c.get(k, ""))[:600]
    return c


def direct(request: str, llm, model: str | None = None, effort: str = "think", on_status=None) -> dict | None:
    """Creative direction for a design request. Returns {understanding, concepts, pick, scores, improve, chosen}."""
    from . import effort as eff
    from .typefaces import catalog_text
    say = on_status or (lambda m: None)
    level = eff.level(effort)
    n = {"instant": 1, "think": 3, "deep": 5}[level]
    gen = lambda prompt, system, t: llm.generate(prompt, system=system, model=model, temperature=t)
    say("creative direction: understanding the brief" + (f" and exploring {n} concepts" if n > 1 else ""))
    try:
        data = _json(gen(f"Request: {request}", DIRECTOR_SYSTEM.format(n=n, fonts=catalog_text()), 0.9))
    except Exception:
        return None
    concepts = [_clean_concept(c) for c in (data.get("concepts") or []) if isinstance(c, dict)][:n]
    if not concepts:
        return None
    out = {"understanding": data.get("understanding") or {}, "concepts": concepts, "pick": 0, "scores": [],
           "improve": "", "level": level}
    if len(concepts) > 1:
        say(f"creative direction: critiquing {len(concepts)} concepts")
        try:
            crit = _json(gen("Request: " + request + "\n\nConcepts:\n" + json.dumps(
                [{k: c[k] for k in ("name", "idea", "why", "mood", "layout", "imagery", "copy")} for c in concepts],
                indent=1), CRITIC_SYSTEM, 0.2))
            out["scores"] = crit.get("scores") or []
            p = crit.get("pick")
            out["pick"] = p if isinstance(p, int) and 0 <= p < len(concepts) else _best(out["scores"])
            out["improve"] = str(crit.get("improve") or "")[:600]
        except Exception:
            pass
    if level == "deep" and out["improve"]:
        say("creative direction: refining the chosen concept")
        try:
            better = _json(gen("Request: " + request + "\n\nChosen concept:\n" + json.dumps(concepts[out["pick"]])
                               + "\n\nCritic's notes: " + out["improve"], REFINE_SYSTEM, 0.6))
            if better.get("idea"):
                concepts[out["pick"]] = _clean_concept(dict(concepts[out["pick"]], **better))
        except Exception:
            pass
    out["chosen"] = concepts[out["pick"]]
    return out


def _best(scores: list) -> int:
    def total(s):
        return sum(float(s.get(k) or 0) * w for k, w in (("relevance", 2), ("audience", 1.5), ("clarity", 1.2),
                                                          ("originality", 1), ("feasibility", 1)))
    return max(range(len(scores)), key=lambda i: total(scores[i])) if scores else 0


def brief(direction: dict) -> str:
    """The chosen direction as instructions for the design model."""
    c = direction.get("chosen") or direction
    u = direction.get("understanding") or {}
    p, f, copy = c["palette"], c["fonts"], c.get("copy") or {}
    head_stack = f"'{f['heading']}', " + (SERIF_STACK if re.search(r"cinzel|cormorant|playfair|abril|serif|marcellus|fell|old standard|spectral|bevan|ultra|alfa slab", f["heading"], re.I) else SYSTEM_STACK)
    lines = ["CREATIVE DIRECTION (decided by the art director; follow it faithfully):"]
    if u:
        lines.append(f"- Brief: {u.get('what', '')}. Audience: {u.get('audience', '')}. Goal: {u.get('goal', '')}. "
                     f"Tone: {u.get('tone', '')}.")
        if u.get("constraints"):
            lines.append("- Constraints: " + "; ".join(map(str, u["constraints"]))[:500])
    lines += [f"- Concept \"{c['name']}\": {c['idea']} ({c['mood']})",
              f"- Layout: {c['layout']}", f"- Imagery (CSS/inline SVG only): {c['imagery']}",
              f"- Signature details: {c['motifs']}",
              f"- Colours (already contrast-checked, use exactly): background {p['bg']}, surfaces {p['surface']}, "
              f"text {p['text']}, secondary text {p['muted']}, primary {p['primary']} with {p['on_primary']} text on it, "
              f"accent {p['accent']} (sparingly).",
              f"- Type: headings font-family: {head_stack}; body font-family: '{f['body']}', {SYSTEM_STACK}. "
              "These fonts are embedded by ORACLE: just use the family names; do not add any font links.",
              f"- Copy: headline \"{copy.get('headline', '')}\", subhead \"{copy.get('subhead', '')}\", "
              f"main call to action \"{copy.get('cta', '')}\". Write the rest of the copy in the same voice, specific "
              "and realistic."]
    if direction.get("improve"):
        lines.append(f"- Critic's note to act on: {direction['improve']}")
    return "\n".join(lines)


def summary(direction: dict) -> dict:
    """What the window shows: the understanding, every concept (scores too), and which was chosen."""
    scores = {str(s.get("name", "")).lower(): s for s in direction.get("scores") or []}
    return {"understanding": direction.get("understanding") or {}, "pick": direction.get("pick", 0),
            "improve": direction.get("improve", ""), "level": direction.get("level"),
            "concepts": [dict(c, score=scores.get(c["name"].lower())) for c in direction.get("concepts", [])]}
