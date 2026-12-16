"""ORACLE's UX/UI designer: the craft brief shared by the design engine and the coding agent.

It encodes what makes polished product screens feel designed rather than assembled: a real identity,
a themed layered palette, a confident type system, intelligent in-world copy and composed components."""
import re

CRAFT = """UX/UI DESIGNER BRIEF. Work like a senior product designer at a top studio; the result must look art-directed, not templated.
Identity
- Give the product a real identity: a name lockup (icon tile or emblem in inline SVG + wordmark, optional sub-label in spaced small caps), and a voice that fits its world.
- Pick a theme from the domain (e.g. tactical/military, studio/audio, editorial, clinical) and let it drive palette, motifs and copy.
Colour and surface
- Layered dark or light theme: a deep background, 2 raised surface tones, hairline borders (1px, low-alpha), ONE signature accent used with intent. Contrast 4.5:1 for text.
- Depth from subtle radial glows, faint grid/dot/ring patterns, soft inner borders; never loud gradients or heavy drop shadows.
Typography
- Display headline: large (clamp), heavy, tight tracking (-0.02em to -0.04em), short; put the key phrase in the accent colour (two-tone emphasis).
- Eyebrow labels and meta text: small uppercase with wide letter-spacing (0.12em-0.24em), muted colour. Body copy: comfortable 15-17px, 1.5-1.6 line-height, max ~60ch.
Components
- Status chips/pills (a dot + short state, e.g. "SYSTEMS NOMINAL", "Private · on-device"), icon buttons, segmented choices.
- CTAs: one solid primary and one outlined secondary, both with a directional arrow/icon; microcopy under them explaining what happens.
- Numbered section cards ("01 SOURCE / INPUT") with the title left and a meta label right; option rows = icon tile + title + one-line subtitle + radio/check; dashed drop zones with an icon tile, an instruction and a fallback link.
- Consistent radii (one small, one large), 4/8px spacing rhythm, aligned edges, generous padding; every element has hover, focus-visible, active and disabled states.
Copy and intelligence
- Specific, in-world, benefit-led copy; never lorem ipsum or generic "Welcome to our app". Labels say what things do; empty states tell the user what to do next.
- Anticipate the user's flow: sensible defaults, a demo/sample path, clear progress and state feedback, and useful meta (versions, counts, status) in a footer row.
Layout
- Mobile-first, then scale up to a composed desktop layout (grid, not a stretched phone). No horizontal scrolling. Respect prefers-reduced-motion; motion is short and purposeful."""

REVIEW = """Before you finish, review the interface like a design lead and fix what fails:
1. Does it have a distinct identity (lockup, theme, signature accent) rather than a generic template look?
2. Is the hierarchy obvious in 3 seconds: eyebrow -> headline with accent emphasis -> body -> primary CTA?
3. Are spacing, radii, borders and type sizes consistent tokens (CSS custom properties), not one-off values?
4. Is every piece of copy specific to this product, and does every control have hover/focus/disabled states?
5. Does it work at 375px and at 1280px, with contrast >= 4.5:1 and visible focus?"""

_UI = re.compile(r"\b(web ?site|web ?page|landing|page|screen|site|app|ui|ux|interface|front-?end|dashboard|css|html|"
                 r"component|layout|style|restyle|redesign|design|theme|mobile|react|vue|svelte|tailwind|button|form)\b", re.I)


def is_ui(task: str) -> bool:
    return bool(_UI.search(task or ""))


def agent_brief(task: str, building: bool) -> str:
    """Designer guidance for the coding agent, or '' when the task has no user interface."""
    if not (is_ui(task) or building and re.search(r"\b(app|site|game|tool)\b", task or "", re.I)):
        return ""
    return ("\n\nYou are also the project's UX/UI designer. For any user interface you create or change:\n" + CRAFT +
            "\nPut design tokens in one place (CSS custom properties or the framework's theme) and reuse them."
            "\n\n" + REVIEW + "\nOnly call done after this review; mention the design decisions in the summary.")
