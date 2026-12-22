"""A modern design foundation for web projects the coding agent builds from scratch.

Small local models write plain, dated CSS when they start from nothing. Seeding a new web project with a
carefully made foundation (fluid type, a layered colour system, real components, motion) means every page starts
from a current, polished baseline, and the model spends its effort on the page's own identity and content.
The project's own css/style.css overrides the tokens (accent, fonts, radius) to give it its look."""
from __future__ import annotations

import re

FRAMEWORKS = re.compile(r"\b(react|next\.?js|vue|nuxt|svelte|angular|tailwind|bootstrap|astro|vite|solid ?js|"
                        r"flask|django|fastapi|express|node|python|rust|golang|java|c\+\+|c#|cli|command[- ]line|"
                        r"script|backend|server|bot|discord|terminal)\b", re.I)
WEB = re.compile(r"\b(web ?site|web ?page|landing|page|site|portfolio|blog|dashboard|web ?app|app|game|tool|"
                 r"store|shop|calculator|tracker|timer|editor|player|planner|quiz|form|ui|interface)\b", re.I)

BASE_CSS = r"""/* base.css: ORACLE's design foundation. Override the tokens in style.css to give the project its own look. */
:root{
  --font-sans:"Inter",ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --font-display:var(--font-sans);
  --font-mono:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  --accent:#6d5efc; --accent-2:#22d3ee; --accent-ink:#fff;
  --bg:#0b0d12; --surface:#12151c; --surface-2:#191d27; --surface-3:#222736;
  --text:#eef0f6; --muted:#a1a8b8; --subtle:#6b7385;
  --line:rgba(255,255,255,.08); --line-strong:rgba(255,255,255,.16);
  --success:#22c55e; --warning:#f59e0b; --danger:#ef4444;
  --radius-sm:8px; --radius:14px; --radius-lg:22px; --radius-full:999px;
  --shadow-sm:0 1px 2px rgba(0,0,0,.25);
  --shadow:0 8px 24px -8px rgba(0,0,0,.45),0 2px 6px rgba(0,0,0,.2);
  --shadow-lg:0 30px 60px -20px rgba(0,0,0,.6),0 10px 24px -12px rgba(0,0,0,.4);
  --glow:0 0 0 1px color-mix(in srgb,var(--accent) 45%,transparent),0 10px 40px -10px color-mix(in srgb,var(--accent) 60%,transparent);
  --space-1:4px;--space-2:8px;--space-3:12px;--space-4:16px;--space-5:24px;--space-6:32px;--space-7:48px;--space-8:64px;--space-9:96px;--space-10:128px;
  --step--1:clamp(.8rem,.78rem + .1vw,.875rem); --step-0:clamp(1rem,.96rem + .2vw,1.0625rem);
  --step-1:clamp(1.2rem,1.1rem + .4vw,1.4rem); --step-2:clamp(1.5rem,1.3rem + .9vw,2rem);
  --step-3:clamp(2rem,1.6rem + 1.8vw,3rem); --step-4:clamp(2.6rem,1.9rem + 3.2vw,4.5rem); --step-5:clamp(3.2rem,2.2rem + 5vw,6.5rem);
  --container:1180px; --ease:cubic-bezier(.2,.7,.2,1); --dur:.22s;
  color-scheme:dark;
}
[data-theme="light"],.theme-light{
  --bg:#fbfbfd; --surface:#ffffff; --surface-2:#f3f4f8; --surface-3:#e9ebf2;
  --text:#0f1222; --muted:#545b6e; --subtle:#8a91a3;
  --line:rgba(15,18,34,.08); --line-strong:rgba(15,18,34,.16);
  --shadow:0 8px 24px -10px rgba(15,18,34,.18),0 2px 6px rgba(15,18,34,.06);
  --shadow-lg:0 30px 60px -24px rgba(15,18,34,.25),0 10px 24px -14px rgba(15,18,34,.12);
  color-scheme:light;
}

/* reset */
*,*::before,*::after{box-sizing:border-box}
*{margin:0}
html{-webkit-text-size-adjust:100%;text-size-adjust:100%;scroll-behavior:smooth}
body{min-height:100dvh;background:var(--bg);color:var(--text);font:400 var(--step-0)/1.6 var(--font-sans);
  -webkit-font-smoothing:antialiased;-moz-osx-font-smoothing:grayscale;text-rendering:optimizeLegibility;overflow-x:hidden}
img,picture,video,canvas,svg{display:block;max-width:100%}
input,button,textarea,select{font:inherit;color:inherit}
p,h1,h2,h3,h4,h5,h6{overflow-wrap:break-word}
a{color:inherit;text-decoration-color:color-mix(in srgb,currentColor 35%,transparent);text-underline-offset:.2em}
::selection{background:color-mix(in srgb,var(--accent) 35%,transparent)}
:focus-visible{outline:2px solid var(--accent);outline-offset:3px;border-radius:6px}

/* type */
h1,h2,h3,h4{font-family:var(--font-display);line-height:1.08;letter-spacing:-.025em;font-weight:700;text-wrap:balance}
h1,.display{font-size:var(--step-5);letter-spacing:-.04em;font-weight:800}
h2{font-size:var(--step-4);letter-spacing:-.035em}
h3{font-size:var(--step-2)}
h4{font-size:var(--step-1)}
p{text-wrap:pretty}
.lead{font-size:var(--step-1);color:var(--muted);line-height:1.55;max-width:60ch}
.muted{color:var(--muted)} .subtle{color:var(--subtle)} .small{font-size:var(--step--1)}
.eyebrow{display:inline-flex;align-items:center;gap:.5em;font:600 var(--step--1)/1 var(--font-sans);text-transform:uppercase;
  letter-spacing:.16em;color:var(--accent)}
.gradient-text{background:linear-gradient(100deg,var(--accent),var(--accent-2));-webkit-background-clip:text;background-clip:text;color:transparent}
.mono{font-family:var(--font-mono)}
code,kbd{font-family:var(--font-mono);font-size:.9em;background:var(--surface-2);border:1px solid var(--line);border-radius:6px;padding:.1em .4em}

/* layout */
.container{width:min(100% - 2*var(--space-5),var(--container));margin-inline:auto}
.section{padding-block:clamp(var(--space-8),10vw,var(--space-10))}
.stack{display:flex;flex-direction:column;gap:var(--gap,var(--space-4))}
.cluster{display:flex;flex-wrap:wrap;align-items:center;gap:var(--gap,var(--space-3))}
.split{display:flex;align-items:center;justify-content:space-between;gap:var(--space-4);flex-wrap:wrap}
.grid{display:grid;gap:var(--gap,var(--space-5));grid-template-columns:repeat(auto-fit,minmax(min(100%,var(--min,260px)),1fr))}
.center{text-align:center;margin-inline:auto}
.center .lead{margin-inline:auto}
.stack>.badge,.stack>.eyebrow,.stack>.btn{align-self:flex-start}
.center.stack>*{align-self:center}
.center.stack>h1,.center.stack>h2,.center.stack>p,.center.stack>.cluster{align-self:stretch}

/* surfaces */
.card{background:linear-gradient(180deg,color-mix(in srgb,var(--surface-2) 70%,transparent),var(--surface));
  border:1px solid var(--line);border-radius:var(--radius-lg);padding:var(--space-6);box-shadow:var(--shadow-sm);
  transition:transform var(--dur) var(--ease),border-color var(--dur) var(--ease),box-shadow var(--dur) var(--ease)}
.card.interactive:hover,a.card:hover{transform:translateY(-3px);border-color:var(--line-strong);box-shadow:var(--shadow)}
.glass{background:color-mix(in srgb,var(--surface) 65%,transparent);backdrop-filter:blur(16px) saturate(140%);
  -webkit-backdrop-filter:blur(16px) saturate(140%);border:1px solid var(--line)}
.icon-tile{display:grid;place-items:center;width:44px;height:44px;border-radius:12px;color:var(--accent);
  background:color-mix(in srgb,var(--accent) 14%,transparent);border:1px solid color-mix(in srgb,var(--accent) 30%,transparent)}
.icon-tile svg{width:22px;height:22px}
.divider{height:1px;background:var(--line);border:0}

/* backgrounds */
.bg-glow{position:relative;isolation:isolate}
.bg-glow::before{content:"";position:absolute;inset:-20% -10% auto;height:80%;z-index:-1;pointer-events:none;
  background:radial-gradient(50% 50% at 30% 30%,color-mix(in srgb,var(--accent) 35%,transparent),transparent 70%),
             radial-gradient(40% 40% at 75% 20%,color-mix(in srgb,var(--accent-2) 25%,transparent),transparent 70%);filter:blur(40px)}
.bg-grid{background-image:linear-gradient(var(--line) 1px,transparent 1px),linear-gradient(90deg,var(--line) 1px,transparent 1px);
  background-size:56px 56px;mask-image:radial-gradient(ellipse at center,#000 30%,transparent 75%)}
.bg-dots{background-image:radial-gradient(var(--line-strong) 1px,transparent 1px);background-size:22px 22px}

/* buttons */
.btn{--b:var(--surface-2);display:inline-flex;align-items:center;justify-content:center;gap:.55em;min-height:44px;padding:.7em 1.25em;
  border-radius:var(--radius-full);border:1px solid var(--line-strong);background:var(--b);color:var(--text);font-weight:600;
  font-size:.95rem;line-height:1;text-decoration:none;cursor:pointer;white-space:nowrap;user-select:none;
  transition:transform var(--dur) var(--ease),background var(--dur) var(--ease),box-shadow var(--dur) var(--ease),border-color var(--dur) var(--ease)}
.btn:hover{transform:translateY(-1px);border-color:color-mix(in srgb,var(--text) 30%,transparent)}
.btn:active{transform:translateY(0) scale(.98)}
.btn:disabled,.btn[aria-disabled="true"]{opacity:.5;cursor:not-allowed;transform:none}
.btn svg{width:1.1em;height:1.1em}
.btn-primary{background:var(--accent);border-color:transparent;color:var(--accent-ink);box-shadow:0 8px 24px -10px var(--accent)}
.btn-primary:hover{background:color-mix(in srgb,var(--accent) 88%,#fff);box-shadow:var(--glow)}
.btn-ghost{background:transparent;border-color:transparent}
.btn-ghost:hover{background:var(--surface-2)}
.btn-lg{min-height:52px;padding:.9em 1.6em;font-size:1.02rem}
.btn-sm{min-height:34px;padding:.5em .9em;font-size:.85rem}
.btn-icon{width:44px;padding:0}

/* badges, chips */
.badge{display:inline-flex;align-items:center;gap:.45em;padding:.35em .8em;border-radius:var(--radius-full);font-size:var(--step--1);
  font-weight:600;background:var(--surface-2);border:1px solid var(--line);color:var(--muted)}
.badge .dot{width:7px;height:7px;border-radius:50%;background:var(--success);box-shadow:0 0 0 3px color-mix(in srgb,var(--success) 25%,transparent)}
.badge-accent{color:var(--accent);background:color-mix(in srgb,var(--accent) 12%,transparent);border-color:color-mix(in srgb,var(--accent) 30%,transparent)}

/* nav */
.nav{position:sticky;top:0;z-index:50;border-bottom:1px solid var(--line);
  background:color-mix(in srgb,var(--bg) 72%,transparent);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px)}
.nav .container{display:flex;align-items:center;justify-content:space-between;gap:var(--space-4);min-height:68px}
.nav-links{display:flex;gap:var(--space-1);list-style:none;padding:0}
.nav-links a{padding:.5em .85em;border-radius:var(--radius-full);text-decoration:none;color:var(--muted);font-weight:500;font-size:.95rem;
  transition:color var(--dur),background var(--dur)}
.nav-links a:hover,.nav-links a[aria-current="page"]{color:var(--text);background:var(--surface-2)}
.brand{display:inline-flex;align-items:center;gap:.6em;font-weight:800;letter-spacing:-.02em;text-decoration:none;font-size:1.1rem}
@media (max-width:760px){.nav-links{display:none}}

/* forms */
.field{display:flex;flex-direction:column;gap:.45em}
.label{font-size:var(--step--1);font-weight:600;color:var(--muted)}
.input,.select,.textarea{width:100%;min-height:46px;padding:.7em .95em;border-radius:var(--radius);border:1px solid var(--line-strong);
  background:var(--surface);color:var(--text);transition:border-color var(--dur),box-shadow var(--dur)}
.textarea{min-height:120px;resize:vertical}
.input::placeholder,.textarea::placeholder{color:var(--subtle)}
.input:focus,.select:focus,.textarea:focus{outline:none;border-color:var(--accent);box-shadow:0 0 0 4px color-mix(in srgb,var(--accent) 22%,transparent)}

/* tables, lists */
.table{width:100%;border-collapse:collapse;font-size:.95rem}
.table th{text-align:left;font-size:var(--step--1);text-transform:uppercase;letter-spacing:.08em;color:var(--subtle);font-weight:600}
.table th,.table td{padding:.85em 1em;border-bottom:1px solid var(--line)}
.table tr:hover td{background:color-mix(in srgb,var(--surface-2) 50%,transparent)}
.check-list{list-style:none;padding:0;display:grid;gap:.6em}
.check-list li{display:flex;gap:.6em;align-items:flex-start}
.check-list li::before{content:"";flex:none;width:1.15em;height:1.15em;margin-top:.25em;border-radius:50%;
  background:var(--accent) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='3.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M5 12l5 5L20 7'/%3E%3C/svg%3E") center/62% no-repeat}

/* stats, footer */
.stat-value{font:800 var(--step-3)/1 var(--font-display);letter-spacing:-.03em}
.stat-label{color:var(--muted);font-size:var(--step--1);margin-top:.4em}
.footer{border-top:1px solid var(--line);padding-block:var(--space-7);color:var(--muted);font-size:.92rem}

/* motion */
@keyframes fade-up{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes float{50%{transform:translateY(-8px)}}
@keyframes pulse-ring{0%{box-shadow:0 0 0 0 color-mix(in srgb,var(--accent) 50%,transparent)}100%{box-shadow:0 0 0 14px transparent}}
.animate-in{animation:fade-up .7s var(--ease) both}
.delay-1{animation-delay:.08s}.delay-2{animation-delay:.16s}.delay-3{animation-delay:.24s}.delay-4{animation-delay:.32s}
.reveal{opacity:0;transform:translateY(18px);transition:opacity .7s var(--ease),transform .7s var(--ease)}
.reveal.is-visible{opacity:1;transform:none}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;
  transition-duration:.01ms!important;scroll-behavior:auto!important}.reveal{opacity:1;transform:none}}

/* helpers */
.sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}
.hide-mobile{} @media (max-width:760px){.hide-mobile{display:none!important}}
"""

GUIDE = """
DESIGN FOUNDATION (already in the project): css/base.css is a modern design system ORACLE wrote for you. Link it FIRST,
then your own css/style.css:
  <link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="css/base.css"><link rel="stylesheet" href="css/style.css">
Do NOT rewrite or copy base.css. Build on it:
- Tokens (override in style.css :root to give the product ITS OWN identity, never keep the defaults blindly):
  --accent --accent-2 --bg --surface --surface-2 --surface-3 --text --muted --subtle --line --line-strong
  --font-sans --font-display (e.g. a Google font like "Space Grotesk", "Sora", "Instrument Serif", "Fraunces", "Manrope")
  --radius-sm --radius --radius-lg; spacing --space-1..10; fluid type --step--1..5; --shadow --shadow-lg --glow.
  Dark by default; add data-theme="light" on <html> for a light design.
- Classes: container section stack cluster split grid (set --min/--gap inline) center | h1/.display h2 h3 .lead .eyebrow
  .gradient-text .muted .small | card (+ .interactive) glass icon-tile divider | bg-glow bg-grid bg-dots |
  btn btn-primary btn-ghost btn-lg btn-sm btn-icon | badge (+ <span class="dot">) badge-accent | nav brand nav-links |
  field label input select textarea | table check-list | stat-value stat-label footer |
  animate-in delay-1..4, reveal (+ add .is-visible with an IntersectionObserver), sr-only hide-mobile.
- style.css is where the real design happens: the hero composition, product-specific components, illustrations made of
  CSS/inline SVG, layout details, hover states and section rhythm. Aim for the quality of a top 2025 product site
  (Linear, Vercel, Stripe, Raycast): generous whitespace, strong type hierarchy, one confident accent, layered depth.
- Icons: inline SVG (24x24 viewBox, stroke="currentColor", stroke-width 2, round caps), never emoji as icons, never
  image files you don't have. Imagery: CSS/SVG compositions, gradients, mock UI cards; or https://images.unsplash.com
  photo URLs only if real photos are essential.
- Real, specific content: product name, believable copy, numbers, testimonials with names, FAQs. Never lorem ipsum.
- Put JavaScript in js/main.js (defer). Interactions should actually work."""


def wants_kit(task: str, building: bool) -> bool:
    """A new plain-web project (no framework or non-web language named)."""
    if not building:
        return False
    t = task or ""
    return bool(WEB.search(t)) and not FRAMEWORKS.search(t)


def seed(tools) -> str:
    """Write css/base.css into the project (tracked like the agent's own changes, so it can be undone)."""
    tools.write("css/base.css", BASE_CSS)
    return GUIDE
