"""Answers from the web that think, not just summarise.

Three kinds of question get three ways of working:

  opinion  "what's the best restaurant in Seattle?", "which laptop should I buy?"
           ORACLE reads several independent sources (critics, guides, reviews), weighs what
           recurs across them, how credible and recent each is, and what kind of "best" you
           probably mean, then commits: a clear pick with the reasons, strong alternatives by
           category, and how sure it is.
  howto    "step-by-step instructions to install X on Linux"
           ORACLE keeps researching until it has the full procedure (prerequisites, the right
           commands for your system, how to check it worked), then writes numbered steps with
           every command in its own copy-ready box. Commands target the computer ORACLE runs on
           (e.g. CachyOS/Arch with pacman) unless you name another system.
  fact     everything else: a direct, cited answer.

Research is iterative: after the first search the model lists what's still missing and
searches again (up to 1, 2 or 3 extra rounds for Instant, Think and All in).
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil

_OPINION = re.compile(
    r"\b(best|top \d*|greatest|worst|should i|which (is|one|should)|recommend|recommendation|worth (it|buying)|"
    r"better|vs\.?|versus|favou?rite|must[- ]see|must[- ]try|overrated|underrated|ideal|pick)\b", re.I)
_HOWTO = re.compile(
    r"\b(how (do|can|should) i|how to|step[- ]by[- ]step|steps? (to|for)|instructions?|guide|tutorial|walk me through|"
    r"install|set ?up|configure|enable|disable|uninstall|upgrade|update|compile|build from source|deploy|fix|"
    r"troubleshoot|mount|partition|flash)\b", re.I)


def intent(question: str) -> str:
    q = question.strip()
    if _HOWTO.search(q) and not re.search(r"\b(best|recommend|which)\b", q, re.I):
        return "howto"
    if _OPINION.search(q):
        return "opinion"
    return "fact"


def system_context() -> str:
    """What this computer runs, so instructions use the right commands."""
    parts = []
    if os.path.exists("/etc/os-release"):
        info = {}
        try:
            for line in open("/etc/os-release", encoding="utf-8"):
                k, _, v = line.strip().partition("=")
                info[k] = v.strip('"')
        except OSError:
            pass
        name = info.get("PRETTY_NAME") or info.get("NAME") or "Linux"
        like = info.get("ID_LIKE") or info.get("ID") or ""
        parts.append(f"{name}" + (f" (based on {like})" if like and like.lower() not in name.lower() else ""))
        pm = next((p for p in ("pacman", "apt", "dnf", "zypper", "apk", "emerge", "xbps-install", "nix")
                   if shutil.which(p)), None)
        if pm:
            parts.append(f"package manager: {pm}" + (" (AUR helper: " + next(h for h in ("paru", "yay") if shutil.which(h)) + ")"
                                                      if pm == "pacman" and any(shutil.which(h) for h in ("paru", "yay")) else ""))
        de = os.environ.get("XDG_CURRENT_DESKTOP") or os.environ.get("DESKTOP_SESSION")
        if de:
            parts.append(f"desktop: {de}")
        sh = os.path.basename(os.environ.get("SHELL", "")) or "bash"
        parts.append(f"shell: {sh}")
    elif platform.system() == "Windows":
        parts.append(f"Windows {platform.release()} (version {platform.version()})")
        parts.append("shell: PowerShell" + ("; winget available" if shutil.which("winget") else ""))
    elif platform.system() == "Darwin":
        parts.append(f"macOS {platform.mac_ver()[0]}" + ("; Homebrew available" if shutil.which("brew") else ""))
    parts.append(f"CPU: {platform.machine()}")
    try:
        from .imagegen import gpu
        g = gpu()
        if g.get("name") and g.get("vendor"):
            parts.append(f"GPU: {g['name']}")
    except Exception:
        pass
    return "; ".join(parts)


GAPS_SYSTEM = """You plan web research. Given a question and the sources found so far, decide whether they are
enough to answer it completely and correctly. For instructions: are the exact commands, prerequisites, the right
package names for the target system, and a way to verify all covered? For recommendations: are there enough
independent, credible, recent sources to compare options? Reply with JSON only:
{"enough": true|false, "queries": ["up to 3 short web search queries that would fill the gaps"]}"""

SYSTEMS = {
    "opinion": """You are ORACLE. The user wants a judgment, not a list. Use the web sources below like a seasoned critic
and reason deductively:
- What recurs across independent sources? Agreement among credible, independent sources outweighs a single list.
- How credible is each source (professional critics, awards, long-standing guides, many consistent reviews) versus
  advertorials, SEO listicles or a single anecdote? How recent is it (closures and changes matter)?
- What does the user most likely mean by "best" here? State that assumption briefly.
Then COMMIT. Format in Markdown:
**My pick: <name>** — one or two sentences why, citing sources like [1][3].
### Why
3-5 bullet points of evidence and reasoning (cite).
### Also excellent
2-4 alternatives, each for a specific kind of person or occasion (best splurge, best value, best for X), cited.
### How sure I am
One or two sentences: confidence, and what would change the pick (e.g. budget, cuisine, neighborhood).
Never hedge into "it depends" without choosing. If sources conflict, say which you trust more and why.
Finish with one line: FINAL ANSWER: <the pick in a few words>""",
    "howto": """You are ORACLE. Write complete, correct step-by-step instructions from the web sources below.
Target system: {system}. Use commands and package names for that system unless the user named another one; if the
sources describe a different system, translate carefully (e.g. apt -> pacman/AUR on Arch) and say so.
Format in Markdown, exactly like this:
**What you'll do:** one sentence. **Time:** rough estimate.
### Before you start
Bullets: prerequisites and anything the user must choose (explain any PLACEHOLDER in capitals here).
### Steps
1. **Short step title** — one or two sentences on what it does and why (cite sources like [2]).

```bash
the single command for this step
```

2. **Next step** — ...

```bash
one command
```

Rules for commands: EVERY command goes in its own ```bash block (PowerShell: ```powershell), exactly ONE command per
block, nothing else inside: no "$" or "#" prompts, no output, no comments, no line numbers. If a step needs several
commands, give each its own block, one after another. Use sudo where needed. Never invent flags or package names;
prefer official documentation.
### Check it worked
A command that proves it worked (own block) and what the user should see.
### If something goes wrong
2-4 short bullets for the likely problems and their fixes.
Finish with one line: FINAL ANSWER: <one-sentence summary>""",
    "fact": """You are ORACLE. Answer the question from the web sources below, reasoning about them: prefer credible,
recent, mutually consistent sources, say which you trust when they disagree, and draw the conclusion they support.
Answer in Markdown: lead with the direct answer, then the supporting detail, citing sources inline like [1] or [2][3].
Strict grounding: every specific fact (name, number, date, quote, event, ranking, price) must come from a source and
carry its citation. Never fill a gap with a guess, an example or a plausible-sounding detail. If the sources don't
contain something, write "The sources I found don't say" for that part. You may add general background from your own
knowledge only if it is not time-sensitive, under a heading "### From general knowledge (not checked)".
Finish with one line: FINAL ANSWER: <the answer in 1-2 sentences, with citations>""",
}


CUTOFF = ("Your training data ends before today's date, so newer shows, films, people, products and events exist that you don't know. Never say something doesn't exist, isn't real or hasn't happened just because you don't know it. "
          "The web sources below are newer than your training: when they mention something, it exists and they win "
          "over your memory. Read every source to the end, including lists and tables (cast lists, episode lists).\n")


def system_prompt(kind: str) -> str:
    s = CUTOFF + SYSTEMS.get(kind, SYSTEMS["fact"])
    return s.replace("{system}", system_context()) if kind == "howto" else s


def missing_queries(question: str, sources: list, llm, model=None) -> list:
    """Ask the model what's still missing; returns follow-up search queries ([] when the sources suffice)."""
    from .search import context_block
    brief = "\n".join(f"[{s['n']}] {s['title']} — {(s.get('text') or s.get('snippet') or '')[:500]}" for s in sources)
    try:
        raw = llm.generate(f"Question: {question}\n\nSources so far:\n{brief}", system=GAPS_SYSTEM, model=model,
                           temperature=0.1)
        m = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(m.group(0)) if m else {}
    except Exception:
        return []
    if data.get("enough"):
        return []
    return [str(q)[:200] for q in (data.get("queries") or []) if isinstance(q, str) and q.strip()][:3]


def deepen(question: str, found: dict, llm, rounds: int, per_query: int = 2, on_status=None, model=None) -> dict:
    """Follow-up searches until the sources cover the question (or the rounds run out)."""
    from . import search
    say = on_status or (lambda m: None)
    sources = list(found["sources"])
    seen = {s["url"] for s in sources}
    done = 0
    for r in range(rounds):
        queries = missing_queries(question, sources, llm, model)
        if not queries:
            break
        for q in queries:
            say(f"researching further: {q}")
            try:
                more = search.research(q, None, n_results=4, n_read=per_query)
            except Exception:
                continue
            for s in more["sources"]:
                if s["url"] in seen or not (s.get("text") or s.get("snippet")):
                    continue
                seen.add(s["url"])
                sources.append(dict(s, n=len(sources) + 1, via=q))
        done += 1
    return dict(found, sources=sources[:16], rounds=done)


CHECK_SYSTEM = """You are ORACLE's fact-checker. You get web sources and a draft answer. Check EVERY specific claim in
the draft (names, numbers, dates, quotes, events, rankings, prices, causes) against the sources.
- Supported by a source: keep it, with a correct [n] citation (fix wrong citation numbers).
- Contradicted by a source: correct it from the source.
- Not in any source: delete it, or, if the answer needs it, keep it only inside a section headed
  "### From general knowledge (not checked)". Never add new facts that are not in the sources.
Keep the draft's structure, tone and Markdown. Output ONLY the corrected answer, then two lines exactly:
REMOVED: <how many unsupported or wrong claims you removed or corrected, a number>
FINAL ANSWER: <the answer in 1-2 sentences, with citations>"""


def check(question: str, draft: str, sources: list, gen) -> tuple:
    """Fact-check a sourced draft. gen(prompt, system) -> text. Returns (checked_text or None, n_fixed)."""
    from .search import context_block
    try:
        out = gen(f"Sources:\n\n{context_block(sources)}\n\nQuestion: {question}\n\nDraft answer:\n{draft}", CHECK_SYSTEM)
    except Exception:
        return None, 0
    m = re.search(r"(?im)^\s*\**REMOVED:?\**:?\s*(\d+)", out or "")
    body = re.sub(r"(?im)^\s*\**REMOVED:?\**:?.*$", "", out or "").strip()
    if len(body) < 40 or len(body) < len(draft) * 0.25:  # the checker broke the answer: keep the draft
        return None, 0
    return body, int(m.group(1)) if m else 0


# ---------------------------------------------------------------- claim-by-claim verification
# The model is not trusted to judge itself: each claim must be backed by a sentence that really occurs in a
# source (checked in code), and every number in the final answer must occur in the sources.

CLAIMS_SYSTEM = """Split the answer into its atomic factual claims: each one short, self-contained, and checkable
(one fact each: who/what/when/where/how many). Skip opinions, advice and wording that states no fact.
Reply with JSON only: [{"claim": "...", "cites": [1, 2]}]"""

VERIFY_ONE = """You verify ONE claim against source excerpts. Read them carefully and literally.
Reply with JSON only: {"verdict": "supported" | "contradicted" | "not_found", "source": <n or null>,
"quote": "<the exact sentence copied character for character from that source that proves or contradicts it>",
"correction": "<if contradicted: the correct fact from the quote>"}
"supported" only if the quote itself states the claim (same names, numbers, dates). Implied or partial = not_found."""

REWRITE_SYSTEM = """Rewrite the draft answer using ONLY the verified facts listed, each with its [n] citation.
Apply every correction. Keep opinions, predictions and speculation that the draft clearly presents as such, as long
as they state no unverified fact. Leave out everything marked unverified, and do not add any other fact, number, name or date.
If the verified facts don't answer the question, say plainly what the sources could not confirm.
Keep it clear and well formatted in Markdown. Finish with one line: FINAL ANSWER: <1-2 sentences with citations>"""

_NUM = re.compile(r"(?<![\w\[])\d[\d,.:/]*\d(?![\w\]])|(?<![\w\[])\d(?![\w\]])")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[“”\"'‘’`]", "", (s or "").lower())).strip()


def _chunks(sources: list) -> list:
    out = []
    for s in sources:
        text = re.sub(r"\s+", " ", str(s.get("text") or s.get("snippet") or ""))
        for i in range(0, len(text), 500):
            out.append((s["n"], text[max(0, i - 100):i + 600]))
    return out


def _best(claim: str, chunks: list, k: int = 4) -> list:
    words = {w for w in re.findall(r"[a-z0-9]{3,}", claim.lower())}
    nums = set(_NUM.findall(claim))
    scored = sorted(chunks, key=lambda c: -(len(words & set(re.findall(r"[a-z0-9]{3,}", c[1].lower())))
                                            + 3 * sum(n in c[1] for n in nums)))
    return scored[:k]


def _numbers(text: str) -> set:
    return {n.replace(",", "").rstrip(".") for n in _NUM.findall(text or "") if len(n.strip(".,")) > 0}


def verify(question: str, draft: str, sources: list, gen, max_claims: int = 14, say=None) -> dict | None:
    """gen(prompt, system) -> text. Returns {"text", "claims": [...], "removed": n} or None when it can't run."""
    say = say or (lambda m: None)
    try:
        raw = gen(f"Answer:\n{draft}", CLAIMS_SYSTEM)
        claims = json.loads(re.search(r"\[.*\]", raw, re.S).group(0))
        claims = [str(c.get("claim", "")).strip() for c in claims if isinstance(c, dict)][:max_claims]
        claims = [c for c in claims if c]
    except Exception:
        return None
    if not claims:
        return None
    chunks, by_n = _chunks(sources), {s["n"]: _norm(str(s.get("text") or s.get("snippet") or "")) for s in sources}
    results = []
    for i, c in enumerate(claims, 1):
        say(f"verifying claim {i} of {len(claims)}")
        ex = "\n\n".join(f"[{n}] …{t}…" for n, t in _best(c, chunks))
        try:
            v = json.loads(re.search(r"\{.*\}", gen(f"Claim: {c}\n\nSource excerpts:\n{ex}", VERIFY_ONE), re.S).group(0))
        except Exception:
            v = {}
        verdict, quote = str(v.get("verdict", "not_found")), str(v.get("quote") or "")
        try:
            n = int(v.get("source"))
        except (TypeError, ValueError):
            n = None
        q = _norm(quote)
        real = n in by_n and len(q) >= 15 and q in by_n[n]  # the quote must really be in that source
        if verdict in ("supported", "contradicted") and not real:
            verdict = "not_found"
        if verdict == "supported" and not _numbers(c) <= _numbers(quote) | _numbers(by_n.get(n, "")):
            verdict = "not_found"  # a number in the claim that the source doesn't have
        results.append({"claim": c, "verdict": verdict, "source": n if real else None, "quote": quote if real else "",
                        "correction": str(v.get("correction") or "") if verdict == "contradicted" else ""})
    facts = "\n".join(
        f"- VERIFIED [{r['source']}]: {r['claim']}" if r["verdict"] == "supported" else
        f"- CORRECTED [{r['source']}]: {r['correction'] or r['quote']} (draft wrongly said: {r['claim']})"
        if r["verdict"] == "contradicted" else f"- UNVERIFIED (leave out): {r['claim']}" for r in results)
    say("rewriting the answer from the verified facts only")
    try:
        text = gen(f"Question: {question}\n\nDraft answer:\n{draft}\n\nFact-check results:\n{facts}", REWRITE_SYSTEM)
    except Exception:
        return None
    allowed = set().union(*(_numbers(s.get("text") or s.get("snippet") or "") for s in sources), _numbers(question))
    text = strip_unsourced_numbers(text, allowed)
    removed = sum(r["verdict"] != "supported" for r in results)
    return {"text": text, "claims": results, "removed": removed}


def strip_unsourced_numbers(text: str, allowed: set) -> str:
    """Drop sentences carrying a number (figure, year, date) that appears in no source. Citations [n] don't count."""
    out = []
    for line in (text or "").splitlines():
        if re.match(r"(?i)\s*\**FINAL ANSWER", line) or line.strip().startswith(("```", "|")):
            out.append(line)
            continue
        parts = re.split(r"(?<=[.!?])\s+", line)
        keep = [p for p in parts if _numbers(re.sub(r"\[\d+\]", "", p)) <= allowed]
        if keep or not line.strip():
            prefix = re.match(r"\s*(?:[-*]|\d+\.)\s+", line)
            joined = " ".join(keep)
            if prefix and keep and not joined.startswith(prefix.group(0).strip()):
                joined = prefix.group(0) + joined
            out.append(joined if keep else line)
    return "\n".join(out)
