"""Deep research: a multi-step investigation that ends in a cited report.

  1. plan       the goal, the sub-questions to answer, and the first searches
  2. search     run the searches and read the pages (several at a time)
  3. gaps       after each round, the model reviews what it has learned and what's still missing,
                then searches again (1, 2 or 3 extra rounds for Instant, Think, All in)
  4. notes      each source is read and boiled down to the facts relevant to the question, with
                its credibility noted; irrelevant sources are dropped
  5. report     an executive summary, key findings with confidence levels, a section per
                sub-question, where sources disagree and why, what remains uncertain, and
                recommendations where useful, every claim cited [n] to the numbered sources

Sizes: Instant ~8 sources, Think ~16, All in ~30.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import re

from .core import Answer

PLAN_SYSTEM = """You are a research lead planning an investigation. Reply with JSON only:
{"goal": "what the user needs to know, precisely", "subquestions": ["4-8 sub-questions that together answer it"],
 "queries": ["web search queries to start with (specific, varied: overviews, data, expert analysis, recent news, critiques)"]}"""

GAPS_SYSTEM = """You review research in progress. Given the goal, the sub-questions and the notes so far, list what's still
missing or weakly supported. Reply with JSON only: {"done": true|false, "queries": ["up to 4 new, specific search queries"]}"""

NOTES_SYSTEM = """Extract what this source says that's relevant to the research goal: key facts, figures (with dates and
units), claims and who makes them. Quote short exact phrases for important numbers. Note the source's credibility
(official/academic/major outlet/blog/marketing) and date if visible. If it's irrelevant, reply only IRRELEVANT."""

REPORT_SYSTEM = """You are a senior research analyst writing the final report from numbered source notes. Requirements:
- Cite every factual claim with the source number(s) like [3] or [2][7]; never cite a number that isn't listed.
- Prefer credible, recent, independent sources; when sources disagree, say so and explain which you trust and why.
- Distinguish established facts from estimates and opinions. Give confidence levels for key findings.
Structure (Markdown):
# <Title>
## Executive summary  (5-8 sentences that answer the question directly)
## Key findings  (bulleted, each with confidence: high/medium/low, cited)
## <one section per sub-question>
## Where sources disagree
## What remains uncertain
## Recommendations / next steps  (if the question calls for them)
Be thorough but tight; no filler."""


def wants_research(q: str) -> bool:
    return bool(re.search(r"\b(deep research|research report|do (some )?research on|research (the|this|about)|"
                          r"literature review|comprehensive (report|overview|analysis)|investigate thoroughly)\b", q, re.I))


def _json(raw, default):
    m = re.search(r"(\{.*\}|\[.*\])", raw or "", re.S)
    try:
        return json.loads(m.group(1)) if m else default
    except Exception:
        return default


class DeepResearch:
    SIZES = {"instant": (4, 1, 8), "think": (6, 2, 16), "deep": (8, 3, 30)}  # first queries, extra rounds, max sources

    def __init__(self, llm, model=None, effort="think", on_token=None, on_status=None, history=None):
        from . import effort as eff
        self.llm, self.model = llm, model or getattr(llm, "model", None)
        self.level = eff.level(effort)
        self.on_token, self.say = on_token, (on_status or (lambda m: None))
        self.history = list(history or [])

    def _gen(self, prompt, system, temperature=0.2, stream=False):
        return self.llm.generate(prompt, system=system, model=self.model, temperature=temperature,
                                 on_token=self.on_token if stream else None)

    def _search(self, queries, sources, seen, limit):
        from . import jobs, search
        for q in queries:
            if len(sources) >= limit:
                break
            jobs.check()
            self.say(f"researching: {q[:80]}")
            try:
                found = search.research(q, None, n_results=6, n_read=3)
            except Exception:
                continue
            for s in found["sources"]:
                if s["url"] in seen or not (s.get("text") or s.get("snippet")):
                    continue
                seen.add(s["url"])
                sources.append({"title": s["title"], "url": s["url"], "text": s.get("text") or s.get("snippet") or "",
                                "query": q})
                if len(sources) >= limit:
                    break

    def run(self, question: str) -> Answer:
        n_q, rounds, limit = self.SIZES[self.level]
        context = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in self.history[-6:])
        self.say("research: planning the investigation")
        plan = _json(self._gen((f"Conversation so far:\n{context}\n\n" if context else "") + f"Research request: {question}",
                               PLAN_SYSTEM), {})
        goal = plan.get("goal") or question
        subs = [str(s) for s in plan.get("subquestions") or []][:8] or [question]
        queries = [str(s) for s in plan.get("queries") or []][:n_q] or [question]
        trace = [f"Goal: {goal}", "Sub-questions:\n" + "\n".join(f"- {s}" for s in subs)]
        sources, seen = [], set()
        self._search(queries, sources, seen, limit)
        done_rounds = 0
        for r in range(rounds):
            if len(sources) >= limit:
                break
            brief = "\n".join(f"- {s['title']}: {s['text'][:300]}" for s in sources[-12:])
            gaps = _json(self._gen(f"Goal: {goal}\nSub-questions: {subs}\n\nSources so far:\n{brief}", GAPS_SYSTEM), {})
            if gaps.get("done") or not gaps.get("queries"):
                break
            trace.append(f"Round {r + 2} searches: " + "; ".join(map(str, gaps["queries"][:4])))
            self._search([str(x) for x in gaps["queries"][:4]], sources, seen, limit)
            done_rounds += 1
        if not sources:
            return Answer("I couldn't reach any web sources for this research (the network or search may be down).",
                          "research", 0.0, trace, meta={"kind": "unknown"})
        self.say(f"research: reading and taking notes on {len(sources)} sources")
        notes = [None] * len(sources)

        def note(i):
            s = sources[i]
            return i, self._gen(f"Research goal: {goal}\n\nSource: {s['title']} ({s['url']})\n\n{s['text'][:3500]}",
                                NOTES_SYSTEM, 0.1)
        with cf.ThreadPoolExecutor(max_workers=2) as pool:
            for i, txt in pool.map(note, range(len(sources))):
                notes[i] = txt
        kept = [(s, n) for s, n in zip(sources, notes) if n and "IRRELEVANT" not in n[:40].upper()]
        if not kept:
            kept = list(zip(sources, notes))
        numbered = [dict(s, n=i + 1, notes=n) for i, (s, n) in enumerate(kept)]
        trace.append(f"Read {len(sources)} sources over {1 + done_rounds} round(s); kept {len(numbered)} relevant ones.")
        block = "\n\n".join(f"[{s['n']}] {s['title']} — {s['url']}\n{s['notes'].strip()[:1800]}" for s in numbered)
        self.say("research: writing the report")
        report = self._gen(f"Research question: {question}\nGoal: {goal}\nSub-questions: {subs}\n\nSource notes:\n\n{block}",
                           REPORT_SYSTEM, 0.25, stream=True)
        cited = sorted({int(x) for x in re.findall(r"\[(\d+)\]", report) if 0 < int(x) <= len(numbered)})
        bad = sorted({int(x) for x in re.findall(r"\[(\d+)\]", report) if not 0 < int(x) <= len(numbered)})
        if bad:
            trace.append(f"Removed citations to sources that don't exist: {bad}")
            report = re.sub(r"\[(\d+)\]", lambda m: m.group(0) if 0 < int(m.group(1)) <= len(numbered) else "", report)
        trace.append(f"The report cites {len(cited)} of {len(numbered)} sources.")
        return Answer(report.strip(), f"research:{self.model}", 0.8 if len(cited) >= 3 else 0.6, trace, format="markdown",
                      meta={"kind": "sourced" if cited else "likely", "research": {"sources": len(numbered),
                                                                                   "rounds": 1 + done_rounds},
                            "sources": [{"n": s["n"], "title": s["title"], "url": s["url"]} for s in numbered],
                            "cited": cited})
