"""Structured reasoning methods, invoked on purpose with slash commands.

By default ORACLE answers like a normal chat assistant. When you want a particular way of
reasoning, name it: /cot, /tot, /react, … or /oracle to run them together. Each method is
implemented as its actual procedure (several model calls, branching, voting, tools, code
execution, verification), not just a different prompt. The steps it took are shown under
"show reasoning".

Sizes scale with the effort level (Instant / Think / All in).
"""
from __future__ import annotations

import collections
import json
import re

from .core import Answer

METHODS = {  # key: (name, one-line description)
    "cot": ("Chain-of-Thought", "reason step by step before answering"),
    "sc": ("Self-Consistency", "several independent chains of thought, majority vote"),
    "tot": ("Tree of Thoughts", "branch into approaches, score them, expand the best (beam search)"),
    "got": ("Graph of Thoughts", "independent partial solutions merged and refined"),
    "react": ("ReAct", "reason and act: search the web, calculate and run code as needed"),
    "pal": ("Program-Aided (PAL / PoT)", "write a program, run it, answer from its output"),
    "l2m": ("Least-to-Most", "break into simpler sub-problems, solve them in order"),
    "plan": ("Plan-and-Solve", "make a plan first, then carry it out"),
    "stepback": ("Step-Back", "find the general principle first, then apply it"),
    "selfask": ("Self-Ask", "ask and answer follow-up questions (with search)"),
    "refine": ("Self-Refine", "draft, critique, revise"),
    "cove": ("Chain-of-Verification", "draft, check each claim independently, correct"),
    "debate": ("Multi-agent Debate", "several agents argue, then a judge decides"),
    "analogy": ("Analogical reasoning", "recall similar solved problems, then solve"),
    "sot": ("Skeleton-of-Thought", "outline first, then expand each point"),
    "socratic": ("Socratic questioning", "probe definitions, assumptions, evidence and implications"),
    "deductive": ("Formal deduction", "premises to valid conclusions, checked for validity"),
    "abductive": ("Abductive reasoning", "the best explanation for what's observed"),
    "exact": ("Exact engines", "ORACLE's symbolic math, logic and unit solvers"),
    "oracle": ("All methods (ORACLE)", "run the methods together, cross-examine, verify"),
}

ANSWER_RULE = "\nEnd with a line exactly: FINAL ANSWER: <the answer in a few words>"


def _json(raw: str, default):
    m = re.search(r"(\{.*\}|\[.*\])", raw or "", re.S)
    try:
        return json.loads(m.group(1)) if m else default
    except Exception:
        return default


def _final(txt: str) -> str:
    m = re.findall(r"(?im)^\s*\**FINAL ANSWER:?\**:?\s*(.+)$", txt or "")
    return m[-1].strip() if m else ""


def _strip_final(txt: str) -> str:
    return re.sub(r"(?im)^\s*\**FINAL ANSWER:?\**:?.*$", "", re.sub(r"<think>.*?</think>", "", txt or "", flags=re.S)).strip()


def _norm(a: str) -> str:
    return re.sub(r"[^a-z0-9.\-/]+", " ", a.lower()).strip().rstrip(".")


class Reasoner:
    def __init__(self, llm, model=None, history=None, effort="think", on_token=None, on_status=None, web=True,
                 oracle=None):
        from . import effort as eff
        self.llm, self.model = llm, model or getattr(llm, "model", None)
        self.history = list(history or [])
        self.level = eff.level(effort)
        self.n = {"instant": 2, "think": 3, "deep": 5}[self.level]
        self.on_token, self.say = on_token, (on_status or (lambda m: None))
        self.web, self.oracle = web, oracle
        self.trace = []

    # ---------------------------------------------------------------- plumbing
    def _call(self, prompt, system, temperature=0.3, stream=False, context=True):
        msgs = (list(self.history) if context else []) + [{"role": "user", "content": prompt}]
        from . import jobs
        jobs.check()
        if hasattr(self.llm, "chat"):
            return self.llm.chat(msgs, system=system, temperature=temperature,
                                 on_token=self.on_token if stream else None, model=self.model)
        convo = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in msgs)
        return self.llm.generate(convo, system=system, model=self.model, temperature=temperature,
                                 on_token=self.on_token if stream else None)

    SYS = "You are ORACLE, a careful reasoner. Be rigorous, honest about uncertainty, and never invent facts."

    def _done(self, method, text, conf=0.75, kind="likely", extra=None):
        name = METHODS[method][0]
        meta = {"kind": kind, "method": method}
        meta.update(extra or {})
        final, body = _final(text), _strip_final(text) or text
        if final:
            meta["final"] = final
            if _norm(final) not in _norm(body[-400:]):  # make sure the conclusion is visible
                body += f"\n\n**Answer: {final}**"
        return Answer(body, f"reason:{method}", conf, [f"Method: {name}."] + self.trace, format="markdown", meta=meta)

    def run(self, method, question):
        fn = getattr(self, "m_" + method, None)
        if fn is None:
            raise ValueError(f"unknown method {method}")
        self.say(f"{METHODS[method][0]}: starting")
        return fn(question)

    # ---------------------------------------------------------------- methods
    def m_cot(self, q):
        self.say("Chain-of-Thought: reasoning step by step")
        txt = self._call(q + "\n\nThink through this step by step, showing your reasoning as numbered steps. Then give "
                         "the answer under a heading '### Answer'." + ANSWER_RULE, self.SYS, 0.2, stream=True)
        return self._done("cot", txt)

    def _samples(self, q, n, label):
        outs = []
        for i in range(n):
            self.say(f"{label}: independent line of reasoning {i + 1} of {n}")
            outs.append(self._call(q + "\n\nReason step by step, then answer." + ANSWER_RULE, self.SYS,
                                   0.2 if i == 0 else 0.85))
        return outs

    def m_sc(self, q):
        outs = self._samples(q, max(3, self.n), "Self-Consistency")
        finals = [_final(o) or o.strip().splitlines()[-1] for o in outs]
        votes = collections.Counter(_norm(f) for f in finals)
        best, k = votes.most_common(1)[0]
        idx = next(i for i, f in enumerate(finals) if _norm(f) == best)
        self.trace.append("Votes: " + "; ".join(f"“{f}”" for f in finals) + f" → {k}/{len(outs)} agree.")
        return self._done("sc", outs[idx], 0.5 + 0.45 * k / len(outs), "probable" if k / len(outs) > .6 else "likely",
                          {"votes": dict(votes)})

    def m_tot(self, q):
        k, beam, depth = 3, 2, 2 if self.level != "deep" else 3
        self.say("Tree of Thoughts: proposing different approaches")
        props = _json(self._call(f"Problem: {q}\n\nPropose {k} genuinely different first steps or approaches. "
                                 'Reply with JSON only: ["...", "...", "..."]', self.SYS, 0.8), [])
        frontier = [[str(p)] for p in props[:k]] or [["Work it out directly."]]
        tree = []
        for d in range(depth):
            scored = []
            for path in frontier:
                s = _json(self._call(f"Problem: {q}\n\nPartial reasoning:\n" + "\n".join(f"- {x}" for x in path)
                                     + '\n\nHow promising is this path toward a correct, complete answer? Reply JSON: '
                                       '{"score": 1-10, "why": "..."}', self.SYS, 0.1, context=False), {})
                scored.append((float(s.get("score") or 0), path, str(s.get("why", ""))))
            scored.sort(key=lambda x: -x[0])
            tree.append(scored)
            self.say(f"Tree of Thoughts: level {d + 1}, keeping the best {beam} of {len(scored)} branches")
            if d == depth - 1:
                frontier = [p for _, p, _ in scored[:1]]
                break
            nxt = []
            for _, path, _ in scored[:beam]:
                kids = _json(self._call(f"Problem: {q}\n\nReasoning so far:\n" + "\n".join(f"- {x}" for x in path)
                                        + '\n\nGive 2 different next steps. Reply JSON: ["...", "..."]', self.SYS, 0.8,
                                        context=False), [])
                nxt += [path + [str(c)] for c in kids[:2]]
            frontier = nxt or frontier
        for d, lvl in enumerate(tree):
            self.trace.append(f"Level {d + 1}:\n" + "\n".join(f"  {s:.0f}/10 · {' → '.join(p)[:300]} ({why[:120]})"
                                                             for s, p, why in lvl))
        best = frontier[0]
        self.say("Tree of Thoughts: writing the answer from the best branch")
        txt = self._call(f"{q}\n\nFollow this reasoning path, completing it carefully:\n" + "\n".join(
            f"{i + 1}. {x}" for i, x in enumerate(best)) + "\n\nThen give the answer." + ANSWER_RULE, self.SYS, 0.2,
            stream=True)
        return self._done("tot", txt, 0.8)

    def m_got(self, q):
        parts = []
        for i in range(3):
            self.say(f"Graph of Thoughts: independent thought {i + 1} of 3")
            parts.append(self._call(f"{q}\n\nWork out a solution from a different angle than usual (angle {i + 1}). "
                                    "Be concise.", self.SYS, 0.8))
        self.say("Graph of Thoughts: merging the thoughts")
        merged = self._call(f"Problem: {q}\n\nThree independent attempts:\n\n" + "\n\n---\n\n".join(parts) +
                            "\n\nMerge them into one solution that keeps the strongest parts of each and resolves "
                            "conflicts (say how).", self.SYS, 0.3, context=False)
        self.say("Graph of Thoughts: refining")
        txt = self._call(f"Problem: {q}\n\nMerged solution:\n{merged}\n\nCritically check it, fix anything wrong or "
                         "missing, and present the final solution." + ANSWER_RULE, self.SYS, 0.2, stream=True)
        self.trace += [f"Thought {i + 1}:\n{p[:1500]}" for i, p in enumerate(parts)] + [f"Merged:\n{merged[:2000]}"]
        return self._done("got", txt, 0.8)

    # tools for ReAct / Self-Ask
    def _search(self, query):
        if not self.web:
            return "(web search is off)"
        try:
            from . import search
            found = search.research(query, None, n_results=4, n_read=2)
            return "\n".join(f"[{s['title']}] {(s.get('text') or s.get('snippet') or '')[:700]}" for s in found["sources"][:3])
        except Exception as e:
            return f"(search failed: {e})"

    def _calculate(self, expr):
        if self.oracle is not None:
            c = self.oracle.candidates(expr)
            if c and c[0].confidence >= 0.9:
                return str(c[0].answer)
        return self._python(f"from math import *\nprint({expr})")

    def _python(self, code):
        from . import sandbox
        r = sandbox.run_python(code, None, timeout=10)
        out = (r.get("stdout") or "").strip()
        if r.get("load_error"):
            return f"Error: {str(r['load_error'])[-600:]}"
        return out[-2000:] or "(no output)"

    def m_react(self, q):
        sys = (self.SYS + " Solve the task by interleaving Thought, Action and Observation. Available actions:\n"
               "search[query] — web search; calculate[expression] — exact math; python[code] — run Python, print results;"
               " finish[answer] — give the final answer (Markdown). Reply with exactly one 'Thought: …' line and one "
               "'Action: …' line per turn.")
        log = ""
        for step in range(6 if self.level != "deep" else 9):
            out = self._call(f"Task: {q}\n{log}", sys, 0.2, context=step == 0)
            th = re.search(r"Thought:\s*(.+)", out)
            act = re.search(r"Action:\s*(\w+)\[(.*)\]\s*$", out, re.S | re.M)
            if not act:
                log += f"\n{out.strip()}\nObservation: please reply with Thought and Action lines."
                continue
            name, arg = act.group(1).lower(), act.group(2).strip()
            if th:
                self.trace.append(f"Thought {step + 1}: {th.group(1).strip()}")
            if name == "finish":
                self.trace.append(f"Finished after {step + 1} steps.")
                return self._done("react", arg, 0.8)
            self.say(f"ReAct: {name} {arg[:60]}")
            obs = (self._search(arg) if name == "search" else self._calculate(arg) if name == "calculate" else
                   self._python(arg.strip("`").removeprefix("python\n")) if name == "python" else "unknown action")
            self.trace.append(f"Action: {name}[{arg[:200]}]\nObservation: {obs[:600]}")
            log += f"\nThought: {th.group(1).strip() if th else ''}\nAction: {name}[{arg}]\nObservation: {obs[:1500]}"
        txt = self._call(f"Task: {q}\n{log}\n\nGive your best final answer now.", self.SYS, 0.2, stream=True)
        return self._done("react", txt, 0.65)

    def m_pal(self, q):
        self.say("Program-Aided: writing a program")
        code = ""
        result = ""
        for attempt in range(2):
            raw = self._call(f"{q}\n\nWrite a short, self-contained Python 3 program (standard library only) that computes "
                             "the answer and prints it with a label. Reply with one ```python block only."
                             + (f"\n\nYour previous program failed:\n{result}\nFix it." if attempt else ""), self.SYS, 0.1)
            m = re.search(r"```(?:python)?\n(.*?)```", raw, re.S)
            code = m.group(1) if m else raw
            self.say("Program-Aided: running it in the sandbox")
            result = self._python(code)
            if not result.startswith("Error"):
                break
        self.trace += ["Program:\n```python\n" + code.strip() + "\n```", "Output:\n" + result]
        txt = self._call(f"{q}\n\nA program computed:\n```\n{result}\n```\nProgram:\n```python\n{code}\n```\n\nAnswer the "
                         "question from this result, briefly explaining how it was computed. If the output is an error, "
                         "say so and reason it out instead." + ANSWER_RULE, self.SYS, 0.2, stream=True)
        return self._done("pal", _strip_final(txt) + f"\n\n**The program that computed it**\n\n```python\n{code.strip()}\n```",
                          0.85 if not result.startswith("Error") else 0.5,
                          "probable" if not result.startswith("Error") else "likely")

    def m_l2m(self, q):
        self.say("Least-to-Most: breaking the problem down")
        subs = _json(self._call(f"{q}\n\nBreak this into 2-5 simpler sub-questions, easiest first, whose answers build up "
                                'to the full answer. Reply JSON: ["...", ...]', self.SYS, 0.2), [])[:5]
        solved = []
        for i, sq in enumerate(subs):
            self.say(f"Least-to-Most: sub-problem {i + 1} of {len(subs)}")
            known = "\n".join(f"Q: {a}\nA: {b}" for a, b in solved)
            ans = self._call(f"Main problem: {q}\n\nAlready solved:\n{known or '(none)'}\n\nNow answer: {sq}\nBe concise.",
                             self.SYS, 0.2, context=False)
            solved.append((str(sq), ans.strip()))
            self.trace.append(f"Sub-problem {i + 1}: {sq}\n{ans.strip()[:800]}")
        txt = self._call(f"{q}\n\nSolved sub-problems:\n" + "\n\n".join(f"Q: {a}\nA: {b}" for a, b in solved) +
                         "\n\nCombine these into the complete answer." + ANSWER_RULE, self.SYS, 0.2, stream=True)
        return self._done("l2m", txt, 0.8)

    def m_plan(self, q):
        self.say("Plan-and-Solve: planning")
        plan = self._call(f"{q}\n\nFirst understand the problem: list the relevant facts and variables, then devise a "
                          "numbered plan to solve it. Don't solve it yet.", self.SYS, 0.2)
        self.trace.append("Plan:\n" + plan.strip())
        self.say("Plan-and-Solve: carrying out the plan")
        txt = self._call(f"{q}\n\nPlan:\n{plan}\n\nCarry out the plan step by step, paying attention to calculation and "
                         "common sense, then answer." + ANSWER_RULE, self.SYS, 0.2, stream=True)
        return self._done("plan", txt, 0.8)

    def m_stepback(self, q):
        self.say("Step-Back: finding the underlying principle")
        abstract = self._call(f"{q}\n\nStep back: what general principle, concept or law does this question depend on? "
                              "State the step-back question and answer it concisely. Don't answer the original yet.",
                              self.SYS, 0.2)
        self.trace.append("Principle:\n" + abstract.strip())
        txt = self._call(f"{q}\n\nUnderlying principle:\n{abstract}\n\nNow answer the original question by applying it."
                         + ANSWER_RULE, self.SYS, 0.2, stream=True)
        return self._done("stepback", txt, 0.8)

    def m_selfask(self, q):
        log = ""
        for i in range(4 if self.level != "deep" else 6):
            out = self._call(f"Question: {q}\n{log}\nAre follow-up questions needed here? If yes, reply 'Follow up: <one "
                             "question>'. If you can answer now, reply 'So the final answer is: <answer>'.", self.SYS, 0.2,
                             context=i == 0)
            m = re.search(r"Follow up:\s*(.+)", out)
            if not m:
                break
            fq = m.group(1).strip()
            self.say(f"Self-Ask: {fq[:70]}")
            ev = self._search(fq) if self.web else ""
            ia = self._call(f"{fq}\n\n" + (f"Search results:\n{ev}\n\n" if ev else "") + "Answer in one or two sentences.",
                            self.SYS, 0.1, context=False)
            log += f"Follow up: {fq}\nIntermediate answer: {ia.strip()}\n"
            self.trace.append(f"Follow up: {fq}\nIntermediate answer: {ia.strip()[:500]}")
        txt = self._call(f"Question: {q}\n{log}\nNow give the complete final answer." + ANSWER_RULE, self.SYS, 0.2,
                         stream=True)
        return self._done("selfask", txt, 0.8)

    def m_refine(self, q):
        self.say("Self-Refine: first draft")
        draft = self._call(q, self.SYS, 0.4)
        for i in range({"instant": 1, "think": 2, "deep": 3}[self.level]):
            self.say(f"Self-Refine: critique {i + 1}")
            crit = self._call(f"Task: {q}\n\nDraft:\n{draft}\n\nGive specific, actionable feedback: errors, gaps, unclear "
                              "parts, missed requirements. If it's already excellent, reply only 'NO CHANGES'.", self.SYS, 0.2,
                              context=False)
            self.trace.append(f"Critique {i + 1}:\n{crit.strip()[:1500]}")
            if "NO CHANGES" in crit.upper():
                break
            self.say(f"Self-Refine: revision {i + 1}")
            draft = self._call(f"Task: {q}\n\nDraft:\n{draft}\n\nFeedback:\n{crit}\n\nRewrite the answer applying all the "
                               "feedback. Reply with the improved answer only.", self.SYS, 0.3, context=False,
                               stream=i == {"instant": 1, "think": 2, "deep": 3}[self.level] - 1)
        return self._done("refine", draft, 0.8)

    def m_cove(self, q):
        self.say("Chain-of-Verification: drafting")
        draft = self._call(q, self.SYS, 0.3)
        qs = _json(self._call(f"Question: {q}\n\nDraft answer:\n{draft}\n\nList 3-6 short verification questions that check "
                              'the factual claims and reasoning in the draft. Reply JSON: ["...", ...]', self.SYS, 0.2,
                              context=False), [])[:6]
        checks = []
        for i, vq in enumerate(qs):
            self.say(f"Chain-of-Verification: checking {i + 1} of {len(qs)}")
            ev = self._search(vq) if self.web else ""
            a = self._call(f"{vq}\n\n" + (f"Search results:\n{ev}\n\n" if ev else "") + "Answer briefly and factually.",
                           self.SYS, 0.1, context=False)  # answered without seeing the draft
            checks.append((str(vq), a.strip()))
        self.trace.append("Draft:\n" + draft.strip()[:1500])
        self.trace += [f"Check: {a}\n→ {b[:400]}" for a, b in checks]
        txt = self._call(f"Question: {q}\n\nDraft:\n{draft}\n\nIndependent checks:\n" + "\n".join(
            f"- {a}: {b}" for a, b in checks) + "\n\nWrite the final answer, correcting anything the checks contradict "
            "(mention what was corrected).", self.SYS, 0.2, stream=True, context=False)
        return self._done("cove", txt, 0.85, "probable")

    def m_debate(self, q):
        agents = min(3, self.n)
        views = []
        for i in range(agents):
            self.say(f"Debate: agent {i + 1} of {agents} answers")
            views.append(self._call(q + "\n\nGive your answer and the key reasons.", self.SYS, 0.8))
        for r in range(1 if self.level != "deep" else 2):
            new = []
            for i in range(agents):
                self.say(f"Debate: round {r + 2}, agent {i + 1} responds")
                others = "\n\n".join(f"Agent {j + 1}: {v}" for j, v in enumerate(views) if j != i)
                new.append(self._call(f"Question: {q}\n\nYour previous answer:\n{views[i]}\n\nOther agents said:\n{others}\n\n"
                                      "Critique their reasoning and update your answer if they convinced you; defend it if "
                                      "not.", self.SYS, 0.4, context=False))
            views = new
        self.trace += [f"Agent {i + 1} (final):\n{v.strip()[:1200]}" for i, v in enumerate(views)]
        self.say("Debate: the judge decides")
        txt = self._call(f"Question: {q}\n\nDebate positions:\n\n" + "\n\n".join(f"Agent {i + 1}: {v}" for i, v in
                                                                                 enumerate(views)) +
                         "\n\nAs an impartial judge, decide which reasoning is correct (or combine), explain why, and give "
                         "the answer." + ANSWER_RULE, self.SYS, 0.2, stream=True, context=False)
        return self._done("debate", txt, 0.82)

    def m_analogy(self, q):
        self.say("Analogical reasoning: recalling similar problems")
        txt = self._call(f"{q}\n\nFirst recall three relevant and distinct problems you know, each with its solution "
                         "(## Related problems). Then solve this problem, using what transfers from them (## Solution)."
                         + ANSWER_RULE, self.SYS, 0.3, stream=True)
        return self._done("analogy", txt, 0.75)

    def m_sot(self, q):
        self.say("Skeleton-of-Thought: outlining")
        pts = _json(self._call(f"{q}\n\nWrite only the skeleton of the answer: 3-8 short points (3-6 words each). Reply "
                               'JSON: ["...", ...]', self.SYS, 0.2), [])[:8]
        body = []
        for i, p in enumerate(pts):
            self.say(f"Skeleton-of-Thought: expanding point {i + 1} of {len(pts)}")
            body.append(f"**{i + 1}. {p}** " + self._call(f"Question: {q}\nSkeleton: {pts}\n\nExpand only point {i + 1} "
                                                           f"(“{p}”) in 1-3 sentences.", self.SYS, 0.3, context=False).strip())
        self.trace.append("Skeleton: " + " · ".join(map(str, pts)))
        return self._done("sot", "\n\n".join(body) or self._call(q, self.SYS, 0.3, stream=True), 0.7)

    def m_socratic(self, q):
        self.say("Socratic questioning")
        txt = self._call(f"{q}\n\nExamine this the Socratic way. Under headings, ask and answer probing questions: "
                         "## Clarifying the question, ## Assumptions, ## Evidence and reasons, ## Other viewpoints, "
                         "## Implications and consequences. Then ## Conclusion with your answer." + ANSWER_RULE,
                         self.SYS, 0.3, stream=True)
        return self._done("socratic", txt, 0.7)

    def m_deductive(self, q):
        exact = self._exact_note(q)
        self.say("Formal deduction: premises and inferences")
        txt = self._call(f"{q}\n\nReason by strict deduction:\n## Premises\nNumber every premise (P1, P2, …), separating "
                         "stated facts from assumptions you must add (mark those 'assumed').\n## Derivation\nNumbered steps, "
                         "each naming the rule used (modus ponens, modus tollens, syllogism, contraposition, universal "
                         "instantiation, …) and the lines it uses.\n## Validity\nCheck the argument: is the conclusion "
                         "forced by the premises? Try to construct a counterexample. Note any fallacy.\n## Conclusion\n"
                         "State what follows necessarily, what is merely likely, and what is undetermined."
                         + (f"\n\nAn exact logic engine reports: {exact}" if exact else "") + ANSWER_RULE,
                         self.SYS, 0.1, stream=True)
        return self._done("deductive", txt, 0.85 if exact else 0.75, "probable")

    def m_abductive(self, q):
        self.say("Abductive reasoning: generating explanations")
        txt = self._call(f"{q}\n\nReason abductively:\n## Observations\n## Candidate explanations\n3-5 hypotheses.\n"
                         "## Evaluation\nFor each: how well it explains every observation, simplicity, prior plausibility, "
                         "and what it predicts.\n## Best explanation\nPick one with a confidence level.\n## How to confirm\n"
                         "Tests or evidence that would confirm or rule it out." + ANSWER_RULE, self.SYS, 0.3, stream=True)
        return self._done("abductive", txt, 0.65)

    def _exact_note(self, q):
        if self.oracle is None:
            return ""
        c = self.oracle.candidates(q)
        return f"{c[0].answer} ({c[0].solver})" if c and c[0].confidence >= 0.9 else ""

    def m_exact(self, q):
        if self.oracle is None:
            return self._done("exact", "The exact engines aren't available.", 0.0, "unknown")
        c = self.oracle.candidates(q)
        if c and c[0].confidence >= 0.5:
            a = c[0]
            a.meta = dict(a.meta or {}, method="exact")
            a.reasoning = ["Method: Exact engines."] + list(a.reasoning)
            return a
        return Answer("None of the exact engines (arithmetic, algebra and calculus, number theory, logic, syllogisms, "
                      "units, constraint search) can handle that question as written.", "reason:exact", 0.0,
                      ["Method: Exact engines."], meta={"kind": "unknown", "method": "exact"})

    def m_oracle(self, q):
        """All methods together: frame the problem, attack it several ways, cross-examine, verify."""
        say = self.say
        notes = {}
        say("ORACLE: framing the problem (step-back, analogies, decomposition)")
        notes["principle"] = self._call(f"{q}\n\nWhat general principles apply, and what similar problems do you know? "
                                        "Then list the sub-questions to answer. Be concise.", self.SYS, 0.2)
        exact = self._exact_note(q)
        candidates = []
        say("ORACLE: chains of thought (self-consistency)")
        sc = self._samples(q + "\n\nUseful framing:\n" + notes["principle"], max(2, self.n - 1), "ORACLE · self-consistency")
        candidates += [("Chain-of-Thought", s) for s in sc]
        if re.search(r"\d|calculate|how many|how much|probability|percent|sum|average|rate|equation", q, re.I):
            say("ORACLE: program-aided computation")
            sub = Reasoner(self.llm, self.model, [], "instant", None, self.say, self.web, self.oracle)
            pa = sub.m_pal(q)
            candidates.append(("Program-aided", pa.answer))
            self.trace += ["[Program-aided] " + t for t in sub.trace]
        if self.web and re.search(r"\b(who|when|where|latest|current|today|price|news|202\d|record)\b", q, re.I):
            say("ORACLE: looking things up (self-ask)")
            sub = Reasoner(self.llm, self.model, [], "instant", None, self.say, self.web, self.oracle)
            candidates.append(("Self-Ask with search", sub.m_selfask(q).answer))
            self.trace += ["[Self-Ask] " + t for t in sub.trace]
        if self.level == "deep":
            say("ORACLE: tree of thoughts")
            sub = Reasoner(self.llm, self.model, [], "think", None, self.say, self.web, self.oracle)
            candidates.append(("Tree of Thoughts", sub.m_tot(q).answer))
            self.trace += ["[ToT] " + t for t in sub.trace]
        finals = [(n, _final(t) or t.strip()[-200:]) for n, t in candidates]
        votes = collections.Counter(_norm(f) for _, f in finals)
        self.trace.append("Framing:\n" + notes["principle"].strip()[:1500])
        self.trace.append("Candidate answers:\n" + "\n".join(f"- {n}: {f}" for n, f in finals)
                          + (f"\n- Exact engine: {exact}" if exact else ""))
        say("ORACLE: cross-examining the candidates (debate and judgment)")
        judged = self._call(f"Question: {q}\n\nCandidate solutions from different reasoning methods:\n\n" + "\n\n---\n\n".join(
            f"[{n}]\n{t[:3000]}" for n, t in candidates) + (f"\n\nExact engine result (trust it if it applies): {exact}"
                                                            if exact else "") +
            "\n\nCompare them like a panel of experts: where they agree, where they differ and which reasoning is sound. "
            "Then write the best final answer in Markdown, with a short '### How I got here' section.", self.SYS, 0.2,
            context=False)
        say("ORACLE: verifying the final answer (chain-of-verification)")
        qs = _json(self._call(f"Question: {q}\n\nAnswer:\n{judged}\n\nList 3 verification questions for its key claims or "
                              'steps. Reply JSON: ["...", ...]', self.SYS, 0.2, context=False), [])[:3]
        checks = [(v, self._call(v + "\nAnswer briefly.", self.SYS, 0.1, context=False).strip()) for v in qs]
        txt = self._call(f"Question: {q}\n\nAnswer:\n{judged}\n\nIndependent checks:\n" + "\n".join(
            f"- {a}: {b}" for a, b in checks) + "\n\nGive the final answer, corrected if a check contradicts it. Keep the "
            "'### How I got here' section." + ANSWER_RULE, self.SYS, 0.2, stream=True, context=False)
        self.trace += [f"Verification: {a} → {b[:300]}" for a, b in checks]
        agree = votes.most_common(1)[0][1] / max(1, len(finals))
        return self._done("oracle", txt, min(0.95, 0.6 + 0.3 * agree + (0.05 if exact else 0)),
                          "probable" if agree >= 0.6 else "likely", {"votes": dict(votes)})
