"""Open-ended reasoning via a local LLM (Ollama), with self-consistency voting.

Runs entirely on the user's machine. Strategy:
  1. Sample several independent chain-of-thought solutions.
  2. Extract each FINAL ANSWER and majority-vote (self-consistency).
  3. Confidence = agreement ratio (capped below exact-solver certainty).
"""
import collections
import json
import os
import re
import urllib.request

from ..core import Answer, Solver

SYSTEM = (
    "You are ORACLE, a rigorous reasoning engine. Think step by step. Decompose the problem, "
    "consider deductive, inductive, abductive, mathematical and causal reasoning as relevant, "
    "check your work for errors, and state uncertainty honestly - never invent facts. "
    "End with one line exactly of the form: FINAL ANSWER: <concise answer>")


INSTANT_SYSTEM = (
    "You are ORACLE. Answer directly and concisely: lead with the answer, then at most a few short sentences or a "
    "short list if needed. No step-by-step working, no preamble. Never invent facts; say briefly if unsure.")

VERIFY_SYSTEM = (
    "You are ORACLE's verifier. You are given a question and a proposed solution. Check every step independently: "
    "arithmetic, logic, assumptions, units, and whether it answers what was actually asked. If it is correct, say so. "
    "If you find a mistake, explain it and work out the correct answer. "
    "End with two lines exactly:\nVERDICT: correct|corrected\nFINAL ANSWER: <concise answer>")


class LocalLLMSolver(Solver):
    name = "local-llm"

    def __init__(self, model=None, samples=3, host=None):
        from ..setup import recommended_model
        self.model = model or os.environ.get("ORACLE_MODEL") or recommended_model()
        self.samples = max(1, samples)
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")

    def generate(self, prompt, system=SYSTEM, model=None, temperature=0.2, on_token=None, images=None):
        """One completion from the local model; streams tokens to on_token if given.
        images: image file paths for a vision model."""
        return self._gen(prompt, temperature, on_token, system=system, model=model, images=images)

    def _gen(self, prompt, temperature, on_token=None, system=SYSTEM, model=None, images=None, max_tokens=None):
        import datetime
        system = f"Today's date is {datetime.date.today():%A, %d %B %Y}.\n" + system
        payload = {"model": model or self.model, "system": system, "prompt": prompt,
                   "stream": on_token is not None,
                   "options": {"temperature": temperature, "num_ctx": 16384 if images or len(prompt) > 12000 else 8192}}
        if max_tokens:
            payload["options"]["num_predict"] = max_tokens
        if images:
            import base64
            payload["images"] = [base64.b64encode(open(p, "rb").read()).decode() for p in images]
        body = json.dumps(payload).encode()
        req = urllib.request.Request(f"{self.host}/api/generate", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            if on_token is None:
                return json.loads(r.read())["response"]
            parts = []
            for line in r:  # Ollama streams one JSON object per line
                if not line.strip():
                    continue
                chunk = json.loads(line)
                tok = chunk.get("response", "")
                from .. import jobs
                jobs.check()
                if tok:
                    parts.append(tok); on_token(tok)
                if chunk.get("done"):
                    break
            return "".join(parts)

    def available(self):
        try:
            urllib.request.urlopen(f"{self.host}/api/tags", timeout=2).read()
            return True
        except Exception:
            return False

    def solve(self, question, hint=None, on_token=None, on_status=None, sources=None, context="", effort=None,
              model=None):
        """effort: 'instant' | 'think' | 'deep' (see oracle.effort). model: overrides self.model for this call."""
        from .. import effort as eff
        e = eff.get(effort)
        if not self.available():
            return None
        if model and model != self.model:  # answer with another model, without changing the default
            saved = self.model
            self.model = model
            try:
                return self.solve(question, hint, on_token, on_status, sources, context, effort)
            finally:
                self.model = saved
        if context:  # a conversation: earlier turns come first
            question = f"Conversation so far:\n{context}\n\nNew question (answer this one): {question}"
        if sources:
            return self._solve_with_sources(question, sources, on_token, on_status)
        if e["name"] == "instant":
            return self._instant(question, hint, on_token, on_status)
        prompt = question
        if hint is not None:
            prompt += f"\n\n(A symbolic engine tentatively suggests: {hint.answer}. Verify independently.)"
        outs, finals = [], []
        status = on_status or (lambda m: None)
        from .. import jobs
        samples = e["samples"]
        for i in range(samples):
            jobs.check()
            status(f"reasoning with {self.model}" if i == 0 else
                   f"cross-checking: independent line of reasoning {i + 1} of {samples}")
            try:
                txt = self._gen(prompt, 0.2 if i == 0 else 0.8, on_token if i == 0 else None)
            except Exception:
                continue
            outs.append(txt)
            m = re.findall(r"FINAL ANSWER:\s*(.+)", txt)
            finals.append((m[-1] if m else txt.strip().splitlines()[-1]).strip())
        if not finals:
            return None
        votes = collections.Counter(f.lower().rstrip(".") for f in finals)
        best, n = votes.most_common(1)[0]
        winner = next(f for f in finals if f.lower().rstrip(".") == best)
        idx = finals.index(winner)
        trace = ([f"Self-consistency: {n}/{len(finals)} independent lines of reasoning agree."] if len(finals) > 1
                 else ["One careful line of reasoning (choose All in to cross-check it five ways)."]) + [outs[idx]]
        conf = 0.85 * n / len(finals) if len(finals) > 1 else 0.7
        if e["verify"]:
            jobs.check()
            status("verifying: checking the answer for mistakes")
            try:
                v = self._gen(f"Question:\n{prompt}\n\nProposed solution:\n{outs[idx]}", 0.1, system=VERIFY_SYSTEM)
                fm = re.findall(r"FINAL ANSWER:\s*(.+)", v)
                verdict = (re.findall(r"VERDICT:\s*(\w+)", v) or ["?"])[-1].lower()
                if verdict == "corrected" and fm:
                    trace.insert(0, "Verification found a mistake and corrected the answer.")
                    trace.append("Verification:\n" + v)
                    winner, conf = fm[-1].strip(), min(conf, 0.75)
                elif verdict == "correct":
                    trace.insert(0, "Verification: an independent check found no mistakes.")
                    conf = min(0.92, conf + 0.07)
            except Exception:
                trace.insert(0, "Verification could not run.")
        return Answer(winner, f"{self.name}:{self.model}", conf, trace)

    def _instant(self, question, hint, on_token, on_status):
        (on_status or (lambda m: None))(f"answering quickly with {self.model}")
        prompt = question + (f"\n\n(A symbolic engine suggests: {hint.answer}.)" if hint is not None else "")
        try:
            txt = self._gen(prompt, 0.2, on_token, system=INSTANT_SYSTEM, max_tokens=700)
        except Exception:
            return None
        txt = re.sub(r"(?im)^\s*FINAL ANSWER:\s*", "", txt).strip()
        return Answer(txt, f"{self.name}:{self.model}", 0.6, ["Instant answer: no step-by-step reasoning or "
                      "cross-checking. Choose Think or All in for harder questions."], format="markdown",
                      meta={"kind": "likely"})

    def _solve_with_sources(self, question, sources, on_token, on_status):
        """Answer from freshly fetched web pages, citing them. One careful pass:
        majority voting doesn't apply to multi-sentence cited answers."""
        from ..search import context_block
        (on_status or (lambda m: None))(f"reading the sources with {self.model}")
        prompt = (f"Web pages retrieved just now for this question. They may be incomplete, outdated or wrong: "
                  f"prefer reputable sources, and say so when they disagree.\n\n{context_block(sources)}\n\n"
                  f"Question: {question}\n\nAnswer using the sources, citing them inline like [1] or [2][3]. "
                  "If they don't contain the answer, say that plainly, then answer from your own knowledge and "
                  "label that part as not from the sources. End with one line: FINAL ANSWER: <the answer in 1-4 "
                  "sentences, with citations>")
        try:
            txt = self._gen(prompt, 0.2, on_token)
        except Exception:
            return None
        m = re.findall(r"FINAL ANSWER:\s*(.+)", txt, re.S)
        final = (m[-1] if m else txt).strip()
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", final) if 0 < int(n) <= len(sources)})
        conf = 0.8 if cited else 0.55
        note = (f"Answer cites {len(cited)} of {len(sources)} sources." if cited
                else "The answer does not cite the sources; treat it as the model's own knowledge.")
        return Answer(final, f"{self.name}:{self.model}+web", conf, [note, txt], format="markdown",
                      meta={"kind": "sourced" if cited else "likely",
                            "sources": [{"n": x["n"], "title": x["title"], "url": x["url"]} for x in sources],
                            "cited": cited})
