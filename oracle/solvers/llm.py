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


PLAIN_SYSTEM = (
    "You are ORACLE, a helpful, knowledgeable assistant in an ongoing conversation. Answer naturally and directly, "
    "in Markdown where it helps (lists, tables, code blocks with one command each). Match the length to the "
    "question. Be honest about uncertainty and never invent facts.")

CHAT_SYSTEM = (
    "You are ORACLE, a rigorous reasoning engine and a helpful assistant, talking with the user in an ongoing "
    "conversation: earlier messages are context, and follow-ups refer to them. First think the problem through "
    "step by step inside <think> and </think> (decompose it, check your work, never invent facts). Then, after "
    "</think>, write your reply to the user in Markdown: lead with the answer, explain as much as is useful, and "
    "state uncertainty honestly. Finally add one last line exactly of the form: FINAL ANSWER: <concise answer>")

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

    def chat(self, messages, system=CHAT_SYSTEM, temperature=0.2, on_token=None, model=None, max_tokens=None):
        """One reply to a list of {'role', 'content'} messages (Ollama /api/chat), streamed to on_token."""
        import datetime
        payload = {"model": model or self.model, "stream": on_token is not None,
                   "messages": [{"role": "system", "content": f"Today's date is {datetime.date.today():%A, %d %B %Y}.\n"
                                 + system}] + list(messages),
                   "options": {"temperature": temperature, "num_ctx": 16384}}
        if max_tokens:
            payload["options"]["num_predict"] = max_tokens
        req = urllib.request.Request(f"{self.host}/api/chat", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            if on_token is None:
                return json.loads(r.read())["message"]["content"]
            parts = []
            for line in r:
                if not line.strip():
                    continue
                chunk = json.loads(line)
                tok = (chunk.get("message") or {}).get("content", "")
                from .. import jobs
                jobs.check()
                if tok:
                    parts.append(tok); on_token(tok)
                if chunk.get("done"):
                    break
            return "".join(parts)

    @staticmethod
    def split_reply(txt: str) -> tuple:
        """(thinking, reply shown to the user, short final answer)."""
        think = ""
        m = re.search(r"<think>(.*?)</think>", txt, re.S)
        if m:
            think, txt = m.group(1).strip(), txt[m.end():]
        elif "</think>" in txt:
            think, txt = txt.split("</think>", 1)
            think = think.replace("<think>", "").strip()
        finals = re.findall(r"(?im)^\s*\**FINAL ANSWER:?\**:?\s*(.+)$", txt)
        final = finals[-1].strip() if finals else ""
        reply = re.sub(r"(?im)^\s*\**FINAL ANSWER:?\**:?.*$", "", txt).strip()
        if not reply:  # the model put everything in the thinking
            reply = final or think
        return think, reply, final or (reply.strip().splitlines() or [""])[-1][:300]

    def converse(self, messages, effort=None, on_token=None, on_status=None, hint=None, style="reason"):
        """Answer the last message of a conversation like a chat assistant: a full Markdown reply.
        Think: one careful pass. All in: several independent replies, majority vote on the final answer,
        then a verification pass. Instant: a short direct reply."""
        from .. import effort as eff, jobs
        e = eff.get(effort)
        status = on_status or (lambda m: None)
        msgs = list(messages)
        if hint is not None:
            msgs[-1] = dict(msgs[-1], content=msgs[-1]["content"] + f"\n\n(A symbolic engine tentatively suggests: "
                                                                    f"{hint.answer}. Verify independently.)")
        if style == "plain" and e["name"] != "instant":  # the default: a normal assistant reply, no imposed method
            status(f"answering with {self.model}")
            txt = self.chat(msgs, system=PLAIN_SYSTEM, on_token=on_token, temperature=0.5)
            think, reply, final = self.split_reply(txt)
            meta = {"kind": "likely"}
            if re.search(r"(?i)FINAL ANSWER", txt):
                meta["final"] = final
            return Answer(reply, f"{self.name}:{self.model}", 0.7, [think] if think else [], format="markdown", meta=meta)
        if e["name"] == "instant":
            status(f"answering quickly with {self.model}")
            txt = self.chat(msgs, system=INSTANT_SYSTEM, on_token=on_token, max_tokens=900)
            txt = re.sub(r"(?im)^\s*FINAL ANSWER:\s*", "", txt).strip()
            return Answer(txt, f"{self.name}:{self.model}", 0.6, ["Instant answer: no step-by-step reasoning or "
                          "cross-checking. Choose Think or All in for harder questions."], format="markdown",
                          meta={"kind": "likely"})
        outs = []
        for i in range(e["samples"]):
            jobs.check()
            status(f"reasoning with {self.model}" if i == 0 else
                   f"cross-checking: independent line of reasoning {i + 1} of {e['samples']}")
            try:
                outs.append(self.split_reply(self.chat(msgs, temperature=0.2 if i == 0 else 0.8,
                                                       on_token=on_token if i == 0 else None)))
            except Exception:
                if i == 0:
                    raise
        if not outs:
            return None
        norm = lambda f: f.lower().strip().rstrip(".")
        votes = collections.Counter(norm(o[2]) for o in outs)
        best, n = votes.most_common(1)[0]
        think, reply, final = next(o for o in outs if norm(o[2]) == best)
        trace = ([f"Self-consistency: {n}/{len(outs)} independent lines of reasoning agree."] if len(outs) > 1 else [])
        if think:
            trace.append(think)
        conf = 0.85 * n / len(outs) if len(outs) > 1 else 0.72
        if e["verify"]:
            jobs.check()
            status("verifying: checking the answer for mistakes")
            try:
                convo = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in msgs[-6:])
                v = self._gen(f"Conversation (latest last):\n{convo}\n\nProposed reply:\n{reply}", 0.1,
                              system=VERIFY_SYSTEM)
                fm = re.findall(r"FINAL ANSWER:\s*(.+)", v)
                verdict = (re.findall(r"VERDICT:\s*(\w+)", v) or ["?"])[-1].lower()
                if verdict == "corrected" and fm:
                    note = re.sub(r"(?is)VERDICT:.*", "", v).strip()
                    reply = f"{reply}\n\n> **Correction after verification:** {fm[-1].strip()}\n\n{note[:1500]}"
                    trace.insert(0, "Verification found a mistake and corrected the answer.")
                    conf = min(conf, 0.75)
                elif verdict == "correct":
                    trace.insert(0, "Verification: an independent check found no mistakes.")
                    conf = min(0.92, conf + 0.07)
            except Exception:
                trace.insert(0, "Verification could not run.")
        return Answer(reply, f"{self.name}:{self.model}", conf, trace, format="markdown",
                      meta={"kind": "likely", "final": final})

    def available(self):
        try:
            urllib.request.urlopen(f"{self.host}/api/tags", timeout=2).read()
            return True
        except Exception:
            return False

    def solve(self, question, hint=None, on_token=None, on_status=None, sources=None, context="", effort=None,
              model=None, web_kind="fact"):
        """effort: 'instant' | 'think' | 'deep' (see oracle.effort). model: overrides self.model for this call."""
        from .. import effort as eff
        e = eff.get(effort)
        if not self.available():
            return None
        if model and model != self.model:  # answer with another model, without changing the default
            saved = self.model
            self.model = model
            try:
                return self.solve(question, hint, on_token, on_status, sources, context, effort, web_kind=web_kind)
            finally:
                self.model = saved
        if context:  # a conversation: earlier turns come first
            question = f"Conversation so far:\n{context}\n\nNew question (answer this one): {question}"
        if sources:
            return self._solve_with_sources(question, sources, on_token, on_status, web_kind)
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

    def _solve_with_sources(self, question, sources, on_token, on_status, kind="fact"):
        """Answer from freshly fetched web pages, reasoning about them and citing them. kind: opinion (form a
        judgment and commit to it), howto (complete steps, one command per copyable block) or fact."""
        from ..search import context_block
        from .. import webanswer
        say = on_status or (lambda m: None)
        say({"opinion": "weighing the sources and forming an opinion", "howto": "writing the step-by-step instructions"}
            .get(kind, f"reading the sources with {self.model}"))
        prompt = (f"Web pages retrieved just now for this question. They may be incomplete, outdated or wrong.\n\n"
                  f"{context_block(sources)}\n\nQuestion: {question}")
        try:
            txt = self._gen(prompt, 0.3 if kind == "opinion" else 0.2, on_token, system=webanswer.system_prompt(kind))
        except Exception:
            return None
        _, reply, final = self.split_reply(txt)
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", reply) if 0 < int(n) <= len(sources)})
        conf = 0.8 if cited else 0.55
        note = (f"Answer cites {len(cited)} of {len(sources)} sources." if cited
                else "The answer does not cite the sources; treat it as the model's own knowledge.")
        label = {"opinion": "A judgment formed from the sources.", "howto": "Instructions built from the sources."}.get(kind)
        return Answer(reply, f"{self.name}:{self.model}+web", conf, [x for x in (label, note) if x], format="markdown",
                      meta={"kind": "sourced" if cited else "likely", "final": final, "web_kind": kind,
                            "sources": [{"n": x["n"], "title": x["title"], "url": x["url"]} for x in sources],
                            "cited": cited})
