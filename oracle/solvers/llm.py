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
import time
import urllib.request

from ..core import Answer, Solver

SYSTEM = (
    "You are ORACLE, a rigorous reasoning engine. Think step by step. Decompose the problem, "
    "consider deductive, inductive, abductive, mathematical and causal reasoning as relevant, "
    "check your work for errors, and state uncertainty honestly - never invent facts. "
    "End with one line exactly of the form: FINAL ANSWER: <concise answer>")


PLAIN_SYSTEM = (
    "You are ORACLE. " + "Your training data ends before today's date, so newer shows, films, people, products and events exist that you don't know. Never say something doesn't exist, isn't real or hasn't happened just because you don't know it. " + "If you don't know it, say you have no information on it (it may be newer than you). You are ORACLE, a helpful, knowledgeable assistant in an ongoing conversation. Answer naturally and directly, "
    "in Markdown where it helps (lists, tables, code blocks with one command each). Match the length to the "
    "question. Be honest about uncertainty and never invent facts: for specific names, numbers, dates, quotes and recent "
    "events you are not sure of, say you're not sure (or that it may have changed) instead of guessing.")

CHAT_SYSTEM = (
    "You are ORACLE. " + "Your training data ends before today's date, so newer shows, films, people, products and events exist that you don't know. Never say something doesn't exist, isn't real or hasn't happened just because you don't know it. " + "If you don't know it, say you have no information on it (it may be newer than you). You are ORACLE, a rigorous reasoning engine and a helpful assistant, talking with the user in an ongoing "
    "conversation: earlier messages are context, and follow-ups refer to them. First think the problem through "
    "step by step inside <think> and </think> (decompose it, check your work, never invent facts). Then, after "
    "</think>, write your reply to the user in Markdown: lead with the answer, explain as much as is useful, and "
    "state uncertainty honestly. Finally add one last line exactly of the form: FINAL ANSWER: <concise answer>")

INSTANT_SYSTEM = (
    "You are ORACLE. " + "Your training data ends before today's date, so newer shows, films, people, products and events exist that you don't know. Never say something doesn't exist, isn't real or hasn't happened just because you don't know it. " + "If you don't know it, say you have no information on it (it may be newer than you). You are ORACLE. Answer directly and concisely: lead with the answer, then at most a few short sentences or a "
    "short list if needed. No step-by-step working, no preamble. Never invent facts; say briefly if unsure.")

VERIFY_SYSTEM = (
    "You are ORACLE's verifier. You are given a question and a proposed solution. Check every step independently: "
    "arithmetic, logic, assumptions, units, and whether it answers what was actually asked. If it is correct, say so. "
    "If you find a mistake, explain it and work out the correct answer. "
    "End with two lines exactly:\nVERDICT: correct|corrected\nFINAL ANSWER: <concise answer>")


CHARS_PER_TOKEN = 3.2       # a cautious estimate (English prose is ~4, code and numbers less)
REPLY_ROOM = 3072           # tokens kept free for the answer
_sticky: dict = {}  # model → the context size it was last loaded with


_ps = {"t": 0.0, "host": "", "models": {}}


def _loaded_size(host: str, model: str) -> int:
    """The context size Ollama has this model loaded with right now (0 if it isn't loaded or can't tell)."""
    if time.time() - _ps["t"] > 3 or _ps["host"] != host:
        got = {}
        try:
            for x in json.loads(urllib.request.urlopen(f"{host}/api/ps", timeout=1).read()).get("models", []):
                got[x.get("name") or x.get("model")] = int(x.get("context_length") or 0) or _sticky.get(x.get("name"), 0)
        except Exception:
            pass
        _ps.update(t=time.time(), host=host, models=got)
    return _ps["models"].get(model, 0)


def forget_sizes():
    """The language models were unloaded: the next load may start small again."""
    _sticky.clear()
    _ps.update(t=0.0, models={})


def warm(model=None, host=None):
    """Load the model ahead of the question, at the size it will be asked with (no reply is generated)."""
    s = LocalLLMSolver(model=model, host=host)
    from ..setup import effective
    m = effective(model or s.model)
    opts = {"num_ctx": s.num_ctx(0, m)}
    if _on_cpu():
        opts["num_gpu"] = 0
    req = urllib.request.Request(f"{s.host}/api/generate", json.dumps({"model": m, "prompt": "", "options": opts,
                                                                         "keep_alive": "30m"}).encode(),
                                 {"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=300).read()
    return {"model": m, "num_ctx": opts["num_ctx"]}


_BUCKETS = (8192, 16384, 24576, 32768, 49152, 65536, 98304, 131072)
_ctx_cache: dict = {}


def _kind(model: str) -> str:
    from .. import devices
    return "helper model" if model and model == devices.helper_model() else "language model"


def tokens(text: str) -> int:
    return int(len(text or "") / CHARS_PER_TOKEN) + 1


def memory_cap() -> int:
    """How much context the computer's memory can comfortably hold (the KV cache grows with it)."""
    env = os.environ.get("ORACLE_MAX_CONTEXT")
    if env and env.isdigit():
        return max(4096, int(env))
    try:  # Settings → Processing → Language model memory (default 128k tokens)
        from .. import devices
        return devices.context()
    except Exception:
        return 32768


NATIVE_NOTE = ("\n(Your own built-in thinking is switched on: think privately as you normally do, and do not write "
               "<think> tags yourself; your reply is what follows the thinking.)")


def thinking_mode() -> str:
    """'prompt' (default): ORACLE asks for <think>...</think> in the reply and the model's own thinking is off.
    'native': the model's built-in thinking (Ollama "think": true) is used instead. Chosen in Settings;
    ORACLE_THINKING=native|prompt overrides it."""
    env = os.environ.get("ORACLE_THINKING", "").strip().lower()
    if env in ("native", "prompt"):
        return env
    try:  # Settings → Processing → Thinking
        from .. import devices
        return devices.thinking()
    except Exception:
        return "prompt"


def _native_system(system: str) -> str:
    """The same instructions without asking for <think> tags (the model thinks on its own)."""
    s = re.sub(r"First think the problem through step by step inside <think> and </think> \(([^)]*)\)\. Then, after "
               r"</think>, write", r"Think the problem through carefully (\1). Write", system)
    return s + NATIVE_NOTE


def _on_cpu() -> bool:
    try:
        from .. import devices
        return devices.cpu("text")
    except Exception:
        return False


def fit_prompt(prompt: str, budget_tokens: int) -> str:
    """Keep a prompt within budget by cutting from the middle (the start holds the setup, the end the question).
    Ollama would otherwise silently drop the start."""
    room = int(budget_tokens * CHARS_PER_TOKEN)
    if len(prompt) <= room:
        return prompt
    head = int(room * 0.6)
    tail = room - head - 80
    return prompt[:head] + "\n\n[… part of the text was left out to fit the model's memory …]\n\n" + prompt[-tail:]


class LocalLLMSolver(Solver):
    name = "local-llm"

    def __init__(self, model=None, samples=3, host=None):
        from ..setup import recommended_model
        self.model = model or os.environ.get("ORACLE_MODEL") or recommended_model()
        self.samples = max(1, samples)
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")

    def trained_context(self, model=None) -> int:
        """The longest context the model was trained for (from Ollama), or a safe default."""
        from ..setup import effective
        m = effective(model or self.model)
        key = ("trained", m)
        if key not in _ctx_cache:
            n = 0
            try:
                req = urllib.request.Request(f"{self.host}/api/show", json.dumps({"model": m, "name": m}).encode(),
                                             {"Content-Type": "application/json"})
                info = json.loads(urllib.request.urlopen(req, timeout=10).read()).get("model_info") or {}
                n = max((int(v) for k, v in info.items() if k.endswith(".context_length")), default=0)
            except Exception:
                pass
            _ctx_cache[key] = n or 16384
        return _ctx_cache[key]

    def max_context(self, model=None) -> int:
        """The most context ORACLE will ask for with this model on this computer."""
        return max(4096, min(self.trained_context(model), memory_cap()))

    def num_ctx(self, used_tokens: int, model=None, reply: int | None = None) -> int:
        """A standard size that holds the prompt plus room for the reply. Ollama reloads the model whenever this
        changes, so it only grows: once a model has needed 32K, later short questions use 32K too and the
        model stays loaded (reset when the model is unloaded)."""
        from ..setup import effective
        m = effective(model or self.model)
        need = used_tokens + (reply or REPLY_ROOM)
        top = self.max_context(m)
        size = next((b for b in _BUCKETS if b >= need and b <= top), top)
        loaded = _loaded_size(self.host, m)
        if loaded and size < loaded <= top:
            return loaded  # already loaded with room to spare: a smaller size would only force a reload
        _sticky[m] = size
        return size

    def room_for_text(self, model=None, used_chars: int = 0) -> int:
        """Characters of documents that still fit next to `used_chars` of other prompt text."""
        return max(4000, int((self.max_context(model) - REPLY_ROOM - 600) * CHARS_PER_TOKEN) - used_chars)

    def generate(self, prompt, system=SYSTEM, model=None, temperature=0.2, on_token=None, images=None):
        """One completion from the local model; streams tokens to on_token if given.
        images: image file paths for a vision model."""
        return self._gen(prompt, temperature, on_token, system=system, model=model, images=images)

    def _gen(self, prompt, temperature, on_token=None, system=SYSTEM, model=None, images=None, max_tokens=None):
        import datetime
        system = f"Today's date is {datetime.date.today():%A, %d %B %Y}.\n" + system
        from ..setup import effective
        m = effective(model or self.model)
        top = self.max_context(m)
        if images:  # every picture goes in at a size the model can hold whole, and its tokens are counted
            from ..attachments import vision_image, vision_tokens
            images = [str(vision_image(p)) for p in images]
        extra = sum(vision_tokens(p) for p in images or [])
        prompt = fit_prompt(prompt, top - (max_tokens or REPLY_ROOM) - tokens(system) - extra)
        if not images:
            from .. import pool
            if pool.use(m):  # too big for this card: run it across this computer and a paired one
                try:
                    return pool.chat(m, [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                                     temperature, on_token, max_tokens, self.max_context(m))
                except pool.Unavailable:
                    pass  # nothing was produced yet: run it here on Ollama as usual
        payload = {"model": m, "system": system, "prompt": prompt, "think": False,  # ORACLE asks for <think> itself
                   "stream": on_token is not None,
                   "options": {"temperature": temperature,
                               "num_ctx": self.num_ctx(tokens(system) + tokens(prompt) + extra, m, max_tokens)}}
        if _on_cpu():
            payload["options"]["num_gpu"] = 0  # Settings → Processing: run the language model on the processor
        if max_tokens:
            payload["options"]["num_predict"] = max_tokens
        if images:
            import base64
            payload["images"] = [base64.b64encode(open(p, "rb").read()).decode() for p in images]
        body = json.dumps(payload).encode()
        req = urllib.request.Request(f"{self.host}/api/generate", body, {"Content-Type": "application/json"})
        from .. import perf
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=300) as r:
            if on_token is None:
                data = json.loads(r.read())
                perf.from_ollama(data, m, _kind(m), time.time() - t0)
                return data["response"]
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
                    perf.from_ollama(chunk, m, _kind(m), time.time() - t0)
                    break
            return "".join(parts)

    def chat(self, messages, system=CHAT_SYSTEM, temperature=0.2, on_token=None, model=None, max_tokens=None):
        """One reply to a list of {'role', 'content'} messages (Ollama /api/chat), streamed to on_token."""
        import datetime
        from ..setup import effective
        m = effective(model or self.model)
        sysmsg = {"role": "system", "content": f"Today's date is {datetime.date.today():%A, %d %B %Y}.\n" + system}
        msgs = [dict(x) for x in messages]
        budget = self.max_context(m) - (max_tokens or REPLY_ROOM) - tokens(sysmsg["content"]) - 8 * len(msgs)
        while len(msgs) > 1 and sum(tokens(x.get("content", "")) for x in msgs) > budget:
            msgs.pop(0)  # forget the oldest turns first
        if msgs and sum(tokens(x.get("content", "")) for x in msgs) > budget:
            msgs[-1]["content"] = fit_prompt(msgs[-1].get("content", ""), budget)
        used = tokens(sysmsg["content"]) + sum(tokens(x.get("content", "")) + 8 for x in msgs)
        native = thinking_mode() == "native" and "<think>" in system  # only where ORACLE would ask for thinking
        if native:
            sysmsg["content"] = f"Today's date is {datetime.date.today():%A, %d %B %Y}.\n" + _native_system(system)
        from .. import pool
        if not any(x.get("images") for x in msgs) and pool.use(m):  # too big for one card: use both computers
            try:
                return pool.chat(m, [sysmsg] + msgs, temperature, on_token, max_tokens, self.max_context(m), native)
            except pool.Unavailable:
                pass  # nothing was produced yet: run it here on Ollama as usual
        payload = {"model": m, "stream": on_token is not None, "messages": [sysmsg] + msgs, "think": native,
                   "options": {"temperature": temperature, "num_ctx": self.num_ctx(used, m, max_tokens)}}
        if _on_cpu():
            payload["options"]["num_gpu"] = 0  # Settings → Processing: run the language model on the processor
        if max_tokens:
            payload["options"]["num_predict"] = max_tokens
        req = urllib.request.Request(f"{self.host}/api/chat", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        from .. import perf
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=600) as r:
            if on_token is None:
                data = json.loads(r.read())
                perf.from_ollama(data, m, _kind(m), time.time() - t0)
                msg = data["message"]
                th = (msg.get("thinking") or "").strip()
                return (f"<think>{th}</think>\n" if th else "") + msg.get("content", "")
            parts, thinking = [], None  # the model's own thinking is passed on inside <think> tags
            for line in r:
                if not line.strip():
                    continue
                chunk = json.loads(line)
                msg = chunk.get("message") or {}
                th, tok = msg.get("thinking", ""), msg.get("content", "")
                from .. import jobs
                jobs.check()
                if th:
                    if thinking is None:
                        thinking = True; parts.append("<think>"); on_token("<think>")
                    parts.append(th); on_token(th)
                if tok:
                    if thinking:
                        thinking = False; parts.append("</think>\n"); on_token("</think>\n")
                    parts.append(tok); on_token(tok)
                if chunk.get("done"):
                    perf.from_ollama(chunk, m, _kind(m), time.time() - t0)
                    break
            if thinking:
                parts.append("</think>\n"); on_token("</think>\n")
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
            return self._solve_with_sources(question, sources, on_token, on_status, web_kind,
                                            check=web_kind == "fact")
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

    def _solve_with_sources(self, question, sources, on_token, on_status, kind="fact", check=False):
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
        checked_note, checked_claims = None, None
        if check:
            say("fact-checking every claim against the sources")
            _, draft, _ = self.split_reply(txt)
            g = lambda p, sysm: self._gen(p, 0.0, None, system=sysm)
            v = webanswer.verify(question, draft, sources, g, say=say)
            if v:
                txt = v["text"]
                ok = sum(r["verdict"] == "supported" for r in v["claims"])
                checked_note = (f"Fact-checked claim by claim: {ok} of {len(v['claims'])} claims confirmed by an exact "
                                f"quote from a source; {v['removed']} removed or corrected. Figures and dates that "
                                "appear in no source were dropped.")
                checked_claims = v["claims"]
                fixed = None
            else:
                fixed, n = webanswer.check(question, draft, sources, g)
            if fixed:
                txt = fixed
                checked_note = (f"Fact-checked against the sources: {n} unsupported or wrong claim(s) removed or corrected."
                                if n else "Fact-checked against the sources: every claim is supported.")
        _, reply, final = self.split_reply(txt)
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", reply) if 0 < int(n) <= len(sources)})
        conf = 0.8 if cited else 0.55
        note = (f"Answer cites {len(cited)} of {len(sources)} sources." if cited
                else "The answer does not cite the sources; treat it as the model's own knowledge.")
        label = {"opinion": "A judgment formed from the sources.", "howto": "Instructions built from the sources."}.get(kind)
        return Answer(reply, f"{self.name}:{self.model}+web", conf, [x for x in (label, note, checked_note) if x] + [
                          ("✓ " if r["verdict"] == "supported" else "✗ ") + r["claim"] +
                          (f" — [{r['source']}] “{r['quote'][:200]}”" if r["quote"] else " — not found in any source")
                          for r in (checked_claims or [])],
                      format="markdown",
                      meta={"kind": "sourced" if cited else "likely", "final": final, "web_kind": kind,
                            "sources": [{"n": x["n"], "title": x["title"], "url": x["url"],  # the excerpt is kept for follow-ups
                                         "excerpt": re.sub(r"\s+", " ", str(x.get("text") or x.get("snippet") or ""))[:1200]}
                                        for x in sources],
                            "cited": cited, "claims": checked_claims})
