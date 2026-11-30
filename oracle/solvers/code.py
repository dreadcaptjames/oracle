"""Coding engine: write code with a local coding model, then test and repair it.

For Python:
  1. the model writes a solution (streamed live)
  2. the model writes independent test functions for it
  3. both run in the sandbox (oracle.sandbox); each test is reported
  4. on failure the errors go back to the model to fix, up to MAX_ROUNDS
The answer is labelled TESTED only when every test passes. Code in other
languages is written but labelled UNTESTED, because ORACLE does not run it.
"""
from __future__ import annotations

import re

from .. import sandbox
from ..core import Answer

MAX_ROUNDS = 3

LANGS = {
    "python": r"\bpython\b|\.py\b", "javascript": r"\bjavascript\b|\bjs\b|\bnode(js)?\b|\breact\b",
    "typescript": r"\btypescript\b|\bts\b", "java": r"\bjava\b(?!script)", "c#": r"\bc#|\bcsharp\b|\.net\b",
    "c++": r"\bc\+\+|\bcpp\b", "c": r"\bin c\b|\bc program\b|\bc code\b", "go": r"\bgolang\b|\bin go\b",
    "rust": r"\brust\b", "ruby": r"\bruby\b", "php": r"\bphp\b", "swift": r"\bswift\b",
    "kotlin": r"\bkotlin\b", "sql": r"\bsql\b|\bquery\b.*\btable\b", "bash": r"\bbash\b|\bshell script\b",
    "powershell": r"\bpowershell\b", "html": r"\bhtml\b|\bcss\b", "r": r"\bin r\b|\br script\b",
}

_INTENT = re.compile(
    r"```|\bdef\s+\w+\(|\bfunction\s+\w+\(|\bclass\s+\w+[:({]|"
    r"\b(write|create|implement|code|build|make|generate|give me)\b.{0,40}"
    r"\b(function|program|script|class|method|algorithm|code|snippet|regex|regular expression|parser|api|cli|"
    r"sort|decorator|module|query|endpoint|component)\b|"
    r"\b(fix|debug|refactor|optimi[sz]e|review|explain)\b.{0,30}\b(code|function|bug|script|program|this)\b|"
    r"\b(in|using)\s+(python|javascript|typescript|java|rust|golang|c\+\+|c#|ruby|php|swift|kotlin|sql|bash)\b|"
    r"\b(traceback|stack trace|syntaxerror|typeerror|nameerror|segfault|null pointer)\b",
    re.I | re.S)

CODE_SYSTEM = (
    "You are ORACLE's coding engine, an expert software engineer. Write correct, idiomatic, complete code. "
    "Reply with exactly ONE fenced code block containing the full solution, followed by at most three short "
    "sentences explaining it. Do not include tests or example output unless asked.")


def wants_code(question: str) -> bool:
    return bool(_INTENT.search(question))


def language(question: str) -> str:
    fence = re.search(r"```(\w+)", question)
    if fence:
        return fence.group(1).lower()
    for lang, pat in LANGS.items():
        if re.search(pat, question, re.I):
            return lang
    return "python"


def blocks(text: str):
    """All fenced code blocks as (lang, code)."""
    return [(m.group(1).lower(), m.group(2)) for m in
            re.finditer(r"```([\w#+.-]*)[^\n]*\n(.*?)```", text, re.S)]


def first_code(text: str, lang: str | None = None) -> str | None:
    bs = blocks(text)
    if not bs:
        return None
    if lang:
        for l, c in bs:
            if l in (lang, "py" if lang == "python" else lang):
                return c
    return bs[0][1]


def prose(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.S).strip()


class CodeSolver:
    name = "code"

    def __init__(self, llm, model: str, rounds: int = MAX_ROUNDS):
        self.llm, self.model = llm, model
        self.rounds = max(0, int(rounds))  # 0: write the code only (Instant); no tests or sandbox

    def _ask(self, prompt, on_token=None, temperature=0.2):
        return self.llm.generate(prompt, system=CODE_SYSTEM, model=self.model,
                                 temperature=temperature, on_token=on_token)

    def solve(self, question, on_token=None, on_status=None) -> Answer:
        status = on_status or (lambda m: None)
        lang = language(question)
        trace = [f"Coding model: {self.model} · language: {lang}"]
        lang_hint = ("Write it in Python 3 using only the standard library unless the task says otherwise. "
                     "Do not call input() or start servers/loops at import time; put any demo under "
                     "`if __name__ == '__main__':`." if lang == "python" else f"Write it in {lang}.")
        status(f"writing the code with {self.model}")
        reply = self._ask(f"{question}\n\n{lang_hint}", on_token=on_token)
        code = first_code(reply, lang)
        if code is None:  # the model answered in prose (e.g. an explanation request)
            return Answer(reply.strip(), f"code:{self.model}", 0.6, trace, format="markdown",
                          meta={"kind": "likely"})
        explanation = prose(reply)

        if self.rounds == 0:
            trace.append("Instant: written without running or testing it (choose Think to test and repair it).")
            return self._answer(code, lang, explanation, trace, kind="untested", conf=0.55)
        if lang != "python":
            trace.append(f"{lang} code is not executed by ORACLE, so it is unverified.")
            return self._answer(code, lang, explanation, trace, kind="untested", conf=0.6)

        status("writing independent tests")
        tests = first_code(self._ask(
            "Task:\n" + question + "\n\nProposed solution:\n```python\n" + code + "```\n\n"
            "Write 3 to 6 test functions named test_* that check the solution meets the TASK (not just what the "
            "code happens to do), including edge cases. Use plain assert statements (pytest.raises, pytest.approx and "
            "@pytest.mark.parametrize are also available; no other test libraries or fixtures). The solution's functions "
            "and classes are already defined in scope: do not import them, and do not redefine them. "
            "Reply with one ```python code block only.", temperature=0.1), "python")
        if tests and "def test_" not in tests:
            tests = None
        if tests:
            trace.append("Tests written by the model:\n```python\n" + tests.strip() + "\n```")

        report = None
        for rnd in range(1, self.rounds + 1):
            status(f"running the code in the sandbox (round {rnd} of {self.rounds})")
            report = sandbox.run_python(code, tests)
            trace.append(f"Round {rnd}: {sandbox.summarize(report)}")
            ok = not report["load_error"] and report["failed"] == 0
            if ok:
                break
            if rnd == self.rounds:
                break
            status(f"{sandbox.summarize(report).splitlines()[0]}; repairing (round {rnd + 1} of {self.rounds})")
            fix = self._ask(
                "Task:\n" + question + "\n\nCurrent solution:\n```python\n" + code + "```\n\n"
                + ("Tests:\n```python\n" + tests + "```\n\n" if tests else "")
                + "Running it gave:\n" + sandbox.summarize(report) + "\n\n"
                "Fix the solution so it correctly does the task. If, judged against the TASK, a test itself is "
                "wrong, write a line `WRONG_TEST: test_name` for it. Then give the complete corrected solution "
                "in one ```python block.", temperature=0.2)
            wrong = set(re.findall(r"WRONG_TEST:\s*(test_\w+)", fix))
            if tests and wrong and len(wrong) < max(2, report["total"]):
                tests = _drop_tests(tests, wrong)
                trace.append("Discarded tests the model judged wrong: " + ", ".join(sorted(wrong)))
            new = first_code(fix, "python")
            if new:
                code = new
                explanation = prose(fix.replace("WRONG_TEST", "")) or explanation

        if report and not report["load_error"] and report["total"] and report["failed"] == 0:
            return self._answer(code, lang, explanation, trace, kind="tested", conf=0.93,
                                tests=f"{report['passed']}/{report['total']}")
        if report and not report["load_error"] and not report["total"]:
            return self._answer(code, lang, explanation, trace, kind="untested", conf=0.6,
                                note="Runs without errors, but no tests could be generated.")
        summary = sandbox.summarize(report).splitlines()[0] if report else "not run"
        return self._answer(code, lang, explanation, trace, kind="failing", conf=0.3,
                            note=f"Still failing after {self.rounds} rounds: {summary}. Review before use.")

    def _answer(self, code, lang, explanation, trace, kind, conf, tests=None, note=None):
        text = f"```{lang}\n{code.rstrip()}\n```"
        if explanation:
            text += "\n\n" + explanation
        if note:
            text += "\n\n⚠ " + note
        meta = {"kind": kind}
        if tests:
            meta["tests"] = tests
        return Answer(text, f"code:{self.model}", conf, trace, format="markdown", meta=meta)


def _drop_tests(tests: str, names: set) -> str:
    out, skip = [], False
    for line in tests.splitlines():
        m = re.match(r"def (test_\w+)\s*\(", line)
        if m:
            skip = m.group(1) in names
        elif line and not line[0].isspace():
            skip = False
        if not skip:
            out.append(line)
    return "\n".join(out) + "\n"
