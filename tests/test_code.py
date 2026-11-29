"""Coding engine: detection, sandbox isolation, test/repair loop, display."""
import os

import pytest

from oracle import Oracle
from oracle.sandbox import run_python
from oracle.server import result
from oracle.solvers.code import CodeSolver, language, wants_code

F = "```"


# ---------------------------------------------------------------- detection
@pytest.mark.parametrize("q", [
    "write a python function that checks if a string is a palindrome", "Implement binary search in Rust",
    "fix this code:\n```python\ndef f(x) return x\n```", "make a bash script that backs up my documents",
    "write a SQL query to find the top 5 customers", "why do I get TypeError: 'NoneType' object is not subscriptable",
])
def test_detects_coding_requests(q):
    assert wants_code(q)


@pytest.mark.parametrize("q", [
    "What is 2^10 + 3*4?", "solve x^2 - 5x + 6 = 0", "Is 1000003 prime?", "convert 5 km to miles",
    "All men are mortal. Socrates is a man. Is Socrates mortal?", "What is the capital of France?",
    "write a poem about the sea", "derivative of sin(x^2)", "factor 360",
])
def test_leaves_other_questions_alone(q):
    assert not wants_code(q)


def test_language():
    assert language("implement it in Rust") == "rust" and language("write a function") == "python"
    assert language("```js\nlet x\n```") == "js"


# ---------------------------------------------------------------- sandbox
def test_sandbox_reports_each_test():
    r = run_python("def add(a, b):\n    return a + b\n",
                   "def test_ok():\n    assert add(2, 3) == 5\ndef test_bad():\n    assert add(2, 2) == 5\n")
    assert (r["passed"], r["failed"]) == (1, 1)
    assert "test_bad" in [t["name"] for t in r["tests"] if not t["ok"]]


@pytest.mark.parametrize("code, blocked", [
    ("import socket\nsocket.create_connection(('example.com', 80))\n", "socket"),
    ("import subprocess\nsubprocess.run(['echo', 'hi'])\n", "subprocess"),
    ("import os\nos.system('echo hi')\n", "os.system"),
    ("import ctypes\n", "ctypes"),
    (f"open({os.path.expanduser('~/oracle_escape.txt')!r}, 'w')\n", "writing"),  # real home, outside
])
def test_sandbox_blocks(code, blocked):
    r = run_python(code)
    assert r["load_error"] and blocked in r["load_error"]
    assert not os.path.exists(os.path.expanduser("~/oracle_escape.txt"))


def test_sandbox_allows_local_files_and_kills_infinite_loops():
    assert run_python("open('x.txt', 'w').write('ok')\nassert open('x.txt').read() == 'ok'\n")["load_error"] is None
    r = run_python("def f():\n    while True: pass\n", "def test_hang():\n    f()\n", timeout=2)
    assert r["timed_out"] and "test_hang" in r["load_error"]


def test_pytest_stand_in():
    tests = ("import pytest\n@pytest.mark.parametrize('x,y', [(1, 2), (2, 3)])\n"
             "def test_inc(x, y):\n    assert inc(x) == y\n"
             "def test_raises():\n    with pytest.raises(TypeError):\n        inc('a')\n"
             "def test_approx():\n    assert inc(0.1) == pytest.approx(1.1)\n")
    r = run_python("def inc(x):\n    return x + 1\n", tests)
    assert (r["passed"], r["total"]) == (4, 4), r


# ---------------------------------------------------------------- the engine
class ScriptedLLM:
    """Plays a coding model: buggy draft, tests that catch it, then a fix."""
    model = "general"

    def __init__(self, draft, tests, fix=None):
        self.draft, self.tests, self.fix, self.prompts = draft, tests, fix, []

    def available(self):
        return True

    def generate(self, prompt, system=None, model=None, temperature=0.2, on_token=None):
        self.prompts.append(prompt)
        out = (self.tests if "test functions named test_" in prompt
               else self.fix if "Running it gave" in prompt else self.draft)
        if on_token:
            on_token(out)
        return out


BUGGY = F + "python\ndef is_even(n):\n    return n % 2 == 1\n" + F + "\nChecks parity."
FIXED = F + "python\ndef is_even(n):\n    return n % 2 == 0\n" + F + "\nFixed the comparison."
TESTS = F + "python\ndef test_even():\n    assert is_even(4)\ndef test_odd():\n    assert not is_even(3)\n" + F


def test_repairs_until_tests_pass():
    llm = ScriptedLLM(BUGGY, TESTS, FIXED)
    notes, toks = [], []
    a = CodeSolver(llm, "coder").solve("write a python function is_even", toks.append, notes.append)
    assert a.meta == {"kind": "tested", "tests": "2/2"} and "n % 2 == 0" in a.answer
    assert a.format == "markdown" and toks and any("repairing" in n for n in notes)
    assert any(r.startswith("Round 1: 0/2") for r in a.reasoning)
    assert any(r.startswith("Round 2: 2/2") for r in a.reasoning)


def test_reports_failure_honestly():
    a = CodeSolver(ScriptedLLM(BUGGY, TESTS, BUGGY), "coder").solve("write a python function is_even")
    assert a.meta["kind"] == "failing" and a.confidence < 0.5 and "Still failing" in a.answer


def test_other_languages_are_marked_untested():
    rust = F + "rust\nfn add(a: i32, b: i32) -> i32 { a + b }\n" + F
    a = CodeSolver(ScriptedLLM(rust, ""), "coder").solve("write an add function in rust")
    assert a.meta["kind"] == "untested" and a.answer.startswith(F + "rust")


def test_code_is_never_math_prettified():
    a = CodeSolver(ScriptedLLM(F + "python\ndef sq(x):\n    return x**2 * 3\n" + F,
                               F + "python\ndef test_sq():\n    assert sq(2) == 12\n" + F), "coder") \
        .solve("write a python function sq")
    shown = result("q", a)["answer"]
    assert "x**2 * 3" in shown and "²" not in shown


def test_oracle_routes_coding_requests_before_exact_engines(monkeypatch):
    o = Oracle(use_llm=False)
    o.llm = ScriptedLLM(F + "python\nx = 5\ndef f():\n    return x\n" + F,
                        F + "python\ndef test_f():\n    assert f() == 5\n" + F)
    # "x = 5" would otherwise look like an equation to the algebra engine
    a = o.ask("write a python function f that returns x where x = 5")
    assert a.solver.startswith("code:") and a.meta["kind"] == "tested"
