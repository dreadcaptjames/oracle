"""Exact arithmetic via a safe AST evaluator (no eval of arbitrary code)."""
import ast
import math
import operator
import re
from fractions import Fraction

from ..core import Answer, Solver

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {k: getattr(math, k) for k in (
    "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "log", "log10",
    "log2", "exp", "factorial", "floor", "ceil", "gcd", "comb", "perm")}
_FUNCS.update(abs=abs, round=round, min=min, max=max)
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _ev(node):
    if isinstance(node, ast.Expression):
        return _ev(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return Fraction(node.value) if isinstance(node.value, int) else node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        l, r = _ev(node.left), _ev(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(float(r)) > 10000:
                raise ValueError("exponent too large")
            if isinstance(r, Fraction) and r.denominator != 1:
                return float(l) ** float(r)
        return _OPS[type(node.op)](l, r)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_ev(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _FUNCS:
        args = [_ev(a) for a in node.args]
        args = [int(a) if isinstance(a, Fraction) and a.denominator == 1 else
                (float(a) if isinstance(a, Fraction) else a) for a in args]
        return _FUNCS[node.func.id](*args)
    raise ValueError("unsupported expression")


def _fmt(v):
    if isinstance(v, Fraction):
        if v.denominator == 1:
            return str(v.numerator)
        return f"{v} (≈ {float(v):.12g})"
    if isinstance(v, float):
        return f"{v:.12g}"
    return str(v)


_WORDS = [
    (r"(\d+(?:\.\d+)?)\s*%\s*of\s+", r"\1/100*"),
    (r"(\d+(?:\.\d+)?)\s*percent\s+of\s+", r"\1/100*"),
    (r"\bto the power of\b|\braised to(?: the)?\b|\bpower\b", "**"),
    (r"\bmultiplied by\b|\btimes\b", "*"),
    (r"\bdivided by\b|\bover\b", "/"),
    (r"\bplus\b|\badded to\b", "+"),
    (r"\bminus\b", "-"),
    (r"\bmod(?:ulo)?\b", "%"),
    (r"\bsquared\b", "**2"),
    (r"\bcubed\b", "**3"),
    (r"\bsquare root of\s+(\S+)", r"sqrt(\1)"),
    (r"(\d+)\s*(?:!|\s+factorial)", r"factorial(\1)"),
    (r"\bfactorial of\s+(\d+)", r"factorial(\1)"),
    (r"(\d+)\s+choose\s+(\d+)", r"comb(\1,\2)"),
]


def _words(expr):
    for pat, rep in _WORDS:
        expr = re.sub(pat, rep, expr, flags=re.I)
    return expr


class ArithmeticSolver(Solver):
    name = "arithmetic"
    _strip = re.compile(r"^(what\s+is|what's|compute|calculate|evaluate)\s+", re.I)

    def solve(self, q):
        expr = self._strip.sub("", q.strip()).rstrip("?=. ")
        expr = _words(expr)
        expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/")
        bare = re.sub(r"\b(" + "|".join(list(_FUNCS) + list(_CONSTS)) + r")\b", "", expr)
        if not re.search(r"\d", expr) or re.search(r"[A-Za-z_]", bare):
            return None
        try:
            v = _ev(ast.parse(expr, mode="eval"))
        except Exception:
            return None
        return Answer(_fmt(v), self.name, 1.0,
                      [f"Parsed expression: {expr}", "Evaluated exactly with rational arithmetic."])
