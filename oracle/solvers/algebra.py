"""Symbolic mathematics via SymPy: solve, differentiate, integrate, limits, simplify."""
import re

from ..core import Answer, Solver

try:
    import sympy as sp
    from sympy.parsing.sympy_parser import (parse_expr, standard_transformations,
                                            implicit_multiplication_application,
                                            convert_xor)
    _T = standard_transformations + (implicit_multiplication_application, convert_xor)
except ImportError:  # pragma: no cover
    sp = None


def _p(s):
    return parse_expr(s.strip().rstrip("?."), transformations=_T)


def _var(expr, hint=None):
    if hint:
        return sp.Symbol(hint)
    fs = sorted(expr.free_symbols, key=lambda x: x.name)
    return sp.Symbol("x") if sp.Symbol("x") in fs or not fs else fs[0]


class AlgebraSolver(Solver):
    name = "symbolic-algebra"

    def solve(self, q):
        if sp is None:
            return None
        s = q.strip()
        if re.search(r"such that|between|\bentails?\b|tautology|\b(all|every|no)\b", s, re.I):
            return None
        try:
            m = re.search(r"(?:derivative|differentiate|d/d(\w))\s*(?:of)?\s*(.+?)(?:\s+with respect to\s+(\w+))?\??$", s, re.I)
            if m:
                e = _p(m.group(2)); v = _var(e, m.group(3) or m.group(1))
                r = sp.simplify(sp.diff(e, v))
                return Answer(f"d/d{v} [{e}] = {r}", self.name, 1.0, ["Symbolic differentiation (chain/product rules)."])
            m = re.search(r"integra(?:te|l)\s*(?:of)?\s*(.+?)(?:\s+from\s+(\S+)\s+to\s+(\S+))?(?:\s+d(\w))?\??$", s, re.I)
            if m:
                e = _p(m.group(1)); v = _var(e, m.group(4))
                if m.group(2):
                    r = sp.integrate(e, (v, _p(m.group(2)), _p(m.group(3))))
                    return Answer(f"∫ {e} d{v} from {m.group(2)} to {m.group(3)} = {sp.simplify(r)} (≈ {sp.N(r, 12)})",
                                  self.name, 1.0, ["Definite integration via antiderivative / Risch algorithm."])
                r = sp.integrate(e, v)
                return Answer(f"∫ {e} d{v} = {r} + C", self.name, 1.0, ["Symbolic antiderivative."])
            m = re.search(r"limit\s*(?:of)?\s*(.+?)\s+as\s+(\w+)\s*(?:->|→|approaches|goes to)\s*(\S+?)\??$", s, re.I)
            if m:
                v = sp.Symbol(m.group(2)); pt = m.group(3).replace("infinity", "oo").replace("inf", "oo")
                r = sp.limit(_p(m.group(1)), v, _p(pt))
                return Answer(f"{r}", self.name, 1.0, ["Symbolic limit (Gruntz algorithm)."])
            m = re.match(r"(simplify|factor|expand)\s+(.+)$", s, re.I)
            if m:
                fn = {"simplify": sp.simplify, "factor": sp.factor, "expand": sp.expand}[m.group(1).lower()]
                return Answer(str(fn(_p(m.group(2)))), self.name, 1.0, [f"sympy.{m.group(1).lower()}"])
            if "=" in s:
                body = re.sub(r"^(solve|find\s+\w+(?:\s+if)?|what\s+is\s+\w+\s+if)\s*:?\s*", "", s, flags=re.I)
                body = re.sub(r"\s+for\s+\w+\??$", "", body).rstrip("?.")
                parts = [p for p in re.split(r"\s*(?:,|;|\band\b)\s*", body) if "=" in p]
                eqs = []
                for p in parts:
                    l, r = p.split("=", 1)
                    eqs.append(sp.Eq(_p(l), _p(r)))
                syms = sorted(set().union(*[e.free_symbols for e in eqs]), key=lambda x: x.name)
                if not syms or any(len(x.name) > 1 for x in syms):
                    return None
                sol = sp.solve(eqs, syms, dict=True)
                if not sol:
                    return Answer("No solution.", self.name, 0.95, ["sympy.solve found the system inconsistent."])
                txt = "; ".join(", ".join(f"{k} = {v}" for k, v in d.items()) for d in sol)
                return Answer(txt, self.name, 1.0, ["Equations: " + "; ".join(f"{e.lhs} = {e.rhs}" for e in eqs), "Solved symbolically."])
        except Exception:
            return None
        return None
