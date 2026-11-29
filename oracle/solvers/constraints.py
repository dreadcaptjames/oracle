"""Finite-domain constraint satisfaction by backtracking search.

e.g. "Find integers x, y between 1 and 20 such that x + y == 15 and x * y == 56"
"""
import ast
import itertools
import re

from ..core import Answer, Solver

_ALLOWED = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.Not, ast.UnaryOp, ast.USub,
            ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
            ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
            ast.Name, ast.Load, ast.Constant)


def _compile(cond, names):
    cond = cond.replace("^", "**").replace("≠", "!=").replace("≤", "<=").replace("≥", ">=")
    cond = re.sub(r"(?<![<>=!])=(?!=)", "==", cond)
    cond = re.sub(r"\band\b", " and ", cond)
    tree = ast.parse(cond, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ValueError("disallowed syntax")
        if isinstance(node, ast.Name) and node.id not in names:
            raise ValueError(f"unknown name {node.id}")
    return compile(tree, "<constraint>", "eval")


class ConstraintSolver(Solver):
    name = "constraint-search"
    LIMIT = 5_000_000

    def solve(self, q):
        m = re.search(r"(?:find|which)\s+(?:all\s+)?(?:integers?|numbers?|digits?)?\s*([a-z](?:\s*,\s*[a-z])*)\s+"
                      r"(?:between|from|in)\s+(-?\d+)\s+(?:and|to|\.\.)\s+(-?\d+)\s+(?:such that|where|with)\s+(.+?)\??$",
                      q.strip(), re.I)
        if not m:
            return None
        names = [v.strip() for v in m[1].split(",")]
        lo, hi = int(m[2]), int(m[3])
        conds = [c for c in re.split(r"\s*(?:,|;|\band\b)\s*", m[4]) if c.strip()]
        try:
            codes = [(_compile(c, set(names)), {n for n in names if re.search(rf"\b{n}\b", c)}) for c in conds]
        except Exception:
            return None
        if (hi - lo + 1) ** len(names) > self.LIMIT * 100:
            return None
        sols, nodes = [], 0
        dom = range(lo, hi + 1)

        def bt(i, env):
            nonlocal nodes
            if nodes > self.LIMIT:
                return
            for code, vs in codes:  # prune: check constraints whose vars are all bound
                if vs <= env.keys():
                    try:
                        if not eval(code, {"__builtins__": {}}, env):
                            return
                    except ZeroDivisionError:
                        return
            if i == len(names):
                sols.append(dict(env)); return
            for v in dom:
                nodes += 1
                env[names[i]] = v; bt(i + 1, env); del env[names[i]]

        bt(0, {})
        steps = [f"Variables {names} over [{lo}, {hi}]", f"Constraints: {conds}",
                 f"Backtracking with forward pruning explored {nodes} nodes."]
        if not sols:
            return Answer("No solution exists in that domain.", self.name, 1.0 if nodes <= self.LIMIT else 0.6, steps)
        shown = sols[:20]
        txt = "; ".join(", ".join(f"{k}={v}" for k, v in s.items()) for s in shown)
        if len(sols) > 20:
            txt += f"; ... ({len(sols)} solutions total)"
        return Answer(txt, self.name, 1.0, steps)
