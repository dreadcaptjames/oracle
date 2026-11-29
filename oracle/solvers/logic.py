"""Propositional logic: tautology, satisfiability, equivalence, entailment.

Syntax: and/&, or/|, not/~, implies/->, iff/<->, variables are identifiers.
"""
import itertools
import re

from ..core import Answer, Solver

_TOK = re.compile(r"\s*(<->|->|\(|\)|&|\||~|!|[A-Za-z_]\w*)")
_KW = {"and": "&", "or": "|", "not": "~", "implies": "->", "iff": "<->", "xor": "^"}


def tokenize(s):
    s = s.replace("∧", "&").replace("∨", "|").replace("¬", "~").replace("→", "->").replace("↔", "<->")
    out, i = [], 0
    while i < len(s):
        m = _TOK.match(s, i)
        if not m:
            if s[i].isspace():
                i += 1; continue
            raise ValueError(f"bad token at {s[i:]}")
        t = m.group(1); out.append(_KW.get(t.lower(), t)); i = m.end()
    return out


class Parser:
    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def eat(self, x=None):
        t = self.peek()
        if x and t != x:
            raise ValueError(f"expected {x}")
        self.i += 1; return t

    def parse(self):
        e = self.iff()
        if self.peek() is not None:
            raise ValueError("trailing tokens")
        return e

    def iff(self):
        l = self.imp()
        while self.peek() == "<->":
            self.eat(); l = ("iff", l, self.imp())
        return l

    def imp(self):
        l = self.or_()
        if self.peek() == "->":
            self.eat(); return ("imp", l, self.imp())
        return l

    def or_(self):
        l = self.and_()
        while self.peek() == "|":
            self.eat(); l = ("or", l, self.and_())
        return l

    def and_(self):
        l = self.not_()
        while self.peek() == "&":
            self.eat(); l = ("and", l, self.not_())
        return l

    def not_(self):
        if self.peek() in ("~", "!"):
            self.eat(); return ("not", self.not_())
        if self.peek() == "(":
            self.eat(); e = self.iff(); self.eat(")"); return e
        t = self.eat()
        if t is None or not re.match(r"[A-Za-z_]", t):
            raise ValueError("expected variable")
        return ("var", t)


def ev(e, env):
    k = e[0]
    if k == "var": return env[e[1]]
    if k == "not": return not ev(e[1], env)
    a, b = ev(e[1], env), ev(e[2], env)
    return {"and": a and b, "or": a or b, "imp": (not a) or b, "iff": a == b}[k]


def vars_of(e, acc=None):
    acc = set() if acc is None else acc
    if e[0] == "var": acc.add(e[1])
    else:
        for c in e[1:]: vars_of(c, acc)
    return acc


def parse(s):
    return Parser(tokenize(s)).parse()


def models(formulas):
    vs = sorted(set().union(*[vars_of(f) for f in formulas]))
    if len(vs) > 20:
        raise ValueError("too many variables")
    for bits in itertools.product([False, True], repeat=len(vs)):
        env = dict(zip(vs, bits))
        yield env, [ev(f, env) for f in formulas]


class LogicSolver(Solver):
    name = "propositional-logic"

    def solve(self, q):
        s = q.strip().rstrip("?.")
        m = re.match(r"(?:is\s+)?(.+?)\s+(?:a\s+)?(tautology|valid|satisfiable|contradiction)$", s, re.I) \
            or re.match(r"(?:is\s+)?(tautology|valid|satisfiable|contradiction)\s*:?\s*(.+)$", s, re.I)
        try:
            if m:
                g = m.groups(); kind, f = (g[1], g[0]) if g[1].lower() in ("tautology", "valid", "satisfiable", "contradiction") else (g[0], g[1])
                kind = kind.lower(); e = parse(f)
                rows = list(models([e]))
                true = [env for env, (v,) in rows if v]
                steps = [f"Truth table over {len(rows)} assignments; true in {len(true)}."]
                if kind in ("tautology", "valid"):
                    ok = len(true) == len(rows)
                    if not ok:
                        steps.append(f"Counterexample: {next(env for env, (v,) in rows if not v)}")
                elif kind == "satisfiable":
                    ok = bool(true)
                    if ok: steps.append(f"Model: {true[0]}")
                else:
                    ok = not true
                return Answer("Yes." if ok else "No.", self.name, 1.0, steps)
            m = re.match(r"(?:does\s+)?(.+?)\s+(?:entail|entails|imply|implies that|therefore|\|=)\s+(.+)$", s, re.I)
            if m and ("," in m.group(1) or ";" in m.group(1) or re.search(r"->|&|\||~", m.group(1))):
                prem = [parse(p) for p in re.split(r"[;,]", m.group(1)) if p.strip()]
                concl = parse(m.group(2))
                for env, vals in models(prem + [concl]):
                    if all(vals[:-1]) and not vals[-1]:
                        return Answer("No - the conclusion does not follow.", self.name, 1.0,
                                      [f"Counter-model where premises hold but conclusion fails: {env}"])
                return Answer("Yes - the conclusion follows necessarily.", self.name, 1.0,
                              ["Every assignment satisfying all premises satisfies the conclusion."])
            m = re.match(r"(?:is\s+)?(.+?)\s+equivalent to\s+(.+)$", s, re.I)
            if m:
                a, b = parse(m.group(1)), parse(m.group(2))
                for env, (x, y) in models([a, b]):
                    if x != y:
                        return Answer("No.", self.name, 1.0, [f"They differ at {env}"])
                return Answer("Yes.", self.name, 1.0, ["Identical truth tables."])
        except Exception:
            return None
        return None
