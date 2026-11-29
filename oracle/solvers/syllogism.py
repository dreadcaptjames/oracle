"""Categorical deduction by forward chaining.

Understands: "All X are Y", "No X are Y", "Some X are Y", "N is a X", "N is not a X",
and answers "Is N a Y?", "Are all X Y?", "Are any X Y?".
"""
import re

from ..core import Answer, Solver


def _n(w):
    w = w.strip().lower()
    w = re.sub(r"^(a|an|the)\s+", "", w)
    irregular = {"men": "man", "women": "woman", "people": "person", "children": "child",
                 "mice": "mouse", "geese": "goose", "feet": "foot", "teeth": "tooth"}
    if w in irregular: return irregular[w]
    if w.endswith("ies") and len(w) > 4: return w[:-3] + "y"
    if w.endswith("sses"): return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3: return w[:-1]
    return w


class KB:
    def __init__(self):
        self.isa = {}     # class -> set(superclasses)
        self.disj = set()  # frozenset({a,b}) disjoint classes
        self.ind = {}     # individual -> {class: bool}

    def supers(self, c):
        seen, stack = {c}, [c]
        while stack:
            for s in self.isa.get(stack.pop(), ()):
                if s not in seen:
                    seen.add(s); stack.append(s)
        return seen

    def disjoint(self, a, b):
        A, B = self.supers(a), self.supers(b)
        return any(frozenset((x, y)) in self.disj for x in A for y in B)

    def member(self, n, c, trace):
        facts = self.ind.get(n, {})
        for k, v in facts.items():
            if v and c in self.supers(k):
                trace.append(f"{n} is {k}; every {k} is {c} ⇒ {n} is {c}.")
                return True
            if v and self.disjoint(k, c):
                trace.append(f"{n} is {k}; no {k} is {c} ⇒ {n} is not {c}.")
                return False
            if not v and k in self.supers(c):
                trace.append(f"{n} is not {k}; every {c} is {k} ⇒ {n} is not {c} (modus tollens).")
                return False
        return None


class SyllogismSolver(Solver):
    name = "categorical-deduction"

    def solve(self, q):
        sents = [x.strip() for x in re.split(r"(?<=[.?!;])\s+|\n", q) if x.strip()]
        if len(sents) < 2:
            return None
        kb, question = KB(), None
        for s in sents:
            t = s.rstrip(".!;").strip()
            if t.endswith("?"):
                question = t.rstrip("?"); continue
            if m := re.match(r"(?:all|every|each)\s+(.+?)\s+(?:are|is)\s+(.+)$", t, re.I):
                kb.isa.setdefault(_n(m[1]), set()).add(_n(m[2]))
            elif m := re.match(r"no\s+(.+?)\s+(?:are|is)\s+(.+)$", t, re.I):
                kb.disj.add(frozenset((_n(m[1]), _n(m[2]))))
            elif m := re.match(r"(.+?)\s+is\s+not\s+(.+)$", t, re.I):
                kb.ind.setdefault(m[1].lower(), {})[_n(m[2])] = False
            elif m := re.match(r"(.+?)\s+is\s+(.+)$", t, re.I):
                kb.ind.setdefault(m[1].lower(), {})[_n(m[2])] = True
        if not question:
            return None
        trace = []
        if m := re.match(r"(?:is|are)\s+all\s+(.+?)\s+(.+)$", question, re.I) or \
                re.match(r"are\s+(?:all\s+)?(.+?)\s+(?:necessarily\s+)?(.+)$", question, re.I):
            a, b = _n(m[1]), _n(m[2])
            if b in kb.supers(a):
                return Answer("Yes.", self.name, 1.0, [f"Chain: {a} ⊆ ... ⊆ {b} (transitivity)."])
            if kb.disjoint(a, b):
                return Answer("No - they are disjoint.", self.name, 1.0, [f"{a} and {b} share no members."])
            return Answer("Cannot be determined from the premises.", self.name, 0.9, ["No chain of inclusion found."])
        if m := re.match(r"is\s+(.+?)\s+(?:an?\s+|the\s+)?(.+)$", question, re.I):
            n, c = m[1].lower(), _n(m[2])
            if n not in kb.ind:
                if not (kb.isa or kb.disj):
                    return None
                return Answer("Cannot be determined from the premises.", self.name, 0.9,
                              [f"Nothing is stated about {n}."])
            r = kb.member(n, c, trace)
            if r is None:
                return Answer("Cannot be determined from the premises.", self.name, 0.9, ["No deductive path."])
            return Answer("Yes." if r else "No.", self.name, 1.0, trace)
        return None
