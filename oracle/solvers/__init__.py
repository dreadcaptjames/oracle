from .arithmetic import ArithmeticSolver
from .numbertheory import NumberTheorySolver
from .algebra import AlgebraSolver
from .logic import LogicSolver
from .syllogism import SyllogismSolver
from .constraints import ConstraintSolver
from .units import UnitSolver


def default_solvers():
    return [ArithmeticSolver(), NumberTheorySolver(), AlgebraSolver(),
            LogicSolver(), SyllogismSolver(), ConstraintSolver(), UnitSolver()]


import re as _re

_REFUSAL = _re.compile(r"\b(i\s*(can(?:no|')?t|cannot|won'?t|will not|am (?:not able|unable)|'m (?:not able|unable)|apologi[sz]e)"
                       r"|as an ai|inappropriate|not appropriate|against (?:my|the) (?:guidelines|policy|policies)"
                       r"|(?:violates?|explicit|sexual) content polic|i'?m sorry)\b", _re.I)


def refused(text) -> bool:
    """True when a language model wrote a refusal where a picture/video prompt should be: the caller then uses the
    user's own words, since the local painting models decide for themselves what they can draw."""
    return isinstance(text, str) and bool(_REFUSAL.search(text))
