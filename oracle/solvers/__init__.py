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
