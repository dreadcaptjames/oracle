"""Turn machine math notation into readable Unicode."""
import re

_SUP = str.maketrans("0123456789-+()n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺⁽⁾ⁿ")


def pretty(s: str) -> str:
    s = re.sub(r"\*\*(?:\((-?\d+|n)\)|(\d+|n))", lambda m: (m.group(1) or m.group(2)).translate(_SUP), s)
    s = re.sub(r"sqrt\(([^()]+)\)", r"√(\1)", s)
    s = re.sub(r"√\((\w+)\)", r"√\1", s)
    s = s.replace("**", "^").replace("*", "·")
    s = re.sub(r"\boo\b", "∞", s)
    s = re.sub(r"\bpi\b", "π", s)
    return s


def kind(answer) -> str:
    if getattr(answer, "meta", None) and answer.meta.get("kind"):
        return answer.meta["kind"]
    if answer.solver == "none":
        return "unknown"
    if answer.solver.startswith("local-llm"):
        return "likely"
    return "proven" if answer.confidence >= 0.95 else "probable"
