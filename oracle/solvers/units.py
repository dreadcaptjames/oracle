"""Unit conversion: length, mass, time, volume, speed, data, temperature."""
import re

from ..core import Answer, Solver

# unit -> (dimension, factor to SI base)
U = {}
def _add(dim, factor, *names):
    for n in names: U[n] = (dim, factor)

_add("L", 1, "m", "meter", "meters", "metre", "metres")
_add("L", 1e3, "km", "kilometer", "kilometers", "kilometre", "kilometres")
_add("L", 1e-2, "cm", "centimeter", "centimeters")
_add("L", 1e-3, "mm", "millimeter", "millimeters")
_add("L", 0.0254, "in", "inch", "inches")
_add("L", 0.3048, "ft", "foot", "feet")
_add("L", 0.9144, "yd", "yard", "yards")
_add("L", 1609.344, "mi", "mile", "miles")
_add("L", 1852, "nmi", "nautical mile", "nautical miles")
_add("M", 1, "kg", "kilogram", "kilograms")
_add("M", 1e-3, "g", "gram", "grams")
_add("M", 1e-6, "mg", "milligram", "milligrams")
_add("M", 0.45359237, "lb", "lbs", "pound", "pounds")
_add("M", 0.028349523125, "oz", "ounce", "ounces")
_add("M", 1000, "t", "tonne", "tonnes")
_add("M", 6.35029318, "st", "stone", "stones")
_add("T", 1, "s", "sec", "second", "seconds")
_add("T", 60, "min", "minute", "minutes")
_add("T", 3600, "h", "hr", "hour", "hours")
_add("T", 86400, "day", "days")
_add("T", 604800, "week", "weeks")
_add("T", 31557600, "year", "years")
_add("V", 1e-3, "l", "liter", "liters", "litre", "litres")
_add("V", 1e-6, "ml", "milliliter", "milliliters")
_add("V", 0.003785411784, "gal", "gallon", "gallons")
_add("V", 0.000473176473, "pint", "pints")
_add("V", 0.0002365882365, "cup", "cups")
_add("S", 1, "m/s")
_add("S", 1000 / 3600, "km/h", "kph", "kmh")
_add("S", 1609.344 / 3600, "mph")
_add("S", 1852 / 3600, "knot", "knots")
_add("D", 1, "b", "byte", "bytes")
_add("D", 1e3, "kb", "kilobyte", "kilobytes")
_add("D", 1e6, "mb", "megabyte", "megabytes")
_add("D", 1e9, "gb", "gigabyte", "gigabytes")
_add("D", 1e12, "tb", "terabyte", "terabytes")
_add("D", 1024 ** 3, "gib", "gibibyte", "gibibytes")

TEMP = {"c": "C", "celsius": "C", "f": "F", "fahrenheit": "F", "k": "K", "kelvin": "K"}


def _to_k(v, u): return {"C": v + 273.15, "F": (v - 32) * 5 / 9 + 273.15, "K": v}[u]
def _from_k(k, u): return {"C": k - 273.15, "F": (k - 273.15) * 9 / 5 + 32, "K": k}[u]


class UnitSolver(Solver):
    name = "unit-conversion"
    _re = re.compile(r"(?:convert\s+|how many\s+(?P<q>.+?)\s+(?:are\s+)?in\s+)?(?P<v>-?\d+(?:\.\d+)?)\s*"
                     r"°?\s*(?P<a>[a-z/ ]+?)\s+(?:to|in|into|=|as)\s+°?(?P<b>[a-z/ ]+?)\??$", re.I)

    def solve(self, q):
        s = q.strip().rstrip("?.").lower()
        m = re.match(r"how many\s+(.+?)\s+(?:are\s+)?in\s+(-?\d+(?:\.\d+)?)\s*(?:an?\s+)?(.+)$", s) or \
            re.match(r"how many\s+(.+?)\s+(?:are\s+)?in\s+(?:an?|one)\s+()(.+)$", s)
        if m:
            b, v, a = m[1], m[2] or "1", m[3]
        else:
            m = re.match(r"(?:convert\s+|what is\s+)?(-?\d+(?:\.\d+)?)\s*°?\s*(.+?)\s+(?:to|in|into|as)\s+°?(.+)$", s)
            if not m:
                return None
            v, a, b = m[1], m[2], m[3]
        a, b, v = a.strip(), b.strip(), float(v)
        a = re.sub(r"^degrees?\s+", "", a); b = re.sub(r"^degrees?\s+", "", b)
        if a in TEMP and b in TEMP:
            r = _from_k(_to_k(v, TEMP[a]), TEMP[b])
            return Answer(f"{v:g} °{TEMP[a]} = {r:.6g} °{TEMP[b]}", self.name, 1.0, ["Converted via kelvin."])
        if a not in U or b not in U:
            return None
        (da, fa), (db, fb) = U[a], U[b]
        if da != db:
            return Answer(f"Cannot convert {a} to {b}: different dimensions.", self.name, 1.0, [])
        r = v * fa / fb
        return Answer(f"{v:g} {a} = {r:.10g} {b}", self.name, 1.0, [f"1 {a} = {fa / fb:.10g} {b}"])
