"""Number theory: primality, factorization, gcd/lcm, Fibonacci."""
import math
import random
import re

from ..core import Answer, Solver


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2; s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):  # deterministic < 3.3e24
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _rho(n):
    if n % 2 == 0:
        return 2
    while True:
        c = random.randrange(1, n); f = lambda x: (x * x + c) % n
        x = y = random.randrange(2, n); d = 1
        while d == 1:
            x = f(x); y = f(f(y)); d = math.gcd(abs(x - y), n)
        if d != n:
            return d


def factorize(n: int) -> dict:
    out = {}
    def rec(m):
        if m == 1:
            return
        if is_prime(m):
            out[m] = out.get(m, 0) + 1; return
        d = _rho(m); rec(d); rec(m // d)
    rec(n)
    return dict(sorted(out.items()))


def fib(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


class NumberTheorySolver(Solver):
    name = "number-theory"

    def solve(self, q):
        s = q.lower().replace(",", "")
        nums = [int(x) for x in re.findall(r"-?\d+", s)]
        if not nums:
            return None
        if "prime" in s and ("is" in s or "?" in s) and "factor" not in s:
            n = nums[0]; p = is_prime(n)
            steps = ["Trial division by small primes, then deterministic Miller-Rabin."]
            if not p and n > 1:
                f = factorize(n); steps.append(f"Factorization: {self._ff(f)}")
            return Answer(f"{'Yes' if p else 'No'}, {n} is {'' if p else 'not '}prime.",
                          self.name, 1.0, steps)
        if re.search(r"\bfactor(?:i[sz]e)?\b|prime factors|factori[sz]ation", s):
            n = nums[0]
            if n < 2:
                return None
            f = factorize(n)
            return Answer(f"{n} = {self._ff(f)}", self.name, 1.0,
                          ["Pollard's rho with Miller-Rabin primality checks."])
        if re.search(r"\bgcd\b|greatest common", s) and len(nums) >= 2:
            return Answer(str(math.gcd(*nums)), self.name, 1.0, ["Euclid's algorithm."])
        if re.search(r"\blcm\b|least common multiple", s) and len(nums) >= 2:
            return Answer(str(math.lcm(*nums)), self.name, 1.0, ["lcm = |ab|/gcd(a,b)."])
        if "fibonacci" in s and nums[0] <= 100000:
            return Answer(str(fib(nums[0])), self.name, 1.0, ["Iterative recurrence F(n)=F(n-1)+F(n-2), F(0)=0."])
        return None

    @staticmethod
    def _ff(f):
        return " × ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in f.items())
