from oracle import Oracle

import os
os.environ["ORACLE_NO_AUTO_SETUP"] = "1"  # tests never download anything
os.environ["ORACLE_NO_WEB"] = "1"  # ... or search the web (test_search.py uses local stand-ins)

O = Oracle(use_llm=False)
ask = lambda q: O.ask(q).answer

def test_arith(): assert ask("What is 2^10 + 3*4?") == "1036"
def test_frac(): assert ask("1/3 + 1/6").startswith("1/2")
def test_prime(): assert ask("Is 1000003 prime?").startswith("Yes")
def test_factor(): assert ask("factor 360") == "360 = 2^3 × 3^2 × 5"
def test_gcd(): assert ask("gcd of 48 and 180") == "12"
def test_solve(): assert set(ask("solve x^2 - 5x + 6 = 0").replace("x = ", "").split("; ")) == {"2", "3"}
def test_system(): assert ask("solve x + y = 10, x - y = 2") == "x = 6, y = 4"
def test_deriv(): assert "2*x*cos(x**2)" in ask("derivative of sin(x^2)")
def test_integral(): assert "= 1/3" in ask("integrate x^2 from 0 to 1")
def test_limit(): assert ask("limit of sin(x)/x as x -> 0") == "1"
def test_taut(): assert ask("Is (p -> q) | (q -> p) a tautology?") == "Yes."
def test_entail(): assert ask("p -> q, p entails q").startswith("Yes")
def test_fallacy(): assert ask("p -> q, q entails p").startswith("No")
def test_syllogism(): assert ask("All men are mortal. Socrates is a man. Is Socrates mortal?") == "Yes."
def test_tollens(): assert ask("All birds are animals. Rex is not an animal. Is Rex a bird?") == "No."
def test_csp(): assert ask("find x, y between 1 and 20 such that x + y = 15 and x * y = 56") == "x=7, y=8; x=8, y=7"
def test_percent(): assert ask("what is 15% of 200") == "30"
def test_words(): assert ask("what is 7 times 6") == "42"
def test_power_words(): assert ask("what is 2 to the power of 8") == "256"
def test_factorial(): assert ask("5 factorial") == "120"
def test_choose(): assert ask("10 choose 3") == "120"
def test_units(): assert ask("how many feet in a mile") == "1 mile = 5280 feet"
def test_temp(): assert ask("100 C to F") == "100 °C = 212 °F"
def test_unknown_individual(): assert ask("All dogs are animals. Is Rex a dog?").startswith("Cannot")
def test_csp_caret(): assert ask("find a, b, c between 1 and 5 such that a^2 + b^2 == c^2 and a < b") == "a=3, b=4, c=5"


def test_streaming_hooks():
    from oracle.core import Answer
    class FakeLLM:
        model = "fake"
        def available(self): return True
        def solve(self, q, hint=None, on_token=None, on_status=None, **kw):
            on_status("thinking"); [on_token(t) for t in ("Par", "is")]
            return Answer("Paris", "local-llm:fake", 0.8, [])
    o = Oracle(use_llm=False); o.llm = FakeLLM()
    toks, notes = [], []
    a = o.ask("capital of France?", on_token=toks.append, on_status=notes.append)
    assert a.answer == "Paris" and "".join(toks) == "Paris" and "thinking" in notes
    # exact engines answer without consulting the model
    toks.clear(); assert o.ask("2+2", on_token=toks.append, force="exact").answer == "4" and not toks
