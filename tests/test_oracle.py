from oracle import Oracle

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
