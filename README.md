# ORACLE

A local, multi-strategy reasoning engine in Python. Every question is routed through a
panel of exact solvers; whichever can *prove* an answer wins. Open-ended questions fall
through to a local LLM (via [Ollama](https://ollama.com)) using chain-of-thought with
self-consistency voting. Everything runs on your own machine.

## Install
```bash
pip install -e .            # installs sympy + the `oracle` command
# optional, for open-ended questions:
ollama pull llama3.1
```

## Desktop app
```bash
pip install -e ".[app]"   # adds pywebview
oracle app                # opens ORACLE in its own window
```
### Double-clickable app (no terminal)
Download **ORACLE-macOS.zip** or **ORACLE-Windows.zip** from the repository's
[Releases](../../releases) page (or the latest *Desktop apps* run under Actions), unzip, and open:

- **macOS:** drag `ORACLE.app` to Applications. The app is unsigned, so the first time
  right-click it → **Open** → **Open**.
- **Windows:** open the `ORACLE` folder and run `ORACLE.exe`. If SmartScreen warns,
  choose **More info → Run anyway**.

To build it yourself: `pip install ".[app]" pyinstaller && pyinstaller packaging/oracle.spec`
(the result is in `dist/`). Ollama, if installed, is used automatically.

Prefer a browser tab? `oracle serve` opens the same interface at http://127.0.0.1:7777.
A dark, starlit interface: one question box, answers marked **PROVEN** (exact solver) or
**LIKELY** (local model), a confidence bar, folding step-by-step reasoning, readable math
(x², √π, ∞), the model's reasoning streamed live as it thinks, live hints showing which engine will handle your question, and saved history.
It only listens on your own machine and needs no extra packages.

![ORACLE](docs/answers.png)

## Terminal
In interactive mode (`oracle` with no question), use `:why`, `:silent`, `:brief`,
`:history`, `:help`, `:quit`. Set `NO_COLOR=1` to turn off colors.

## Use
```bash
oracle "solve x^2 - 5x + 6 = 0"
oracle -s "Is 1000003 prime?"          # silent mode: answer only
oracle --no-llm "p -> q, p entails q"  # symbolic solvers only
oracle -m qwen2.5 -n 5 "Why is the sky blue?"
oracle                                  # interactive
```
Environment: `ORACLE_MODEL`, `OLLAMA_HOST`.

## Reasoning engines
| Engine | Method | Examples |
|---|---|---|
| arithmetic | safe AST evaluation, exact rationals, plain-English operators | `What is 2^10 + 1/3?`, `15% of 200`, `7 times 6`, `10 choose 3`, `5 factorial` |
| number-theory | Miller-Rabin, Pollard's rho, Euclid | `factor 360`, `gcd of 48 and 180`, `100th fibonacci` |
| symbolic-algebra | SymPy | `solve x + y = 10, x - y = 2`, `derivative of sin(x^2)`, `integrate x^2 from 0 to 1`, `limit of sin(x)/x as x -> 0`, `factor x^2-1` |
| propositional-logic | full truth-table model checking | `Is (p -> q) \| (q -> p) a tautology?`, `p -> q, q entails p` |
| categorical-deduction | forward chaining, transitivity, modus tollens | `All men are mortal. Socrates is a man. Is Socrates mortal?` |
| unit-conversion | length, mass, time, volume, speed, data, temperature | `convert 5 km to miles`, `how many feet in a mile`, `100 F to C` |
| constraint-search | backtracking CSP with pruning | `find x, y between 1 and 20 such that x + y = 15 and x * y = 56` |
| local-llm | CoT + self-consistency majority vote | anything else |

Each answer reports its solver, confidence, and reasoning trace.

## Honest limits
Exact solvers are certain within their domain. LLM answers are only as good as the local
model you run and can be wrong; ORACLE reports its agreement-based confidence rather than
claiming omniscience. Without Ollama, it says so instead of guessing.

## Tests
```bash
pytest -q
```
