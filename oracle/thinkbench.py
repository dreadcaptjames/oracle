"""Compare the two ways the language model can think, on questions with known answers.

  prompt  ORACLE asks for <think>...</think> in the reply (the default)
  native  the model's own built-in thinking (ORACLE_THINKING=native)

Run with Ollama running:  python -m oracle.thinkbench [--model qwen3.5:9b] [--runs 1]
It prints a table and writes thinkbench-<model>.md in the current folder.
"""
from __future__ import annotations

import argparse
import os
import re
import time

QUESTIONS = [  # (question, accepted answers as regexes, matched against the FINAL ANSWER line or the reply)
    ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
     [r"\$?0?\.05\b", r"\b5 ?(cents|¢)"]),
    ("If it takes 5 machines 5 minutes to make 5 widgets, how many minutes would it take 100 machines to make "
     "100 widgets?", [r"\b5\b"]),
    ("What is 17 * 23 + 144 / 12?", [r"\b403\b"]),
    ("How many times does the letter r appear in the word 'strawberry'?", [r"\b3\b|\bthree\b"]),
    ("Alice is older than Bob. Bob is older than Carol. Is Carol older than Alice? Answer yes or no.", [r"\bno\b"]),
    ("A lily pad patch doubles in size every day and covers the whole lake on day 48. On which day did it cover "
     "half the lake?", [r"\b47\b"]),
    ("What is the next number in the sequence 2, 6, 12, 20, 30, ?", [r"\b42\b"]),
    ("I have 3 apples. I eat 2 pears. How many apples do I have?", [r"\b3\b|\bthree\b"]),
    ("Which is larger: 9.11 or 9.9?", [r"9\.9\b(?!\d)"]),
    ("A train leaves at 14:45 and the journey takes 2 hours 35 minutes. What time does it arrive (24-hour)?",
     [r"17[:.]20"]),
    ("If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Answer yes or no.",
     [r"\byes\b"]),
    ("How many prime numbers are there between 1 and 30?", [r"\b10\b|\bten\b"]),
    ("A shirt costs $40 after a 20% discount. What was the original price?", [r"\$?50\b"]),
    ("What is the capital of Australia?", [r"canberra"]),
    ("Sally has 3 brothers. Each of her brothers has 2 sisters. How many sisters does Sally have?",
     [r"\b1\b|\bone\b"]),
    ("Solve for x: 3x - 7 = 2x + 5.", [r"\b12\b"]),
]


def _final(txt: str) -> str:
    m = re.findall(r"FINAL ANSWER:\s*(.+)", txt)
    return m[-1].strip() if m else txt.strip()[-300:]


def run(model: str | None, runs: int = 1) -> str:
    from .solvers.llm import LocalLLMSolver, CHAT_SYSTEM
    llm = LocalLLMSolver(model=model)
    if not llm.available():
        raise SystemExit("Ollama is not running: start ORACLE (or `ollama serve`) first.")
    model = llm.model
    res = {"prompt": [], "native": []}
    saved = os.environ.get("ORACLE_THINKING")
    try:
        for r in range(runs):
            for qi, (q, ok) in enumerate(QUESTIONS):
                for mode in ("prompt", "native"):
                    os.environ["ORACLE_THINKING"] = mode
                    t = time.time()
                    try:
                        txt = llm.chat([{"role": "user", "content": q}], system=CHAT_SYSTEM, temperature=0.2)
                        err = ""
                    except Exception as e:  # noqa: BLE001
                        txt, err = "", str(e)[:120]
                    dt = time.time() - t
                    think, reply, final = llm.split_reply(txt)
                    hit = any(re.search(p, _final(txt), re.I) for p in ok)
                    res[mode].append({"q": qi, "ok": hit, "s": dt, "think": len(think), "reply": len(reply),
                                      "answer": final[:80], "err": err})
                    print(f"[{r + 1}/{runs}] Q{qi + 1:>2} {mode:<6} {'✓' if hit else '✗'} {dt:6.1f}s  {final[:60]!r}"
                          + (f"  ERROR {err}" if err else ""), flush=True)
    finally:
        if saved is None:
            os.environ.pop("ORACLE_THINKING", None)
        else:
            os.environ["ORACLE_THINKING"] = saved

    def summ(rows):
        n = len(rows) or 1
        return (sum(x["ok"] for x in rows), len(rows), sum(x["s"] for x in rows) / n,
                sum(x["think"] for x in rows) / n)
    lines = [f"# Thinking comparison: {model}", "", f"{len(QUESTIONS)} questions × {runs} run(s).", "",
             "| Mode | Correct | Avg time | Avg thinking (chars) |", "|---|---|---|---|"]
    for mode in ("prompt", "native"):
        c, n, s, th = summ(res[mode])
        lines.append(f"| {mode} | {c}/{n} | {s:.1f} s | {th:.0f} |")
    lines += ["", "| # | Question | prompt | native |", "|---|---|---|---|"]
    for qi, (q, _) in enumerate(QUESTIONS):
        cell = lambda m: " ".join(("✓" if x["ok"] else "✗") + f" {x['s']:.0f}s" for x in res[m] if x["q"] == qi)
        lines.append(f"| {qi + 1} | {q[:60]} | {cell('prompt')} | {cell('native')} |")
    out = "\n".join(lines) + "\n"
    safe = re.sub(r"[^\w.-]", "_", model)
    fn = f"thinkbench-{safe}.md"
    open(fn, "w", encoding="utf-8").write(out)
    print("\n" + out + f"\nSaved to {fn}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", help="model to test (default: ORACLE's main model)")
    ap.add_argument("--runs", type=int, default=1, help="repeat each question this many times")
    a = ap.parse_args(argv)
    run(a.model, max(1, a.runs))


if __name__ == "__main__":
    main()
