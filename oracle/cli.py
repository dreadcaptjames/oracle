"""ORACLE command line. Usage:
    oracle "question"          answer with reasoning
    oracle -s "question"       silent: answer only
    oracle                     interactive session
"""
import argparse
import sys

from .core import Oracle


def show(a, silent):
    if silent:
        print(a.answer); return
    print(f"\n  ◉ {a.answer}")
    print(f"    [{a.solver} · confidence {a.confidence:.0%}]")
    for r in a.reasoning:
        for line in str(r).strip().splitlines():
            print(f"    │ {line}")
    print()


def main(argv=None):
    p = argparse.ArgumentParser(prog="oracle", description="ORACLE - local reasoning engine")
    p.add_argument("question", nargs="*")
    p.add_argument("-s", "--silent", action="store_true", help="print only the answer")
    p.add_argument("--no-llm", action="store_true", help="symbolic solvers only")
    p.add_argument("-m", "--model", help="Ollama model (default $ORACLE_MODEL or llama3.1)")
    p.add_argument("-n", "--samples", type=int, default=3, help="self-consistency samples")
    a = p.parse_args(argv)
    o = Oracle(use_llm=not a.no_llm, llm_model=a.model, samples=a.samples)
    if a.question:
        show(o.ask(" ".join(a.question)), a.silent); return 0
    if not a.silent:
        print("ORACLE awaits. Ask anything (Ctrl-D to leave).")
    def lines():
        if not sys.stdin.isatty():
            yield from sys.stdin
            return
        while True:
            try:
                yield input("? ")
            except (EOFError, KeyboardInterrupt):
                print()
                return

    for line in lines():
        if line.strip().lower() in ("exit", "quit"):
            break
        if line.strip():
            show(o.ask(line), a.silent)
    return 0


if __name__ == "__main__":
    sys.exit(main())
