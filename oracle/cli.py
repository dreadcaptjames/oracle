"""ORACLE command line.
    oracle "question"      answer with reasoning
    oracle -s "question"   silent: answer only
    oracle                 interactive session (:why :silent :history :help :quit)
    oracle serve           open the browser interface
"""
import argparse
import os
import sys

from .core import Oracle
from .pretty import kind, pretty

_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
def c(code, s): return f"\033[{code}m{s}\033[0m" if _COLOR else s
GOLD, VIOLET, DIM, GREEN, AMBER, RED = "38;5;221", "38;5;141", "2", "38;5;114", "38;5;215", "38;5;203"
BADGE = {"proven": (GREEN, "PROVEN"), "probable": (GREEN, "DEDUCED"),
         "likely": (AMBER, "LIKELY"), "unknown": (RED, "UNKNOWN")}


def bar(conf, width=12):
    n = round(conf * width)
    return "█" * n + "░" * (width - n)


def show(a, silent=False, reasoning=True):
    if silent:
        print(pretty(a.answer)); return
    col, label = BADGE[kind(a)]
    print(f"\n  {c(GOLD, '◉')} {c('1;' + GOLD, pretty(a.answer))}")
    print(f"    {c(col, label)} {c(col, bar(a.confidence))} {c(DIM, f'{a.confidence:.0%} · {a.solver}')}")
    if reasoning and a.reasoning:
        for r in a.reasoning:
            for line in str(r).strip().splitlines():
                print(c(DIM, f"    │ {pretty(line)}"))
    print()


BANNER = r"""
        ·  ✧  ·    O R A C L E    ·  ✧  ·
     ask, and the engines shall reason
"""
HELP = """  :why       reasoning for the last answer
  :silent    toggle answer-only mode
  :brief     toggle showing reasoning automatically
  :history   list questions this session
  :quit      leave"""


def repl(o, silent):
    try:
        import readline  # noqa: F401  (arrow-key history)
    except ImportError:
        pass
    if not silent:
        print(c(VIOLET, BANNER)); print(c(DIM, "  type :help for commands\n"))
    last, hist, brief = None, [], True
    tty = sys.stdin.isatty()
    while True:
        try:
            line = input(c(VIOLET, "✧ ") if tty else "")
        except (EOFError, KeyboardInterrupt):
            print(); return 0
        q = line.strip()
        if not q:
            continue
        if q in (":quit", ":q", "quit", "exit"):
            return 0
        if q == ":help":
            print(HELP); continue
        if q == ":silent":
            silent = not silent; print(c(DIM, f"  silent {'on' if silent else 'off'}")); continue
        if q == ":brief":
            brief = not brief; print(c(DIM, f"  reasoning {'shown' if brief else 'hidden (use :why)'}")); continue
        if q == ":history":
            for i, h in enumerate(hist, 1): print(c(DIM, f"  {i:>3}  {h}"))
            continue
        if q == ":why":
            if last: show(last, reasoning=True)
            continue
        hist.append(q)
        if tty and not silent:
            print(c(DIM, "  … consulting the engines"), end="\r", flush=True)
        last = o.ask(q)
        if tty and not silent:
            print(" " * 40, end="\r")
        show(last, silent, reasoning=brief)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["serve"]:
        from .server import main as serve
        return serve(argv[1:])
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
    return repl(o, a.silent)


if __name__ == "__main__":
    sys.exit(main())
