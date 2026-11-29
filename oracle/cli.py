"""ORACLE command line.
    oracle "question"      answer with reasoning
    oracle -s "question"   silent: answer only
    oracle                 interactive session (:why :silent :history :help :quit)
    oracle setup           fetch everything ORACLE needs, now
    oracle app             open the desktop window
    oracle serve           open the interface in a browser instead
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


def ask_live(o, q, silent, live):
    """Ask, streaming model thoughts to the terminal as they arrive."""
    if not live:
        return o.ask(q, on_status=lambda m: print(f"  ✧ {m}", file=sys.stderr) if not silent else None)
    state = {"col": 0, "streamed": False}

    def status(m):
        if state["col"]:
            print(); state["col"] = 0
        # download progress overwrites itself on one line
        if "%" in m:
            print("\r\033[K" + c(VIOLET, f"  ✧ {m}"), end="", flush=True); state["bar"] = True; return
        if state.get("bar"):
            print(); state["bar"] = False
        print(c(VIOLET, f"  ✧ {m}…"), flush=True)

    def token(t):
        if not state["streamed"]:
            state["streamed"] = True
            print(c(DIM, "    │ "), end="")
        for ch in t:
            if ch == "\n":
                print("\n" + c(DIM, "    │ "), end=""); state["col"] = 0
            else:
                print(c(DIM, ch), end=""); state["col"] += 1
        sys.stdout.flush()

    a = o.ask(q, on_token=token, on_status=status)
    if state["col"] or state.get("bar"):
        print()
    a._streamed = state["streamed"]
    return a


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
        last = ask_live(o, q, silent and True, live=tty and not silent)
        show(last, silent, reasoning=brief and not getattr(last, "_streamed", False))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["setup"]:
        from .setup import main as setup_main
        return setup_main(argv[1:])
    if argv[:1] == ["app"]:
        from .app import main as app
        return app(argv[1:])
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
        live = sys.stdout.isatty() and not a.silent
        ans = ask_live(o, " ".join(a.question), a.silent, live)
        show(ans, a.silent, reasoning=not getattr(ans, "_streamed", False)); return 0
    from .setup import install_exit_handlers
    install_exit_handlers()
    return repl(o, a.silent)


if __name__ == "__main__":
    sys.exit(main())
