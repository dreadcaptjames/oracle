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
         "likely": (AMBER, "LIKELY"), "unknown": (RED, "UNKNOWN"),
         "tested": (GREEN, "TESTED"), "untested": (AMBER, "UNTESTED"), "failing": (RED, "FAILING TESTS"),
         "draft": (AMBER, "UNCHECKED"), "image": (GREEN, "IMAGE"), "checked": (GREEN, "DESIGN CHECKED"), "issues": (AMBER, "NEEDS REVIEW")}
CODE_KW = set("""def class return if elif else for while in not and or is None True False import from as with try
except finally raise lambda yield pass break continue async await assert function const let var new this public
private static void int float double bool boolean string struct enum impl fn mut match pub use null true false
SELECT FROM WHERE JOIN ON GROUP BY ORDER LIMIT INSERT UPDATE DELETE""".split())


def _hl_line(line):
    import re
    if not _COLOR:
        return line
    out, pos = "", 0
    for m in re.finditer(r"(#.*$|//.*$|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|\b\d+(?:\.\d+)?\b|\b\w+\b)", line):
        out += line[pos:m.start()]; t = m.group(0); pos = m.end()
        if t.startswith(("#", "//")):
            out += c("2;3", t)
        elif t[0] in "'\"":
            out += c(GOLD, t)
        elif t[0].isdigit():
            out += c(GREEN, t)
        elif t in CODE_KW:
            out += c(VIOLET, t)
        else:
            out += t
    return out + line[pos:]


def print_markdown(text, indent="    "):
    """Code blocks framed and highlighted; prose as-is (never math-prettified)."""
    in_code = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
            lang = line[3:].strip()
            print(indent + c(DIM, ("╭─ " + lang if lang else "╭─") if in_code else "╰─"))
            continue
        print(indent + (c(DIM, "│ ") + _hl_line(line) if in_code else line))


def bar(conf, width=12):
    n = round(conf * width)
    return "█" * n + "░" * (width - n)


def show_design(a, silent):
    from .solvers.design import save_design
    path = save_design(a.meta["html"])
    if silent:
        print(path); return
    print(f"\n  {c(GOLD, '◉')} {c('1;' + GOLD, 'Design saved')} {path}")
    if a.answer:
        print_markdown(a.answer)
    print(f"    {c(AMBER, 'UNCHECKED')} {c(DIM, '· the terminal cannot render pages. Open it in a browser, or ask in')}")
    print(c(DIM, "      the ORACLE window (oracle app) for a live preview and automatic design checks.\n"))


def show_image(a, silent):
    from . import imagegen
    paths = [str(imagegen.images_dir() / i["file"]) for i in a.meta["images"]]
    if silent:
        print("\n".join(paths)); return
    print(f"\n  {c(GOLD, '◉')} {c('1;' + GOLD, 'Image painted')}")
    for pth in paths:
        print(f"    {pth}")
    print(c(DIM, f"    Prompt: {a.meta['prompt']}"))
    i, m = a.meta["images"][0], a.meta
    detail = "%s×%s · %s s · seed %s · %s" % (m["width"], m["height"], i["seconds"], i["seed"], a.solver)
    print(f"    {c(GREEN, 'IMAGE')} {c(DIM, detail)}\n")


def show_video(a, silent):
    from . import videogen
    v = a.meta["video"]
    path = str(videogen.videos_dir() / v["file"])
    if silent:
        print(path); return
    print(f"\n  {c(GOLD, '◉')} {c('1;' + GOLD, 'Video made')}")
    print(f"    {path}")
    print(c(DIM, f"    Prompt: {a.meta['prompt']}"))
    detail = "%s×%s · %s s long · rendered in %s s · %s" % (v["width"], v["height"], v["duration"], v["seconds"], a.solver)
    print(f"    {c(GREEN, 'VIDEO')} {c(DIM, detail)}\n")


def show_audio(a, silent):
    from . import music
    m, au = a.meta, a.meta["audio"]
    files = [str(music.music_dir() / f"{au['base']}.{x}") for x in m["files"]]
    if silent:
        print(files[0]); return
    print(f"\n  {c(GOLD, '◉')} {c('1;' + GOLD, m['title'])}")
    for f in files:
        print(f"    {f}")
    print(c(DIM, f"    {m['tags']}"))
    if m.get("lyrics") and m["lyrics"] != "[instrumental]":
        for line in m["lyrics"].splitlines()[:8]:
            print(c(DIM, f"    │ {line}"))
    label = "SONG" if m["kind"] == "song" else "COMPOSED"
    print(f"    {c(GREEN, label)} {c(DIM, '%s s · %s' % (au['duration'], a.solver))}\n")


def show(a, silent=False, reasoning=True):
    if a.format == "audio":
        return show_audio(a, silent)
    if a.format == "video":
        return show_video(a, silent)
    if a.format == "image":
        return show_image(a, silent)
    if a.format == "design":
        return show_design(a, silent)
    code = a.format == "markdown"
    if silent:
        print(a.answer if code else pretty(a.answer)); return
    col, label = BADGE.get(kind(a), (AMBER, kind(a).upper()))
    if a.meta.get("tests"):
        label += f" · {a.meta['tests']}"
    if code:
        print(f"\n  {c(GOLD, '◉')}")
        print_markdown(a.answer)
    else:
        print(f"\n  {c(GOLD, '◉')} {c('1;' + GOLD, pretty(a.answer))}")
    print(f"    {c(col, label)} {c(col, bar(a.confidence))} {c(DIM, f'{a.confidence:.0%} · {a.solver}')}")
    if reasoning and a.reasoning:
        for r in a.reasoning:
            for line in str(r).strip().splitlines():
                print(c(DIM, f"    │ {line if code else pretty(line)}"))
    if a.meta.get("sources"):
        from .search import domain
        cited = set(a.meta.get("cited") or [])
        print(c(DIM, "    Sources:"))
        for src in a.meta["sources"]:
            mark = c(GOLD, f"[{src['n']}]") if src["n"] in cited else c(DIM, f"[{src['n']}]")
            print(f"      {mark} {src['title']} {c(DIM, '· ' + domain(src['url']))}")
            print(c(DIM, f"          {src['url']}"))
    if code and not reasoning:  # always show how the code was checked
        for r in a.reasoning:
            if str(r).startswith(("Round", "Discarded", "Coding model")) or "not executed" in str(r):
                for line in str(r).splitlines():
                    print(c(DIM, f"    │ {line}"))
    print()


def ask_live(o, q, silent, live, attached=None, history=None):
    """Ask, streaming model thoughts to the terminal as they arrive."""
    if not live:
        return o.ask(q, attachments=attached, history=history, on_status=lambda m: print(f"  ✧ {m}", file=sys.stderr) if not silent else None)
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

    a = o.ask(q, on_token=token, on_status=status, attachments=attached, history=history)
    if state["col"] or state.get("bar"):
        print()
    a._streamed = state["streamed"]
    return a


BANNER = r"""
        ·  ✧  ·    O R A C L E    ·  ✧  ·
     ask, and the engines shall reason
"""
HELP = """  (follow-ups build on earlier answers: "make it darker", "now integrate it", "why?")
  :new       start a new conversation
  :instant   quick answers  ·  :think  step by step (default)  ·  :allin  everything it's got
  :why       reasoning for the last answer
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
    last, hist, brief, turns = None, [], True, []  # turns: this conversation, for follow-ups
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
        if q in (":instant", ":think", ":allin", ":deep"):
            from . import effort as eff
            o.default_effort = eff.level(q[1:])
            print(c(DIM, f"  effort: {eff.get(o.default_effort)['label']}")); continue
        if q == ":new":
            turns.clear()
            print(c(DIM, "  new conversation")); continue
        hist.append(q)
        last = ask_live(o, q, silent and True, live=tty and not silent, history=list(turns))
        from .server import result
        if getattr(last, "solver", "") not in ("stopped",):
            turns.append(result(q, last))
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
    p.add_argument("--no-web", action="store_true", help="never search the web")
    p.add_argument("-a", "--attach", action="append", default=[], metavar="FILE",
                   help="attach a photo, video or document (repeatable)")
    p.add_argument("-m", "--model", help="Ollama model (default $ORACLE_MODEL or one sized to this computer)")
    p.add_argument("-n", "--samples", type=int, default=3, help="(unused; see --effort)")
    p.add_argument("-e", "--effort", choices=["instant", "think", "deep"], default="think",
                   help="instant: quick answer · think: step by step (default) · deep: all in")
    a = p.parse_args(argv)
    o = Oracle(use_llm=not a.no_llm, llm_model=a.model, samples=a.samples, web=False if a.no_web else None)
    o.default_effort = a.effort
    attached = []
    for path in a.attach:
        from . import attachments as att
        with open(path, "rb") as fh:
            info = att.save(os.path.basename(path), fh, os.path.getsize(path))
        attached.append(info["id"])
        if not a.silent:
            print(c(DIM, f"  📎 {info['name']} ({info['kind']})"))
    if a.question or attached:
        live = sys.stdout.isatty() and not a.silent
        ans = ask_live(o, " ".join(a.question), a.silent, live, attached)
        show(ans, a.silent, reasoning=not getattr(ans, "_streamed", False)); return 0
    from .setup import install_exit_handlers
    install_exit_handlers()
    return repl(o, a.silent)


if __name__ == "__main__":
    sys.exit(main())
