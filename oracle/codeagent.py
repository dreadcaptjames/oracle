"""ORACLE Code's agent: works on a project step by step, like Claude Code or Codex.

Each step the model replies with ONE action as JSON, ORACLE carries it out inside the project, and the result
goes back to the model, until it says it's done:

  list    {"tool": "list", "path": "src"}                       files and folders
  read    {"tool": "read", "path": "src/app.py", "start": 1, "end": 200}
  search  {"tool": "search", "pattern": "def login", "glob": "*.py"}
  edit    {"tool": "edit", "path": "src/app.py", "old": "exact text", "new": "replacement"}
  write   {"tool": "write", "path": "src/new.py", "content": "whole file"}
  run     {"tool": "run", "command": "pytest -q"}               asks first (unless allowed for this project)
  done    {"tool": "done", "summary": "what changed and why"}

Every file is saved as it was before the agent first touched it, so the Changes tab can show a diff and
Keep or Undo each file. Nothing outside the project can be read, written or run against.
"""
from __future__ import annotations

import difflib
import fnmatch
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import codecheck as cc, codespace as cs, jobs

MAX_OUT = 6000
_approvals: dict = {}  # approval id -> {"event": Event, "allow": bool, "always": bool}

SYSTEM = """You are ORACLE Code, an expert software engineer working inside the user's project. You act by replying
with exactly ONE JSON object per message (no prose around it), choosing one tool:

{"thought": "why", "tool": "list", "path": "folder"}
{"thought": "why", "tool": "read", "path": "file", "start": 1, "end": 200}
{"thought": "why", "tool": "search", "pattern": "regex or text", "glob": "*.py"}
{"thought": "why", "tool": "edit", "path": "file", "old": "exact existing text (enough lines to be unique)", "new": "replacement"}
{"thought": "why", "tool": "write", "path": "file"}   followed, AFTER the JSON, by the complete file in ONE fenced block:
```html
...the whole file, as long as it needs to be...
```
   (for long files always use the fenced block: no escaping needed. "content": "..." inside the JSON also works.)
{"thought": "why", "tool": "run", "command": "a shell command run in the project folder"}
{"thought": "why", "tool": "check"}   ORACLE checks your work: syntax, missing files, unfinished code, tests, and web pages in a real browser
{"thought": "why", "tool": "done", "summary": "what you changed and how you checked it"}
{"tool": "reply", "message": "Markdown, written to the user"}   answer a question, ask what they want, or talk it over;
                                                                 ends your turn and waits for the user

THIS IS A CONVERSATION with the user, like a colleague pairing with them, not a silent job:
- Any action may carry "say": one or two plain-English sentences shown to the user in the chat, in the first person
  ("I'll start with the game loop, then add scoring."). Use it when you start something new or find something
  worth knowing, not on every step. No jargon dumps, no JSON, no file listings in "say".
- If the message is a question, a greeting, feedback or a discussion, answer it with "reply" (read files first if the
  answer depends on them). Don't change code unless they asked for a change.
- If the request is too vague to build well (you'd have to guess the core of what they want), "reply" with your
  suggested approach and at most 3 short questions. If it's clear enough, don't ask: start, and say your plan.

Work like a careful senior engineer:
- Explore before editing: read the files involved; search for the names you'll change.
- Make the smallest correct change. Match the existing style. Don't rewrite files you only need to touch.
- Prefer "edit" for existing files ("old" must match the file exactly, including indentation); "write" for new files.
- When the project has tests or a build, run them after changing code and fix what breaks.
- Never touch anything outside the project, never print secrets, never run destructive commands (rm -rf, git push,
  deleting branches) unless the user explicitly asked.
- If the task is a question about the code, answer it with "done" after reading what you need.
- Never leave stubs, placeholders, "TODO: implement" or "..." for code: every function does its real job.
- When you say "done", ORACLE checks the work. If anything fails you get the problems back and must fix them all;
  the task only ends when every check passes. Use "check" yourself whenever you want to know where you stand.
- Finish with "done" when the task is complete AND polished. You have plenty of steps: use them. Build what a top
  product team would ship, not a minimal demo."""


BUILD = """
THIS IS A NEW (OR EMPTY) PROJECT: you're building it from the user's description. Work like a senior engineer starting
from scratch:
1. Your first message is a "list" of the project with your PLAN in "thought": the language and libraries (prefer the
   standard library and well-known packages), the files you'll create and what each does, and how it will be run.
2. Create the files one at a time with "write": complete, working code (no placeholders or "TODO: implement"), clear
   names, comments where they help. Keep files focused; split big programs into modules.
3. Always add a README.md (what it is, how to install and run it, how to use it) and the dependency list the language
   uses (requirements.txt, package.json, Cargo.toml…). For a web page or browser game, an index.html that works when
   opened directly (inline or relative CSS/JS, no build step) unless the user asked for a framework.
   Web projects: index.html + css/style.css + js/main.js (relative paths). Make it FULL: every section a real product
   would have, real copy, working interactions, responsive down to phones. Ambitious, modern, distinctive.
4. Check your work: run it, its tests, or a quick syntax check (e.g. python -m py_compile, node --check), and fix what
   fails. Add a small test file for logic that's easy to test.
5. Finish with "done": what you built, the file layout, how to run it, and what could come next."""


UI_WORDS = re.compile(r"\b(web ?site|web ?page|landing|page|site|app|ui|interface|front-?end|dashboard|css|html|"
                      r"style|styling|design|look|theme|layout|screen|game|portfolio|blog|form)\b", re.I)


def design_style(task: str, building: bool):
    """The learned web/app design style, when this task involves an interface (or names a style)."""
    from . import taste
    style = taste.for_request(task, "web")
    if not style:
        return None
    named = style["name"].lower() in (task or "").lower()
    return style if named or UI_WORDS.search(task or "") else None


BRIEF = """You are the creative director at a top product design studio. A client asked for:

{task}

Write a tight creative brief the build team will follow. Be specific and opinionated, never generic. Markdown, under 350
words, with these headings:
**Concept**: the product/brand name (invent a good one if none given), what it is, who it's for, the feeling it gives.
**Visual direction**: the aesthetic in one line (e.g. "editorial warm minimalism", "dark neon tech", "soft playful 3D"),
  light or dark, and a palette as exact hex values: background, surface, text, muted text, accent, second accent.
**Type**: a display font and a body font from Google Fonts (not Arial/Times; e.g. Space Grotesk, Sora, Fraunces,
  Instrument Serif, Manrope, Plus Jakarta Sans, DM Sans, Outfit, Syne), and the type scale feel.
**Signature element**: one memorable visual idea (an animated gradient mesh hero, a mock product UI card stack, an
  oversized serif headline with a photo collage, etc.) built in CSS/SVG.
**Structure**: the sections/screens in order, each with what it contains and one line of real headline copy.
**Interactions**: 3-6 specific interactions/animations that make it feel alive and that actually work.
Nothing else."""


def creative_brief(llm, model: str, task: str) -> str:
    try:
        out = llm.chat([{"role": "user", "content": BRIEF.replace("{task}", task[:3000])}], system="You write design briefs.",
                       temperature=0.7, model=model, max_tokens=1400)
    except Exception:
        return ""
    out = re.sub(r"^```(?:markdown|md)?\s*|\s*```$", "", (out or "").strip())
    return out if len(out) > 80 and not out.lstrip().startswith("{") else ""


def fenced(text: str) -> str | None:
    """The body of the longest fenced code block that isn't the JSON action itself (a "write" puts the file there)."""
    best = None
    for m in re.finditer(r"```[^\n`]*\n(.*?)(?:\n```|\Z)", text or "", re.S):
        body = m.group(1)
        if body.strip().startswith("{") and parse_action(body):
            continue
        if best is None or len(body) > len(best):
            best = body
    return None if best is None else best + ("" if best.endswith("\n") else "\n")


def is_empty(wid: str) -> bool:
    t = cs.tree(wid)
    return not [f for f in t["files"] if not f["path"].startswith(".")]


# ---------------------------------------------------------------- change tracking

def _state_dir(wid: str) -> Path:
    d = cs.root() / ".oracle-agent" / re.sub(r"[^\w-]", "-", wid)
    (d / "orig").mkdir(parents=True, exist_ok=True)
    return d


def _changes_index(wid: str) -> dict:
    try:
        return json.loads((_state_dir(wid) / "changes.json").read_text())
    except Exception:
        return {}


def _save_index(wid: str, idx: dict):
    (_state_dir(wid) / "changes.json").write_text(json.dumps(idx))


def remember_original(wid: str, rel: str, path: Path):
    """Save how a file was before the agent's first change to it (once per file until kept or undone)."""
    idx = _changes_index(wid)
    if rel in idx:
        return
    if path.is_file():
        dest = _state_dir(wid) / "orig" / secrets.token_hex(8)
        shutil.copy2(path, dest)
        idx[rel] = {"orig": dest.name, "added": False}
    else:
        idx[rel] = {"orig": None, "added": True}
    _save_index(wid, idx)


def changes(wid: str) -> list:
    """[{path, status: added|modified|deleted|unchanged, diff, plus, minus}] for files the agent touched."""
    w = cs.get(wid)
    out = []
    for rel, info in sorted(_changes_index(wid).items()):
        p = cs.safe_path(w, rel)
        before = "" if info["added"] else (_state_dir(wid) / "orig" / info["orig"]).read_text("utf-8", "replace")
        after = p.read_text("utf-8", "replace") if p.is_file() else None
        if after is None:
            status = "deleted"
        elif info["added"]:
            status = "added"
        elif after == before:
            status = "unchanged"
        else:
            status = "modified"
        diff = list(difflib.unified_diff(before.splitlines(), (after or "").splitlines(), f"a/{rel}", f"b/{rel}",
                                         lineterm="", n=3))
        out.append({"path": rel, "status": status, "diff": "\n".join(diff[:4000]),
                    "plus": sum(1 for l in diff if l.startswith("+") and not l.startswith("+++")),
                    "minus": sum(1 for l in diff if l.startswith("-") and not l.startswith("---"))})
    return out


def keep(wid: str, rel: str | None = None):
    """Accept the agent's version (forget the saved original)."""
    idx = _changes_index(wid)
    for k in [rel] if rel else list(idx):
        info = idx.pop(k, None)
        if info and info.get("orig"):
            (_state_dir(wid) / "orig" / info["orig"]).unlink(missing_ok=True)
    _save_index(wid, idx)


def undo(wid: str, rel: str | None = None):
    """Put files back as they were before the agent touched them (new files are removed)."""
    w = cs.get(wid)
    idx = _changes_index(wid)
    for k in [rel] if rel else list(idx):
        info = idx.pop(k, None)
        if not info:
            continue
        p = cs.safe_path(w, k)
        if info["added"]:
            p.unlink(missing_ok=True)
        else:
            src = _state_dir(wid) / "orig" / info["orig"]
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, p)
            src.unlink(missing_ok=True)
    _save_index(wid, idx)


# ---------------------------------------------------------------- settings and the command log

def settings(wid: str) -> dict:
    try:
        return json.loads((_state_dir(wid) / "settings.json").read_text())
    except Exception:
        return {"auto_run": False}


def set_settings(wid: str, **kv) -> dict:
    s = dict(settings(wid), **kv)
    (_state_dir(wid) / "settings.json").write_text(json.dumps(s))
    return s


def runs(wid: str) -> list:
    try:
        return json.loads((_state_dir(wid) / "runs.json").read_text())[-50:]
    except Exception:
        return []


def _log_run(wid: str, entry: dict):
    log = runs(wid) + [entry]
    (_state_dir(wid) / "runs.json").write_text(json.dumps(log[-50:]))


def answer_approval(aid: str, allow: bool, always: bool = False) -> bool:
    a = _approvals.get(aid)
    if not a:
        return False
    a.update(allow=bool(allow), always=bool(always))
    a["event"].set()
    return True


# ---------------------------------------------------------------- tools

def _clip(s: str, n: int = MAX_OUT) -> str:
    return s if len(s) <= n else s[: n // 2] + f"\n… [{len(s) - n:,} characters cut] …\n" + s[-n // 2:]


class Tools:
    def __init__(self, wid: str, emit, effort: str = "think"):
        self.wid, self.w, self.emit = wid, cs.get(wid), emit
        self.base = Path(self.w["path"]).resolve()
        self.changed: set = set()

    def list(self, path: str = "") -> str:
        p = cs.safe_path(self.w, path)
        if not p.is_dir():
            return f"error: {path or '.'} is not a folder"
        rows = []
        for c in sorted(p.iterdir()):
            if c.name in cs.SKIP_DIRS or c.name == ".oracle-base":
                continue
            rows.append(f"{c.name}/" if c.is_dir() else f"{c.name}  ({c.stat().st_size:,} bytes)")
        return "\n".join(rows[:400]) or "(empty)"

    def read(self, path: str, start: int = 1, end: int | None = None) -> str:
        f = cs.read(self.wid, path)
        if f["binary"] or f.get("too_big"):
            return f"error: {path} is {'binary' if f['binary'] else 'too big'}; read part of it or search instead"
        lines = f["text"].splitlines()
        start = max(1, int(start or 1))
        end = min(len(lines), int(end or start + 399))
        body = "\n".join(f"{i:5} {lines[i - 1]}" for i in range(start, end + 1))
        more = f"\n… ({len(lines) - end} more lines: read with start={end + 1})" if end < len(lines) else ""
        return f"{path} (lines {start}-{end} of {len(lines)}):\n{body}{more}"

    def search(self, pattern: str, glob: str = "") -> str:
        try:
            rx = re.compile(pattern)
        except re.error:
            rx = re.compile(re.escape(pattern))
        hits = []
        for f in cs.tree(self.wid)["files"]:
            if glob and not fnmatch.fnmatch(f["path"].rsplit("/", 1)[-1], glob) and not fnmatch.fnmatch(f["path"], glob):
                continue
            if f["size"] > 1_000_000:
                continue
            try:
                text = (self.base / f["path"]).read_text("utf-8")
            except Exception:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{f['path']}:{i}: {line.strip()[:200]}")
                    if len(hits) >= 120:
                        return "\n".join(hits) + "\n… (more matches: narrow the search)"
        return "\n".join(hits) or "no matches"

    def _touch(self, path: str) -> Path:
        p = cs.safe_path(self.w, path)
        if any(part in (".git",) for part in Path(path).parts):
            raise cs.CodeError("the agent doesn't edit git's own files")
        remember_original(self.wid, path.replace("\\", "/").lstrip("/"), p)
        self.changed.add(path)
        return p

    def edit(self, path: str, old: str, new: str) -> str:
        p = cs.safe_path(self.w, path)
        if not p.is_file():
            return f"error: {path} doesn't exist (use write to create it)"
        text = p.read_text("utf-8")
        n = text.count(old) if old else 0
        if n == 0:
            near = difflib.get_close_matches(old.strip().splitlines()[0] if old.strip() else "", text.splitlines(), 3, 0.6)
            return f"error: the old text wasn't found in {path}" + (f". Similar lines: {near}" if near else
                                                                   ". Read the file again and copy the text exactly.")
        if n > 1:
            return f"error: the old text appears {n} times in {path}; include more surrounding lines so it's unique"
        p = self._touch(path)
        p.write_text(text.replace(old, new, 1), "utf-8")
        return f"edited {path}"

    def write(self, path: str, content: str) -> str:
        p = self._touch(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, "utf-8")
        return f"wrote {path} ({len(content.splitlines())} lines)"

    def run(self, command: str) -> str:
        command = str(command or "").strip()
        if not command:
            return "error: no command"
        if not settings(self.wid).get("auto_run"):
            aid = secrets.token_hex(6)
            _approvals[aid] = {"event": threading.Event(), "allow": False, "always": False}
            self.emit("approve", {"id": aid, "command": command})
            try:
                while not _approvals[aid]["event"].wait(1):
                    jobs.check()  # Stop still works while waiting
                ans = _approvals[aid]
            finally:
                _approvals.pop(aid, None)
            if ans["always"]:
                set_settings(self.wid, auto_run=True)
            if not ans["allow"]:
                return "the user declined to run this command; continue without it or try something else"
        self.emit("step", {"kind": "run", "title": f"$ {command}"})
        t0 = time.time()
        kw = {"creationflags": 0x08000000 | 0x00000200} if sys.platform == "win32" else {"start_new_session": True}
        env = {k: v for k, v in os.environ.items() if not re.search(r"TOKEN|SECRET|PASSWORD|KEY", k, re.I)}
        p = jobs.track(subprocess.Popen(command, shell=True, cwd=str(self.base), stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, errors="replace", env=env, **kw))
        try:
            out, _ = p.communicate(timeout=300)
            code = p.returncode
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL) if sys.platform != "win32" else p.kill()
            except Exception:
                p.kill()
            out, code = (p.communicate()[0] or "") + "\n(stopped after 5 minutes)", -1
        jobs.check()
        _log_run(self.wid, {"command": command, "code": code, "output": _clip(out or "", 20000),
                            "seconds": round(time.time() - t0, 1), "when": time.time()})
        return f"exit code {code}\n{_clip(out or '(no output)')}"


# ---------------------------------------------------------------- the loop

def parse_action(text: str) -> dict | None:
    """The JSON action in the model's reply (tolerates code fences and text around it)."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.S)
    starts = [m.start() for m in re.finditer(r"\{", t)]
    for st in starts[:20]:
        depth, ins, esc = 0, False, False
        for i in range(st, len(t)):
            c = t[i]
            if ins:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    ins = False
            elif c == '"':
                ins = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[st:i + 1])
                    except ValueError:
                        break
                    if isinstance(obj, dict) and obj.get("tool"):
                        return obj
                    break
    return None


def _overview(wid: str) -> str:
    t = cs.tree(wid)
    files = [f["path"] for f in t["files"]]
    shown = files[:300]
    return "\n".join(shown) + (f"\n… and {len(files) - 300} more files" if len(files) > 300 else "")


def _title(a: dict) -> str:
    tool = a.get("tool")
    return {"list": f"Looking in {a.get('path') or 'the project'}", "read": f"Reading {a.get('path')}",
            "search": f"Searching for “{str(a.get('pattern', ''))[:60]}”", "edit": f"Editing {a.get('path')}",
            "write": f"Writing {a.get('path')}", "check": "Checking the work", "run": f"Running {str(a.get('command', ''))[:80]}",
            "done": "Done"}.get(tool, str(tool))


MAX_FIX_ROUNDS = 6
POLISH_ROUNDS = {"instant": 0, "think": 2, "deep": 4}


def _design_review(llm, model: str, task: str, res: dict, brief: str, round_no: int, emit) -> dict | None:
    """Show the page's screenshots to a model that can see and get a design lead's critique."""
    from . import designreview as dr
    if not res.get("shot") or not hasattr(llm, "generate"):
        return None
    vm = dr.vision_model(model)
    if not vm:
        return None
    emit("step", {"kind": "check", "title": "Design review" + (f" (round {round_no})" if round_no > 1 else "")
                  + ": looking at the page on desktop and phone"})
    emit("status", "reviewing the design like a design lead")
    r = dr.review(llm, vm, task, [res.get("shot"), res.get("mobile")], brief)
    if r:
        emit("result", {"title": f"Design score {r['score']}/10", "text": dr.report(r)})
        emit("review", {"score": r["score"], "verdict": r["verdict"], "fixes": r["fixes"], "round": round_no})
    return r


def _check(wid: str, tools, building: bool, emit) -> dict:
    """Check the agent's work with codecheck and show it as a step."""
    from pathlib import Path
    w = cs.get(wid)
    base = Path(w["path"])
    changed = sorted(tools.changed)
    web = any(re.search(r"\.(?:html?|css|js|mjs|jsx|tsx?|vue|svelte)$", f, re.I) for f in changed)
    entry = cs.preview_entry(wid) if web else None
    emit("step", {"kind": "check", "title": "Checking the work" + (f" (and trying {entry} in a browser)" if entry else "")})
    allow = building or bool(settings(wid).get("auto_run"))
    try:
        res = cc.check(base, changed, allow, entry, progress=lambda m: emit("status", m))
    except Exception as e:
        res = {"ok": True, "issues": [], "passed": [f"(the checks couldn't run: {str(e)[:160]})"], "shot": None}
    emit("result", {"title": "Checks passed" if res["ok"] else f"{len(res['issues'])} problem(s) found",
                    "text": _clip(cc.report(res), 1500)})
    return res


def _prose(text: str) -> str:
    """A reply written as plain words (no tool call): the model is talking to the user."""
    t = re.sub(r"```(?:json)?\s*\{.*?\}\s*```", "", text or "", flags=re.S).strip()
    return t if len(t) >= 2 and not t.startswith("{") else ""


def _finish(action: dict, tools, steps: int, gate: dict, said: list | None = None) -> dict:
    summary = str(action.get("summary") or "Done.")
    res = gate.get("last")
    if res and res["ok"]:
        summary += "\n\n**Checked:** " + "; ".join(res["passed"]) + "."
    elif res and not res["ok"]:
        summary += ("\n\n**Still failing after several rounds of fixes:**\n- " + "\n- ".join(res["issues"][:12])
                    + "\n\nAsk me to keep going and I'll work on these.")
    rv = gate.get("review")
    if rv:
        summary += f"\n\n**Design review:** {rv['score']}/10, {rv['verdict']}"
    return {"summary": summary, "changed": sorted(tools.changed), "steps": steps, "checks": res, "said": said or [],
            "review": rv}


def run(wid: str, task: str, llm, model: str, emit, history: list | None = None, effort: str = "think") -> dict:
    """Work on `task` until done. emit(kind, data) reports steps. Returns {summary, changed, steps}."""
    from .solvers.llm import CHARS_PER_TOKEN, memory_cap
    w = cs.get(wid)
    tools = Tools(wid, emit, effort)
    building = is_empty(wid)
    said = []
    max_steps = ({"instant": 40, "think": 120, "deep": 200} if building else
                 {"instant": 20, "think": 60, "deep": 100}).get(effort, 60)
    from . import codekit
    kit = ""
    if codekit.wants_kit(task, building):
        try:
            kit = codekit.seed(tools)
            emit("step", {"kind": "write", "title": "Laying down a modern design foundation (css/base.css)"})
            emit("change", {"path": "css/base.css"})
        except Exception:
            kit = ""
    sysmsg = (SYSTEM + (BUILD if building else "") + f"\n\nProject: {w['name']} ({w['kind']}{', branch ' + w.get('branch', '') if w.get('branch') else ''})"
              f"\nFiles:\n{_overview(wid)}\n\nThe user's task:\n{task}")
    style = design_style(task, building)
    if style:
        from . import taste
        sysmsg += "\n\nDESIGN STYLE for any user interface you build or restyle:\n" + taste.brief(style, "web")
        emit("status", f"following your design style “{style['name']}”")
    from . import uxdesign
    ux = uxdesign.agent_brief(task, building)
    if ux:
        sysmsg += ux
        if not style:
            emit("status", "designing the interface with ORACLE's UX/UI designer")
    sysmsg += kit
    brief = ""
    ui = bool(UI_WORDS.search(task or ""))
    if building and ui and effort != "instant":
        emit("status", "writing a creative brief for the design")
        brief = creative_brief(llm, model, task)
        if brief:
            sysmsg += "\n\nCREATIVE BRIEF (follow it; it's the design direction for this build):\n" + brief
            emit("say", "Here's the direction I'm taking:\n\n" + brief)
            said.append("Creative brief: " + brief[:500])
    polish_left = POLISH_ROUNDS.get(effort, 2) if ui else 0
    msgs = []
    for h in (history or [])[-6:]:  # recent conversation about this project, briefly
        if h.get("question") and h.get("answer"):
            msgs += [{"role": "user", "content": "(earlier) " + str(h["question"])[:1500]},
                     {"role": "assistant", "content": str(h["answer"])[:2000]}]
    msgs.append({"role": "user", "content": f"Task: {task}\nStart with one tool call."})
    steps, bad = 0, 0
    gate = {"rounds": 0, "last": None, "review": None, "polish": 0}
    budget = int(memory_cap() * CHARS_PER_TOKEN * 0.15)
    while steps < max_steps:
        jobs.check()
        emit("status", "thinking about the next step")
        reply = llm.chat(msgs, system=sysmsg, temperature=0.25, model=model, max_tokens=16000)
        action = parse_action(reply)
        if action and action.get("tool") == "write" and not action.get("content") and len(reply) > 3000:
            # keep the conversation small: the file itself is on disk and can be read back
            keep = {k: v for k, v in action.items() if k != "content"}
            msgs.append({"role": "assistant", "content": json.dumps(keep) + "\n(the file content followed in a fenced block)"})
        else:
            msgs.append({"role": "assistant", "content": reply[-8000:]})
        if not action and _prose(reply):
            action = {"tool": "reply", "message": _prose(reply)}
        if not action:
            bad += 1
            if bad >= 3:
                return {"summary": "I couldn't keep to the tool format. The model's last reply:\n\n" + reply[:3000],
                        "changed": sorted(tools.changed), "steps": steps}
            msgs.append({"role": "user", "content": "Reply with exactly one JSON object with a \"tool\" field."})
            continue
        bad = 0
        steps += 1
        tool = action.get("tool")
        say = str(action.get("say") or "").strip()
        if say and tool != "reply":
            emit("say", say[:1200])
            said.append(say[:600])
        if tool == "reply":
            return {"summary": str(action.get("message") or "").strip() or "…", "changed": sorted(tools.changed),
                    "steps": steps, "reply": True, "said": said}
        if tool == "done" or tool == "check":
            if tool == "done" and not tools.changed:
                return _finish(action, tools, steps, gate, said)
            res = _check(wid, tools, building, emit)
            gate["last"] = res
            if tool == "done":
                if res["ok"] and polish_left > 0:
                    from . import designreview as dr
                    rv = _design_review(llm, model, task, res, brief, gate["polish"] + 1, emit)
                    if rv:
                        gate["review"] = rv
                    if rv and rv["score"] < dr.PASS_SCORE and rv["fixes"]:
                        polish_left -= 1
                        gate["polish"] += 1
                        emit("say", f"I looked at the page: {rv['score']}/10. {rv['verdict']} Polishing it now.")
                        max_steps = max(max_steps, steps + 30)
                        msgs.append({"role": "user", "content": dr.feedback(rv, gate["polish"])})
                        continue
                    polish_left = 0
                if res["ok"] or gate["rounds"] >= MAX_FIX_ROUNDS:
                    return _finish(action, tools, steps, gate, said)
                gate["rounds"] += 1
                max_steps = max(max_steps, steps + 15)  # room to fix what the checks found
            msgs.append({"role": "user", "content": _clip(cc.report(res), budget)})
            continue
        title = _title(action)
        if tool != "run":
            emit("step", {"kind": tool, "title": title, "thought": str(action.get("thought", ""))[:400]})
        try:
            if tool == "list":
                result = tools.list(str(action.get("path", "")))
            elif tool == "read":
                result = tools.read(str(action["path"]), action.get("start", 1), action.get("end"))
            elif tool == "search":
                result = tools.search(str(action.get("pattern", "")), str(action.get("glob", "")))
            elif tool == "edit":
                result = tools.edit(str(action["path"]), str(action.get("old", "")), str(action.get("new", "")))
            elif tool == "write":
                content = action.get("content") or fenced(reply)
                if content is None:
                    result = ("error: no file content. Put the whole file in a fenced code block right after the JSON "
                              "(```lang ... ```), or in \"content\".")
                else:
                    result = tools.write(str(action["path"]), str(content))
            elif tool == "run":
                result = tools.run(str(action.get("command", "")))
            else:
                result = f"error: unknown tool {tool!r}"
        except KeyError as e:
            result = f"error: missing field {e}"
        except cs.CodeError as e:
            result = f"error: {e}"
        if tool in ("edit", "write") and not result.startswith("error"):
            emit("change", {"path": action.get("path")})
        emit("result", {"title": title, "text": _clip(result, 1500)})
        msgs.append({"role": "user", "content": f"Result of {tool}:\n{_clip(result, budget)}"})
    res = _check(wid, tools, building, emit) if tools.changed else None
    if res and not res["ok"]:
        return {"summary": f"I stopped after {max_steps} steps without finishing, and these problems are still open:\n\n- "
                           + "\n- ".join(res["issues"][:12]) + "\n\nAsk me to continue and I'll fix them.",
                "changed": sorted(tools.changed), "steps": steps, "checks": res}
    return {"summary": f"I stopped after {max_steps} steps without finishing. Here's what I changed so far; ask me to "
                       "continue if you'd like.", "changed": sorted(tools.changed), "steps": steps}


COMPOSE = """You are ORACLE, talking with the user in a chat about the coding work you just did for them. Write your
reply the way a friendly, expert colleague would in ChatGPT or Claude: clear, warm, no jargon they didn't use.

Shape it like this (Markdown, short):
1. One or two sentences: what you made or changed, in terms of what they asked for.
2. "**How to use it**": exactly how to see or run it.{how}
3. "**What's in it**": a short bullet per file you created or changed, saying in plain words what it does (skip trivial
   ones).
4. Anything they should know: a limitation, a choice you made for them, or a problem the checks still found.
Never paste code or JSON. Never invent features you didn't build. Under about 220 words.

On the very last line write NEXT: then three short follow-up requests they might want next, separated by " | "
(things like "Add a high-score table"), written as the user would type them."""


def compose(llm, model: str, task: str, res: dict, entry: str | None = None) -> dict:
    """The final chat reply about the work, plus suggested next requests. Falls back to the agent's own summary."""
    if res.get("reply"):
        return {"text": res["summary"], "suggestions": []}
    if not res.get("changed"):
        return {"text": res["summary"], "suggestions": []}
    checks = res.get("checks") or {}
    how = (f" It's a web page: they can click **Preview** under this message (it opens {entry})." if entry else
           " Give the exact command to run it, from the project folder.")
    facts = (f"The user asked: {task}\n\nWhat you said while working:\n- " + "\n- ".join(res.get("said") or ["(nothing)"])
             + f"\n\nYour own notes when finishing:\n{res['summary'][:3000]}\n\nFiles changed: {', '.join(res['changed'])}"
             + ("\n\nChecks: all passed (" + "; ".join(checks.get("passed", [])) + ")" if checks.get("ok") else
                ("\n\nChecks still failing:\n- " + "\n- ".join(checks.get("issues", [])[:8]) if checks else "")))
    try:
        out = llm.chat([{"role": "user", "content": facts}], system=COMPOSE.replace("{how}", how), temperature=0.3,
                       model=model, max_tokens=900)
    except Exception:
        out = ""
    out = re.sub(r"^```(?:markdown|md)?\s*|\s*```$", "", (out or "").strip())
    m = re.search(r"^\s*NEXT:\s*(.+)$", out, re.M | re.I)
    sugg = [x.strip(" .\"'*") for x in m.group(1).split("|") if x.strip()][:3] if m else []
    text = (out[:m.start()] if m else out).strip()
    if len(text) < 20 or text.startswith("{"):
        text = res["summary"]
    return {"text": text, "suggestions": [x for x in sugg if 2 < len(x) < 90]}
