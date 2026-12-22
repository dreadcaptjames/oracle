"""ORACLE Code's checks: the agent's work isn't done until it actually works.

When the agent says it's finished (or asks for a check), ORACLE checks the project itself rather than taking the
model's word for it:

  syntax       every Python, JavaScript and JSON file it touched, and the scripts inside HTML pages
  links        local files that pages and stylesheets point to (scripts, styles, images) must exist
  placeholders "TODO: implement", "your code here" and similar stand-ins for missing code
  tests        the project's own tests (pytest / npm test), when ORACLE may run commands in this project
  browser      web pages are opened in a hidden Chromium: script errors, failed loads, a blank page, and errors
               that only show up when buttons are clicked or keys pressed

Problems go back to the agent to fix; only a clean check lets it finish.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".oracle"}
PLACEHOLDER = re.compile(
    r"TODO:?\s*implement|implement (?:this|me|later)\b|your (?:code|logic) (?:goes )?here|"
    r"\.\.\.\s*(?:rest|remaining) (?:of|code)|placeholder (?:logic|implementation|code)|"
    r"#\s*(?:add|insert) (?:your|the) (?:code|logic)|//\s*(?:add|insert) (?:your|the) (?:code|logic)|"
    r"raise NotImplementedError", re.I)
REF = re.compile(r"""<(?:script|img|link|source|audio|video|iframe)\b[^>]*?\b(?:src|href)\s*=\s*(?:["']([^"'#?]+)|([^\s"'>#?]+))""", re.I)
CSS_URL = re.compile(r"""url\(\s*["']?([^"')#?]+)""", re.I)
SCRIPT = re.compile(r"<script\b([^>]*)>(.*?)</script>", re.I | re.S)


def _external(ref: str) -> bool:
    return bool(re.match(r"^(?:[a-z][a-z0-9+.-]*:|//|\$\{|\{\{)", ref.strip(), re.I)) or not ref.strip()


def _node() -> str | None:
    return shutil.which("node")


def _node_check(code: str, module: bool) -> str | None:
    node = _node()
    if not node:
        return None
    with tempfile.NamedTemporaryFile("w", suffix=".mjs" if module else ".js", delete=False, encoding="utf-8") as f:
        f.write(code)
        tmp = f.name
    try:
        r = subprocess.run([node, "--check", tmp], capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            return None
        err = (r.stderr or r.stdout).replace(tmp, "<script>")
        lines = [ln for ln in err.splitlines() if ln.strip() and not ln.startswith("Node.js") and not ln.lstrip().startswith("at ")]
        return "\n".join(lines[:6])
    except Exception:
        return None
    finally:
        os.unlink(tmp)


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def static(base: Path, files: list) -> list:
    """Syntax, broken local links and placeholders in these project files (paths relative to base)."""
    issues = []
    for rel in files:
        p = base / rel
        if not p.is_file() or p.stat().st_size > 2_000_000:
            continue
        try:
            text = p.read_text("utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        ext = p.suffix.lower()
        if ext in (".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".html", ".htm", ".css", ".rb", ".go",
                   ".rs", ".java", ".c", ".cpp", ".cs", ".php", ".swift", ".kt", ".lua", ".sh"):
            m = PLACEHOLDER.search(text)
            if m and not (ext == ".py" and "NotImplementedError" in m.group(0) and re.search(r"\babc\b|@abstract", text)):
                issues.append(f"{rel}:{_line_of(text, m.start())}: unfinished code (“{m.group(0).strip()}”); write the real implementation")
        if ext == ".py":
            try:
                compile(text, rel, "exec")
            except SyntaxError as e:
                issues.append(f"{rel}:{e.lineno}: Python syntax error: {e.msg}")
        elif ext in (".js", ".mjs", ".cjs"):
            module = ext == ".mjs" or bool(re.search(r"^\s*(?:import\s.+from|import\s*['\"{*]|export\s)", text, re.M))
            err = _node_check(text, module)
            if err:
                issues.append(f"{rel}: JavaScript syntax error:\n{err}")
        elif ext == ".json":
            try:
                json.loads(text)
            except ValueError as e:
                issues.append(f"{rel}: invalid JSON: {e}")
        elif ext in (".html", ".htm"):
            for m in SCRIPT.finditer(text):
                attrs, code = m.group(1), m.group(2)
                kind = re.search(r"type\s*=\s*[\"']?([\w/+-]+)", attrs, re.I)
                kind = (kind.group(1).lower() if kind else "text/javascript")
                if re.search(r"\bsrc\s*=", attrs, re.I) or not code.strip():
                    continue
                if kind not in ("text/javascript", "application/javascript", "module"):
                    continue
                err = _node_check(code, kind == "module")
                if err:
                    first = _line_of(text, m.start(2))
                    err = re.sub(r"<script>:(\d+)", lambda g: f"line {first + int(g.group(1)) - 1}", err)
                    issues.append(f"{rel}: JavaScript syntax error in an inline <script>:\n{err}")
            for ref in (a or b for a, b in REF.findall(text)):
                if not _external(ref) and not _exists(base, p, ref):
                    issues.append(f"{rel}: points to “{ref}”, which isn't in the project")
        if ext == ".css" or ext in (".html", ".htm"):
            for ref in CSS_URL.findall(text):
                if not _external(ref) and not _exists(base, p, ref):
                    issues.append(f"{rel}: CSS url(“{ref}”) isn't in the project")
    return issues


def _exists(base: Path, page: Path, ref: str) -> bool:
    from urllib.parse import unquote
    ref = unquote(ref.strip())
    target = (base / ref.lstrip("/")) if ref.startswith("/") else (page.parent / ref)
    try:
        target.resolve().relative_to(base.resolve())
    except ValueError:
        return True  # outside the project: not ours to judge
    return target.exists()


def _all_files(base: Path) -> list:
    out = []
    for root, dirs, names in os.walk(base):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for n in names:
            out.append(str((Path(root) / n).relative_to(base)).replace(os.sep, "/"))
    return out


def test_command(base: Path) -> str | None:
    """The command that runs this project's tests, if it has any we know how to run."""
    pkg = base / "package.json"
    if pkg.is_file():
        try:
            script = (json.loads(pkg.read_text("utf-8")).get("scripts") or {}).get("test", "")
        except ValueError:
            script = ""
        if script and "no test specified" not in script and (base / "node_modules").is_dir():
            return "npm test --silent"
    files = _all_files(base)
    if any(re.search(r"(?:^|/)(?:test_[^/]*|[^/]*_test)\.py$", f) for f in files):
        py = sys.executable if not getattr(sys, "frozen", False) else (shutil.which("python3") or shutil.which("python"))
        if py:
            return f'"{py}" -m pytest -q -x --no-header -p no:cacheprovider'
    return None


def run_tests(base: Path, timeout: int = 240) -> tuple:
    """(ran, issue or None)."""
    cmd = test_command(base)
    if not cmd:
        return False, None
    env = {k: v for k, v in os.environ.items() if not re.search(r"TOKEN|SECRET|PASSWORD|KEY", k, re.I)}
    try:
        r = subprocess.run(cmd, shell=True, cwd=str(base), capture_output=True, text=True, errors="replace",
                           timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return True, f"the tests ({cmd.split(' -m ')[-1] if ' -m ' in cmd else cmd}) didn't finish in {timeout // 60} minutes"
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode == 0 or (r.returncode == 5 and "pytest" in cmd):  # 5: pytest found no tests
        return True, None
    if "No module named pytest" in out:
        return False, None
    return True, "the project's tests fail:\n" + "\n".join(out.strip().splitlines()[-40:])


BROWSER_WORKER = r'''
import json, sys, threading, functools, http.server, socketserver
job = json.load(open(sys.argv[1], encoding="utf-8"))
class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a, **k):
        pass
Handler = functools.partial(Quiet, directory=job["root"])
srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_address[1]}/"
url = base + job["entry"]
from playwright.sync_api import sync_playwright
res = {"errors": [], "failed": [], "blank": False, "clicked": 0}
def note(kind, text):
    text = str(text).replace(base, "/")[:600]
    if text not in res[kind] and len(res[kind]) < 15:
        res[kind].append(text)
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1280, "height": 800})
    pg.on("pageerror", lambda e: note("errors", f"uncaught {e.name}: {e.message}" + (("\n" + "\n".join(str(e.stack or "").splitlines()[1:3])) if e.stack else "")))
    pg.on("console", lambda m: m.type == "error" and not m.text.startswith("Failed to load resource") and note("errors", "console.error: " + m.text))
    pg.on("requestfailed", lambda r: r.url.startswith(base) and note("failed", f"{r.url[len(base) - 1:]} ({r.failure})"))
    pg.on("response", lambda r: r.url.startswith(base) and r.status >= 400 and not r.url.endswith("/favicon.ico") and note("failed", f"{r.url[len(base) - 1:]} (HTTP {r.status})"))
    pg.on("dialog", lambda d: d.dismiss())
    try:
        pg.goto(url, wait_until="load", timeout=20000)
    except Exception as e:
        note("errors", f"the page didn't load: {e}")
    pg.wait_for_timeout(1500)
    try:
        res["blank"] = pg.evaluate("""() => { const b = document.body; if (!b) return true;
            const txt = (b.innerText || '').trim().length;
            const media = document.querySelectorAll('canvas,svg,img,video,iframe').length;
            const r = b.getBoundingClientRect(); return txt === 0 && media === 0 || r.height < 5; }""")
    except Exception:
        pass
    try:  # the page as a person sees it, top to bottom (capped), for the design review
        pg.evaluate("() => document.querySelectorAll('.reveal').forEach(e => e.classList.add('is-visible'))")
        pg.wait_for_timeout(300)
        h = min(3200, int(pg.evaluate("() => document.documentElement.scrollHeight") or 800))
        pg.screenshot(path=job["shot"], full_page=True, clip={"x": 0, "y": 0, "width": 1280, "height": max(400, h)})
    except Exception:
        pg.screenshot(path=job["shot"])
    if job.get("mobile_shot"):
        try:
            mp = b.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=1, is_mobile=True, has_touch=True)
            mp.goto(url, wait_until="load", timeout=20000); mp.wait_for_timeout(1200)
            mp.evaluate("() => document.querySelectorAll('.reveal').forEach(e => e.classList.add('is-visible'))")
            mp.wait_for_timeout(300)
            res["mobile_overflow"] = mp.evaluate("() => document.documentElement.scrollWidth > window.innerWidth + 2")
            mh = min(2400, int(mp.evaluate("() => document.documentElement.scrollHeight") or 844))
            mp.screenshot(path=job["mobile_shot"], full_page=True, clip={"x": 0, "y": 0, "width": 390, "height": max(400, mh)})
            mp.close()
        except Exception:
            pass
    try:
        n = pg.evaluate("""() => [...document.querySelectorAll('button,[role=button],input[type=button],input[type=submit]')]
            .filter(e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && !e.disabled; }).length""")
        for i in range(min(n, 10)):
            els = pg.query_selector_all('button,[role=button],input[type=button],input[type=submit]')
            vis = [e for e in els if e.is_visible() and e.is_enabled()]
            if i >= len(vis):
                break
            try:
                vis[i].click(timeout=1500, no_wait_after=True)
                res["clicked"] += 1
            except Exception:
                pass
            pg.wait_for_timeout(250)
            if not pg.url.startswith(base) or pg.url.split("#")[0] != url:
                pg.goto(url, wait_until="load", timeout=20000); pg.wait_for_timeout(500)
        pg.mouse.click(640, 400)
        for k in ("ArrowRight", "ArrowUp", "Space", "Enter", "ArrowLeft"):
            pg.keyboard.press(k); pg.wait_for_timeout(120)
        pg.wait_for_timeout(1200)
    except Exception as e:
        pass
    b.close()
srv.shutdown()
json.dump(res, open(job["out"], "w", encoding="utf-8"))
'''


def browser(base: Path, entry: str, progress=None) -> tuple:
    """(issues, screenshot path or None) from opening the page in a hidden Chromium and trying it."""
    from . import browse, enhance, imagegen
    browse._ensure_browser(progress)
    work = imagegen.images_dir() / "work"
    work.mkdir(parents=True, exist_ok=True)
    stamp = os.urandom(4).hex()
    out, shot, mshot = work / f"check-{stamp}.json", work / f"check-{stamp}.png", work / f"check-{stamp}-m.png"
    enhance._run_worker(BROWSER_WORKER, "codecheck", {"root": str(base), "entry": entry, "out": str(out),
                                                       "shot": str(shot), "mobile_shot": str(mshot)}, progress, "trying the page")
    try:
        res = json.loads(out.read_text("utf-8"))
    finally:
        out.unlink(missing_ok=True)
    issues = [f"{entry} in the browser: {e}" for e in res.get("errors", [])]
    issues += [f"{entry} in the browser: couldn't load {f}" for f in res.get("failed", [])]
    if res.get("blank"):
        issues.append(f"{entry} in the browser: the page shows nothing (blank screen); make sure it renders content")
    if res.get("mobile_overflow"):
        issues.append(f"{entry} on a phone (390px wide): the page scrolls sideways; something is wider than the screen")
    browser.last_mobile = str(mshot) if mshot.is_file() else None
    return issues, (str(shot) if shot.is_file() else None)


def check(base: Path, changed: list, allow_run: bool, entry: str | None = None, progress=None) -> dict:
    """Run every check that applies. Returns {ok, issues, passed: [what was checked], shot}."""
    base = Path(base)
    files = [f for f in changed if (base / f).is_file()] or []
    issues, passed, shot, mobile = [], [], None, None
    # pages pull in scripts and styles that weren't edited this time: check what they depend on too
    if entry and entry not in files and (base / entry).is_file():
        files.append(entry)
    issues += static(base, files)
    passed.append(f"syntax, links and unfinished code in {len(files)} file{'s' if len(files) != 1 else ''}")
    if allow_run:
        ran, problem = run_tests(base)
        if problem:
            issues.append(problem)
        if ran:
            passed.append("the project's tests")
    if entry and not any(i.startswith(entry + ":") and "syntax" in i for i in issues):
        try:
            browser.last_mobile = None
            b_issues, shot = browser(base, entry, progress)
            mobile = browser.last_mobile
            issues += b_issues
            passed.append(f"{entry} opened and tried in a browser")
        except Exception as e:  # no browser (offline first run, etc.): say so rather than claim it passed
            passed.append(f"(couldn't open {entry} in a browser: {str(e)[:120]})")
    return {"ok": not issues, "issues": issues, "passed": passed, "shot": shot, "mobile": mobile}


def report(res: dict) -> str:
    if res["ok"]:
        return "All checks passed: " + "; ".join(res["passed"]) + "."
    return ("The checks found problems. Fix every one of them (read the files involved first), then check again:\n- "
            + "\n- ".join(res["issues"]))
