"""Project mode: multi-file web projects (HTML5 apps and games) with bundled libraries.

The model writes several files (index.html, style.css, game.js, data/levels.json…). ORACLE
stores them as a project, serves them to the preview with the libraries it ships, tests them
like any page (layout, accessibility, script errors, buttons, forms, canvas animation and
input), sends problems back for repair, and saves the project as a folder or a zip that runs
offline (the libraries it uses are copied in).

Bundled libraries (MIT licence), so projects need nothing from the internet:
  three    Three.js r187 (3D/WebGL), as ES modules, with OrbitControls and PointerLockControls
  phaser   Phaser 3.90 (2D games)
  chartjs  Chart.js 4.6 (charts)
"""
from __future__ import annotations

import json
import re
import shutil
import time
import uuid
import zipfile
from importlib import resources
from pathlib import Path

from . import setup
from .core import Answer

LIBS = {
    "three": {"name": "Three.js", "files": ["three/three.module.js", "three/three.core.js",
                                             "three/addons/controls/OrbitControls.js",
                                             "three/addons/controls/PointerLockControls.js", "three/LICENSE"],
              "use": ('<script type="importmap">{"imports":{"three":"./vendor/three/three.module.js",'
                      '"three/addons/":"./vendor/three/addons/"}}</script> then in a <script type="module">: '
                      "import * as THREE from 'three'; import { OrbitControls } from "
                      "'three/addons/controls/OrbitControls.js'; (PointerLockControls is also available). "
                      "No other addons, loaders or model files are available: build geometry in code.")},
    "phaser": {"name": "Phaser 3", "files": ["phaser/phaser.min.js", "phaser/LICENSE.md"],
               "use": '<script src="vendor/phaser/phaser.min.js"></script> (global Phaser, version 3.90; '
                      "draw sprites with Graphics/generateTexture or shapes: there are no image files)"},
    "chartjs": {"name": "Chart.js", "files": ["chartjs/chart.umd.min.js", "chartjs/LICENSE.md"],
                "use": '<script src="vendor/chartjs/chart.umd.min.js"></script> (global Chart, version 4)'},
}
TEXT_EXT = {".html", ".htm", ".css", ".js", ".mjs", ".json", ".svg", ".txt", ".md", ".glsl", ".vert", ".frag", ".csv"}
CTYPES = {".html": "text/html; charset=utf-8", ".htm": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
          ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
          ".json": "application/json", ".svg": "image/svg+xml", ".txt": "text/plain; charset=utf-8",
          ".md": "text/plain; charset=utf-8", ".csv": "text/csv; charset=utf-8", ".glsl": "text/plain",
          ".vert": "text/plain", ".frag": "text/plain", ".png": "image/png", ".ico": "image/x-icon"}

_INTENT = re.compile(
    r"\b(project|multi[- ]?file|multiple files|separate (html|css|js|javascript) files|separate files|folder|zip|"
    r"three\.?js|threejs|webgl|phaser|chart\.?js|html5 game|browser game|web game|canvas game|\bgame\b|"
    r"platformer|shooter|puzzle game|arcade game|snake game|tetris|breakout|pong|3d (scene|game|viewer|world))\b", re.I)
_CODE_ONLY = re.compile(r"\b(python|java(?!script)|c\+\+|c#|rust|golang|go code|unity|unreal|godot|pygame|"
                        r"explain|what is|how does)\b", re.I)


def wants_project(question: str) -> bool:
    q = question.strip()
    if _CODE_ONLY.search(q):
        return False
    from .solvers.design import _MAKE
    return bool(_INTENT.search(q)) and bool(_MAKE.search(q) or re.search(r"\b(game|project)\b", q, re.I))


def libs_for(question: str) -> list:
    q = question.lower()
    out = []
    if re.search(r"three\.?js|threejs|webgl|\b3d\b|three-dimensional", q):
        out.append("three")
    if re.search(r"phaser", q) or (re.search(r"\b(platformer|shooter|arcade|sprite|tilemap)\b", q) and "three" not in out):
        out.append("phaser")
    if re.search(r"chart\.?js|\bcharts?\b|\bgraph(s)?\b|dashboard|analytics", q):
        out.append("chartjs")
    return out


def projects_dir() -> Path:
    d = setup.data_dir() / "projects"
    d.mkdir(parents=True, exist_ok=True)
    return d


def vendor_dir() -> Path:
    return Path(str(resources.files("oracle").joinpath("vendor")))


def project_dir(pid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{12}", pid or ""):
        raise ValueError("bad project id")
    return projects_dir() / pid


def safe_path(p: str) -> str | None:
    p = str(p).strip().strip("`'\" ").replace("\\", "/").lstrip("./")
    while p.startswith("../") or p.startswith("/"):
        p = p.lstrip("/").removeprefix("../")
    parts = [x for x in p.split("/") if x and x not in (".", "..")]
    if not parts or len(parts) > 6 or parts[0] == "vendor":
        return None
    p = "/".join(parts)
    if Path(p).suffix.lower() not in TEXT_EXT or not re.fullmatch(r"[\w./ -]+", p):
        return None
    return p


_FILE_MARK = re.compile(r"^\s*(?:<!--|/\*|//|#)\s*file\s*:\s*([^\s*>]+)\s*(?:-->|\*/)?\s*$", re.I)


def parse_files(reply: str) -> dict:
    """Files from a reply: fenced blocks whose info string or first line names the file."""
    files = {}
    for m in re.finditer(r"```([^\n`]*)\n(.*?)```", reply, re.S):
        info, body = m.group(1).strip(), m.group(2)
        name = None
        lines = body.split("\n")
        if lines and _FILE_MARK.match(lines[0]):
            name = _FILE_MARK.match(lines[0]).group(1)
            body = "\n".join(lines[1:])
        else:
            tokens = info.split()
            cand = next((t for t in tokens if "." in t and not t.startswith(".")), None)
            if cand:
                name = cand.split("=", 1)[-1]
        if not name:
            before = reply[max(0, m.start() - 160):m.start()]
            mm = re.findall(r"[`*]*([\w./-]+\.(?:html?|css|m?js|json|svg|md|txt|glsl|csv))[`*]*\s*:?\s*$", before.strip(), re.I)
            name = mm[-1] if mm else ("index.html" if info.lower() in ("html", "htm") and "index.html" not in files else None)
        p = safe_path(name or "")
        if p and body.strip():
            files[p] = body.rstrip() + "\n"
    if files and "index.html" not in files:
        html = [k for k in files if k.endswith((".html", ".htm"))]
        if len(html) == 1:
            files["index.html"] = files.pop(html[0])
    return files


def used_libs(files: dict) -> list:
    text = "\n".join(v for k, v in files.items() if k.endswith((".html", ".htm", ".js", ".mjs")))
    return [k for k in LIBS if f"vendor/{k}/" in text]


def save(files: dict, parent: str | None = None, title: str = "") -> dict:
    pid = uuid.uuid4().hex[:12]
    d = project_dir(pid)
    d.mkdir(parents=True)
    for p, body in files.items():
        f = d / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(body, encoding="utf-8")
    info = {"id": pid, "entry": "index.html", "libs": used_libs(files), "parent": parent, "created": time.time(),
            "title": title or _title(files.get("index.html", "")), "files": sorted(files)}
    (d / ".oracle-project.json").write_text(json.dumps(info))
    return summary(pid)


def _title(html: str) -> str:
    m = re.search(r"<title>(.*?)</title>", html or "", re.S | re.I)
    return (m.group(1).strip() if m else "") or "web project"


def load(pid: str) -> dict:
    d = project_dir(pid)
    info = json.loads((d / ".oracle-project.json").read_text())
    return {p: (d / p).read_text(encoding="utf-8") for p in info["files"] if (d / p).is_file()}


def summary(pid: str) -> dict:
    d = project_dir(pid)
    info = json.loads((d / ".oracle-project.json").read_text())
    return {"id": pid, "entry": info["entry"], "libs": info["libs"], "title": info.get("title", ""),
            "files": [{"path": p, "size": (d / p).stat().st_size} for p in info["files"] if (d / p).is_file()]}


def resolve(pid: str, path: str) -> Path | None:
    """A served file: the project's own, or a bundled library under vendor/."""
    path = path.split("?", 1)[0].split("#", 1)[0]
    parts = [x for x in path.split("/") if x]
    if any(x in ("..", ".") for x in parts) or not parts:
        return None
    if parts[0] == "vendor":
        f = vendor_dir().joinpath(*parts[1:])
        return f if f.is_file() and vendor_dir() in f.resolve().parents else None
    f = project_dir(pid).joinpath(*parts)
    return f if f.is_file() and not f.name.startswith(".") else None


def export_dir() -> Path:
    home = Path.home()
    base = home / "Documents" if (home / "Documents").is_dir() else home
    d = base / "ORACLE Projects"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _slug(pid: str) -> str:
    t = summary(pid)["title"]
    return (re.sub(r"[^A-Za-z0-9]+", "-", t).strip("-").lower()[:50] or "project") + "-" + time.strftime("%Y%m%d-%H%M%S")


def export_folder(pid: str) -> Path:
    s = summary(pid)
    out = export_dir() / _slug(pid)
    src = project_dir(pid)
    for f in s["files"]:
        (out / f["path"]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / f["path"], out / f["path"])
    for lib in s["libs"]:
        for rel in LIBS[lib]["files"]:
            dest = out / "vendor" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(vendor_dir() / rel, dest)
    return out


def export_zip(pid: str) -> Path:
    folder = export_folder(pid)
    z = folder.with_suffix(".zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                zf.write(f, f"{folder.name}/{f.relative_to(folder).as_posix()}")
    shutil.rmtree(folder, ignore_errors=True)
    return z


# ---------------------------------------------------------------- the engine

PROJECT_SYSTEM = """You are ORACLE's web project engine: a senior front-end and game developer and designer.
Build a complete, working multi-file HTML5 project. Output EVERY file as its own fenced code block whose FIRST LINE is
a comment naming the file, e.g.
```html
<!-- file: index.html -->
...
```
```js
// file: js/game.js
...
```
then at most 4 short bullet points about the design. index.html is the entry point. Use relative paths between files.

Rules (the result is loaded and tested automatically):
- Plain HTML, CSS and JavaScript (ES modules welcome). NO external URLs: no CDNs, remote fonts, images or APIs.
- Libraries available locally (use only if they help, exactly as shown):
{libs}
- No image or audio files exist: draw with CSS, SVG, canvas or the library's shapes; generate sound with WebAudio.
- Responsive (360-1440px, no sideways scroll), accessible (landmarks, one h1, labels, names, 4.5:1 contrast,
  visible focus, prefers-reduced-motion), and every button and form must actually work.
- No console errors. Guard against missing elements. Handle window resize.
- For games: a title/start screen, clear instructions, keyboard AND touch/mouse controls, score or progress, pause,
  game over with restart; a requestAnimationFrame loop with delta time (smooth at 60fps); the canvas fills its
  container and reacts to input immediately.
- Realistic content, no lorem ipsum. Keep each file focused; split JS into modules when it grows."""


def _libs_text(libs: list) -> str:
    keys = libs or list(LIBS)
    return "\n".join(f"  {LIBS[k]['name']}: {LIBS[k]['use']}" for k in keys)


def _bundle_for_model(files: dict, limit: int = 60000) -> str:
    out, total = [], 0
    for p, body in sorted(files.items(), key=lambda kv: (kv[0] != "index.html", kv[0])):
        block = f"```\n// file: {p}\n{body}```"
        if total + len(block) > limit:
            out.append(f"(file {p} omitted: {len(body)} characters)")
            continue
        out.append(block)
        total += len(block)
    return "\n\n".join(out)


class ProjectSolver:
    name = "project"

    def __init__(self, llm, model: str):
        self.llm, self.model = llm, model

    def _ask(self, prompt, libs, on_token=None, temperature=0.4):
        return self.llm.generate(prompt, system=PROJECT_SYSTEM.replace("{libs}", _libs_text(libs)), model=self.model,
                                 temperature=temperature, on_token=on_token)

    def verify(self, pid: str, question: str = "", on_status=None, rounds: int = 3) -> tuple:
        """Test the project in a browser and have the model fix what fails, until it's clean.
        Returns (pid of the final version, codecheck result, list of fix notes)."""
        import tempfile
        from . import codecheck
        notes, res = [], None
        for i in range(rounds + 1):
            s = summary(pid)
            with tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                for f in s["files"]:
                    (t / f["path"]).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(project_dir(pid) / f["path"], t / f["path"])
                for lib in s["libs"]:
                    for rel in LIBS[lib]["files"]:
                        (t / "vendor" / rel).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(vendor_dir() / rel, t / "vendor" / rel)
                if on_status:
                    on_status("testing the project in a browser" if i == 0 else f"testing the fixes (round {i})")
                try:
                    res = codecheck.check(t, [f["path"] for f in s["files"]], False, "index.html", progress=on_status)
                except Exception as e:
                    return pid, {"ok": True, "issues": [], "passed": [f"(couldn't test it: {str(e)[:120]})"]}, notes
            if res["ok"] or i == rounds:
                break
            out = self.change(pid, "Testing the project found these problems. Fix every one of them; keep "
                              "everything else as it is:\n- " + "\n- ".join(res["issues"][:15]), question,
                              on_status=on_status)
            if not out["changed"]:
                break
            pid = out["project"]["id"]
            notes.append(f"Fixed after testing: {', '.join(out['changed'])}")
        return pid, res, notes

    def _checked(self, pid, question, on_status, trace, meta):
        pid, res, notes = self.verify(pid, question, on_status)
        trace += notes
        if res and res["ok"]:
            trace.append("Tested: " + "; ".join(res["passed"]) + ".")
        elif res:
            trace.append("Still failing after fixes: " + " | ".join(res["issues"][:6]))
        meta["project"] = summary(pid)
        meta["html"] = load(pid).get("index.html", meta.get("html", ""))
        meta["checks"] = {"ok": bool(res and res["ok"]), "issues": (res or {}).get("issues", [])[:15]}
        return meta

    def solve(self, question, on_token=None, on_status=None, effort=None, direction=None) -> Answer:
        from . import creative
        say = on_status or (lambda m: None)
        libs = libs_for(question)
        trace = [f"Project model: {self.model}"
                 + (f" · libraries: {', '.join(LIBS[k]['name'] for k in libs)}" if libs else "")]
        d = None
        if direction and isinstance(direction.get("chosen"), dict):
            d = dict(direction, chosen=creative._clean_concept(direction["chosen"]))
            d.setdefault("concepts", [d["chosen"]]); d.setdefault("pick", 0)
        else:
            d = creative.direct(question, self.llm, self.model, effort or "think", on_status)
        prompt = question + (f"\n\n{creative.brief(d)}" if d else "")
        if d:
            trace.insert(0, f"Creative direction: “{d['chosen']['name']}” — {d['chosen']['idea']}")
        from . import taste
        style = taste.for_request(question, "web")
        if style:
            prompt += "\n\n" + taste.brief(style, "web") + ("\\n\\nThe saved style above wins over the creative direction's colours, fonts and shapes where they disagree." if d else "")
            trace.insert(0, f"Followed your learned design style “{style['name']}” (Settings → Taste engine).")
        say(f"building the project with {self.model}")
        reply = self._ask(prompt, libs, on_token)
        files = parse_files(reply)
        if "index.html" not in files:
            from .solvers.design import first_html
            html = first_html(reply)
            if html:
                files["index.html"] = html
        if "index.html" not in files:
            return Answer(reply.strip(), f"project:{self.model}", 0.4, trace + ["The model did not return an index.html."],
                          format="markdown", meta={"kind": "likely"})
        if d:
            files["index.html"] = creative.embed_fonts(files["index.html"], d["chosen"], on_status)
        info = save(files)
        trace.append("Files: " + ", ".join(f"{f['path']} ({f['size']:,} bytes)" for f in info["files"]))
        meta = self._checked(info["id"], question, on_status, trace,
                             {"kind": "draft", "project": info, "html": files["index.html"]})
        if d:
            meta["creative"] = creative.summary(d)
        from .solvers.code import prose
        return Answer(prose(reply), f"project:{self.model}", 0.6, trace, format="design", meta=meta)

    def change(self, pid: str, instruction: str, question: str = "", on_token=None, on_status=None) -> dict:
        """Apply a change or a list of found problems; returns the new project's summary (the old one is kept)."""
        from .solvers.design import put_fonts, strip_fonts
        files = load(pid)
        index, fonts = strip_fonts(files.get("index.html", ""))
        files["index.html"] = index
        libs = used_libs(files) or libs_for(question + " " + instruction)
        if on_status:
            on_status(f"updating the project with {self.model}")
        reply = self._ask(("Original request:\n" + question + "\n\n" if question else "") + "Current project files:\n\n"
                          + _bundle_for_model(files) + "\n\n" + instruction + "\n\nReturn ONLY the files you change, "
                          "each complete, in the same file-block format (first line names the file). Then one short "
                          "line per change.", libs, on_token, temperature=0.25)
        changed = parse_files(reply)
        if not changed:
            return {"project": summary(pid), "changed": [], "notes": reply.strip()[:2000]}
        merged = dict(files, **changed)
        merged["index.html"] = put_fonts(merged["index.html"], fonts)
        info = save(merged, parent=pid)
        from .solvers.code import prose
        return {"project": info, "changed": sorted(changed), "notes": prose(reply), "html": merged["index.html"]}

    def revise(self, pid: str, request: str, question: str = "", on_token=None, on_status=None) -> Answer:
        out = self.change(pid, "Change requested: " + request + "\nKeep everything else working.", question,
                          on_token, on_status)
        if not out["changed"]:
            return Answer(out["notes"] or "No changes were made.", f"project:{self.model}", 0.4, [], format="markdown",
                          meta={"kind": "likely"})
        trace = [f"Changed: {', '.join(out['changed'])}"]
        meta = self._checked(out["project"]["id"], question or request, on_status, trace,
                             {"kind": "draft", "project": out["project"], "html": out["html"]})
        return Answer(out["notes"], f"project:{self.model}", 0.6, trace, format="design", meta=meta)
