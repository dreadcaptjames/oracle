"""ORACLE Code: the projects the coding agent works on (the right-hand column of the Code view).

A workspace is one of:
  github  one of your GitHub repositories, downloaded into ORACLE's data folder (code/github/<owner>/<repo>).
          With git installed it's a real clone (your token is sent as a header for each command and never
          written into the repository's settings); without git, a snapshot is downloaded through GitHub's API
          and step 3 commits through the API too, so it works on any computer.
  local   a folder on this computer, used in place (only from the computer itself, never from a phone).
  new     an empty new project in code/new/<name>.

Files are read with strict path checks: nothing outside the workspace is ever read or listed, links that
point outside it are ignored, and big or binary files are shown as such instead of dumped.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from . import setup

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "env", ".mypy_cache", ".pytest_cache",
             ".tox", "dist", "build", ".next", ".nuxt", "target", ".gradle", ".idea", ".vscode", "coverage",
             ".cache", ".parcel-cache", "Pods", ".dart_tool", ".terraform"}
MAX_FILES = 5000
MAX_READ = 1_000_000
LANGS = {".py": "python", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".ts": "typescript",
         ".tsx": "typescript", ".jsx": "javascript", ".html": "html", ".htm": "html", ".css": "css", ".scss": "css",
         ".json": "json", ".md": "markdown", ".yml": "yaml", ".yaml": "yaml", ".toml": "toml", ".sh": "bash",
         ".rs": "rust", ".go": "go", ".java": "java", ".kt": "kotlin", ".c": "c", ".h": "c", ".cpp": "cpp",
         ".hpp": "cpp", ".cs": "csharp", ".rb": "ruby", ".php": "php", ".swift": "swift", ".sql": "sql",
         ".lua": "lua", ".dart": "dart", ".vue": "html", ".svelte": "html", ".xml": "xml", ".ps1": "powershell",
         ".r": "r", ".gd": "python", ".ini": "ini", ".cfg": "ini", ".txt": "text"}


class CodeError(Exception):
    pass


def root() -> Path:
    d = setup.data_dir() / "code"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _index_path() -> Path:
    return root() / "workspaces.json"


def _load() -> dict:
    try:
        return json.loads(_index_path().read_text())
    except Exception:
        return {}


def _save(d: dict):
    _index_path().write_text(json.dumps(d, indent=1))


def git() -> str | None:
    return shutil.which("git")


def _run_git(args: list, cwd: Path | None = None, token: str = "", timeout: int = 600) -> str:
    cmd = [git()]
    if token:  # authenticate this one command; the token is never stored in the clone's config
        cmd += ["-c", f"http.extraHeader=Authorization: Basic "
                      f"{__import__('base64').b64encode(f'x-access-token:{token}'.encode()).decode()}"]
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    p = subprocess.run(cmd + args, cwd=str(cwd) if cwd else None, capture_output=True, text=True, timeout=timeout,
                       env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), **kw)
    if p.returncode != 0:
        msg = (p.stderr or p.stdout).strip().replace(token, "***") if token else (p.stderr or p.stdout).strip()
        raise CodeError(f"git {args[0]} failed: {msg[-400:]}")
    return p.stdout


# ---------------------------------------------------------------- workspaces

def workspaces() -> list:
    out = []
    for wid, w in sorted(_load().items(), key=lambda kv: -kv[1].get("opened", 0)):
        out.append(dict(w, id=wid, exists=Path(w["path"]).is_dir(), deletable=deletable(w)))
    return out


def _remotes(p: Path) -> list:
    """The git remotes a folder is connected to (read from .git/config, so it works without git installed)."""
    cfg = p / ".git" / "config"
    if not cfg.is_file():
        return []
    try:
        return re.findall(r'^\s*\[remote\s+"([^"]+)"\]', cfg.read_text(errors="replace"), re.M)
    except OSError:
        return []


def deletable(w: dict) -> bool:
    """A project ORACLE may delete: stored on this computer and not connected to GitHub (or any git remote)."""
    if w.get("kind") not in ("new", "local") or w.get("repo"):
        return False
    p = Path(w.get("path", ""))
    if not p.is_dir():
        return True  # already gone: deleting just forgets it
    rp = p.resolve()
    if rp == Path.home().resolve() or len(rp.parts) <= 2 or rp in Path.home().resolve().parents:
        return False
    if (p / ".oracle-base").exists() or _remotes(p):
        return False
    return True


def delete_project(wid: str) -> dict:
    """Remove a local, unconnected project from ORACLE and delete its folder from disk."""
    d = _load()
    w = d.get(str(wid))
    if not w:
        raise CodeError("that project isn't open in ORACLE any more")
    if not deletable(w):
        raise CodeError("this project is connected to GitHub (or another git remote), so ORACLE won't delete it. "
                        "You can still close it.")
    p = Path(w["path"])
    if p.is_dir():
        shutil.rmtree(p)
    try:
        shutil.rmtree(_state_dir_for(str(wid)), ignore_errors=True)
    except Exception:
        pass
    d.pop(str(wid), None)
    _save(d)
    return {"ok": True, "deleted": str(p)}


def _state_dir_for(wid: str) -> Path:
    from . import codeagent
    return codeagent._state_dir(wid)


def get(wid: str) -> dict:
    w = _load().get(str(wid))
    if not w:
        raise CodeError("that project isn't open in ORACLE any more")
    return dict(w, id=str(wid))


def _register(wid: str, **info) -> dict:
    d = _load()
    d[wid] = dict(d.get(wid, {}), **info, opened=time.time())
    _save(d)
    return dict(d[wid], id=wid)


def github_repos() -> list:
    from . import connections
    if not connections.gh_token():
        raise CodeError("connect GitHub first (Settings → Connections)")
    out, page = [], 1
    while page <= 5:
        got = connections._gh("GET", f"/user/repos?per_page=100&sort=pushed&page={page}")
        if not got:
            break
        out += [{"full_name": r["full_name"], "private": r.get("private"), "description": r.get("description") or "",
                 "default_branch": r.get("default_branch") or "main", "pushed_at": r.get("pushed_at"),
                 "language": r.get("language")} for r in got]
        if len(got) < 100:
            break
        page += 1
    return out


def open_github(full_name: str, branch: str | None = None, progress=None) -> dict:
    from . import connections
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", full_name or ""):
        raise CodeError("give the repository as owner/name")
    token = connections.gh_token()
    if not token:
        raise CodeError("connect GitHub first (Settings → Connections)")
    info = connections._gh("GET", f"/repos/{full_name}")
    branch = branch or info.get("default_branch") or "main"
    owner, name = full_name.split("/")
    dest = root() / "github" / owner / name
    wid = f"gh-{owner}-{name}".lower()
    say = progress or (lambda m: None)
    if git():
        if (dest / ".git").is_dir():
            say(f"updating {full_name}")
            _run_git(["fetch", "--quiet", "origin", branch], dest, token)
            mode = "git"
        else:
            say(f"downloading {full_name} (git clone)")
            shutil.rmtree(dest, ignore_errors=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            _run_git(["clone", "--quiet", "--branch", branch, f"https://github.com/{full_name}.git", str(dest)],
                     token=token)
            mode = "git"
        base = _run_git(["rev-parse", "HEAD"], dest).strip()
    else:
        say(f"downloading {full_name} (no git on this computer: using GitHub's API)")
        ref = connections._gh("GET", f"/repos/{full_name}/commits/{branch}")
        base = ref["sha"]
        req = urllib.request.Request(f"https://api.github.com/repos/{full_name}/zipball/{base}",
                                     headers={"Authorization": f"Bearer {token}", "User-Agent": "oracle-engine"})
        data = urllib.request.urlopen(req, timeout=300).read()
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            top = z.namelist()[0].split("/")[0]
            for m in z.infolist():
                rel = m.filename[len(top) + 1:]
                if not rel or m.is_dir() or ".." in Path(rel).parts:
                    continue
                t = dest / rel
                t.parent.mkdir(parents=True, exist_ok=True)
                t.write_bytes(z.read(m))
        (dest / ".oracle-base").write_text(json.dumps({"sha": base, "branch": branch}))
        mode = "api"
    w = _register(wid, kind="github", repo=full_name, branch=branch, path=str(dest), mode=mode, base=base,
                  private=bool(info.get("private")), name=full_name)
    if mode == "api":  # remember exactly what was downloaded, to spot changes later
        from . import codegit
        codegit.save_manifest(w, base, branch)
    return w


def open_local(path: str) -> dict:
    p = Path(os.path.expanduser(str(path).strip())).resolve()
    if not p.is_dir():
        raise CodeError(f"there's no folder at {p}")
    if p == Path.home().resolve() or len(p.parts) <= 2:
        raise CodeError("choose a project folder, not your whole home folder or a drive")
    wid = "local-" + re.sub(r"[^\w-]", "-", "-".join(p.parts[-2:])).lower()[:60]
    return _register(wid, kind="local", path=str(p), mode="git" if (p / ".git").is_dir() and git() else "files",
                     name=p.name)


def name_for(task: str) -> str:
    """A short project name from a request ('build a browser snake game' -> 'snake-game')."""
    words = re.sub(r"\b(?:please|can you|could you|i want|i need|make|build|create|write|code|develop|me|a|an|the|"
                   r"simple|small|basic|little|new|app|application|program|project|that|which|in|using|with|for|to|"
                   r"of|and|my|some)\b", " ", task.lower())
    words = [w for w in re.findall(r"[a-z0-9]+", words) if len(w) > 1][:3]
    return "-".join(words) or "new-project"


def new_project(name: str) -> dict:
    slug = re.sub(r"[^\w-]+", "-", str(name).strip()).strip("-")[:60]
    if not slug:
        raise CodeError("give the project a name")
    base, n = slug, 2
    while (root() / "new" / slug).exists() and any((root() / "new" / slug).iterdir()):
        slug = f"{base}-{n}"  # never reuse a project that already has files
        n += 1
    dest = root() / "new" / slug
    dest.mkdir(parents=True, exist_ok=True)
    mode = "files"
    if git() and not (dest / ".git").is_dir():
        try:
            _run_git(["init", "--quiet"], dest)
            mode = "git"
        except CodeError:
            pass
    return _register(f"new-{slug.lower()}", kind="new", path=str(dest), mode=mode, name=slug)


def close(wid: str, delete: bool = False):
    d = _load()
    w = d.pop(str(wid), None)
    _save(d)
    if w and delete and w.get("kind") in ("github", "new"):
        p = Path(w["path"]).resolve()
        if root().resolve() in p.parents:  # only ever delete inside ORACLE's own code folder
            shutil.rmtree(p, ignore_errors=True)


# ---------------------------------------------------------------- files

def safe_path(w: dict, rel: str) -> Path:
    """A path inside the workspace, or an error (no '..', no absolute paths, no links leading out)."""
    base = Path(w["path"]).resolve()
    rel = str(rel or "").replace("\\", "/").lstrip("/")
    p = (base / rel).resolve()
    if p != base and base not in p.parents:
        raise CodeError("that path is outside the project")
    return p


def tree(wid: str) -> dict:
    """{files: [{path, size}], dirs: [...], truncated} for the whole project (common junk folders skipped)."""
    w = get(wid)
    base = Path(w["path"]).resolve()
    if not base.is_dir():
        raise CodeError("the project folder is missing")
    files, dirs, truncated = [], [], False
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not (Path(dirpath) / d).is_symlink())
        rel_dir = Path(dirpath).relative_to(base).as_posix()
        if rel_dir != ".":
            dirs.append(rel_dir)
        for f in sorted(filenames):
            if f == ".oracle-base":
                continue
            fp = Path(dirpath) / f
            if fp.is_symlink() and base not in fp.resolve().parents:
                continue
            try:
                size = fp.stat().st_size
            except OSError:
                continue
            files.append({"path": (Path(rel_dir) / f).as_posix() if rel_dir != "." else f, "size": size})
            if len(files) >= MAX_FILES:
                truncated = True
                break
        if truncated:
            break
    return {"workspace": dict(w), "files": files, "dirs": dirs, "truncated": truncated}


MIME = {".html": "text/html", ".htm": "text/html", ".js": "text/javascript", ".mjs": "text/javascript",
        ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png",
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp", ".ico": "image/x-icon",
        ".wasm": "application/wasm", ".mp3": "audio/mpeg", ".wav": "audio/wav", ".ogg": "audio/ogg",
        ".woff2": "font/woff2", ".woff": "font/woff", ".ttf": "font/ttf", ".txt": "text/plain", ".md": "text/plain"}


def raw(wid: str, rel: str) -> tuple:
    """(bytes, content type) of a project file, for the Preview tab."""
    p = safe_path(get(wid), rel)
    if p.is_dir():
        p = p / "index.html"
    if not p.is_file():
        raise CodeError("no such file")
    return p.read_bytes(), MIME.get(p.suffix.lower(), "application/octet-stream")


def preview_entry(wid: str) -> str | None:
    """The page to preview: index.html at the top (or in a usual web folder), else the first .html file."""
    files = [f["path"] for f in tree(wid)["files"]]
    for c in ("index.html", "public/index.html", "web/index.html", "src/index.html", "docs/index.html", "dist/index.html"):
        if c in files:
            return c
    return next((f for f in files if f.endswith(".html")), None)


def read(wid: str, rel: str) -> dict:
    w = get(wid)
    p = safe_path(w, rel)
    if not p.is_file():
        raise CodeError("no such file")
    size = p.stat().st_size
    lang = LANGS.get(p.suffix.lower(), "")
    if size > MAX_READ:
        return {"path": rel, "size": size, "binary": False, "too_big": True, "text": "", "lang": lang}
    raw = p.read_bytes()
    if b"\0" in raw[:8000]:
        return {"path": rel, "size": size, "binary": True, "text": "", "lang": lang}
    return {"path": rel, "size": size, "binary": False, "text": raw.decode("utf-8", "replace"), "lang": lang}
