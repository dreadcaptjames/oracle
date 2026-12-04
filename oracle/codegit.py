"""ORACLE Code → GitHub: commit the project's changes to a branch, push it, open a pull request; issues as tasks.

  with git     a normal commit on a new branch, pushed with your token sent only for that one command
  without git  the commit is built with GitHub's API (blobs → tree → commit → branch), so it works anywhere
  local folder commit only (to its current branch), nothing is pushed

ORACLE never pushes to the repository's default branch: changes always go to their own branch (oracle/<name>),
and reach the main code only through a pull request you merge.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from pathlib import Path

from . import codespace as cs


JUNK_EXT = (".pyc", ".pyo", ".class", ".o", ".obj", ".DS_Store")


def junk(path: str) -> bool:
    """Build output and caches that shouldn't be committed (even without a .gitignore)."""
    parts = path.replace("\\", "/").split("/")
    return any(p in cs.SKIP_DIRS for p in parts[:-1]) or path.endswith(JUNK_EXT) or parts[-1] in ("Thumbs.db",)


def _blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def snapshot(w: dict) -> dict:
    """{path: git blob sha} of the project's files (for spotting changes when there's no git)."""
    base = Path(w["path"])
    out = {}
    for f in cs.tree(w["id"])["files"]:
        try:
            out[f["path"]] = _blob_sha((base / f["path"]).read_bytes())
        except OSError:
            pass
    return out


def _manifest_path(w: dict) -> Path:
    return Path(w["path"]) / ".oracle-base"


def save_manifest(w: dict, sha: str, branch: str):
    _manifest_path(w).write_text(json.dumps({"sha": sha, "branch": branch, "files": snapshot(w)}))


def _manifest(w: dict) -> dict:
    try:
        return json.loads(_manifest_path(w).read_text())
    except Exception:
        return {}


def status(wid: str) -> dict:
    """{branch, files: [{path, status}], can_push, mode, default_branch}."""
    w = cs.get(wid)
    files = []
    if w.get("mode") == "git" and (Path(w["path"]) / ".git").is_dir():
        try:  # works even in a new repository with no commits yet
            branch = cs._run_git(["symbolic-ref", "--short", "HEAD"], Path(w["path"])).strip()
        except cs.CodeError:
            branch = ""
        for line in cs._run_git(["status", "--porcelain", "-uall"], Path(w["path"])).splitlines():
            code, path = line[:2], line[3:].strip().strip('"')
            if " -> " in path:
                path = path.split(" -> ", 1)[1]
            st = "added" if "?" in code or "A" in code else "deleted" if "D" in code else "modified"
            if path.endswith("/"):  # a whole new folder: list what's inside (minus clutter)
                for f in cs.tree(w["id"])["files"]:
                    if f["path"].startswith(path) and not junk(f["path"]):
                        files.append({"path": f["path"], "status": "added"})
                continue
            if not junk(path):
                files.append({"path": path, "status": st})
    elif w.get("kind") == "github":
        m = _manifest(w)
        if "files" not in m:  # first look: remember the downloaded state
            save_manifest(w, w.get("base", ""), w.get("branch", ""))
            m = _manifest(w)
        branch = m.get("branch") or w.get("branch", "")
        now = snapshot(w)
        for p, sha in sorted(now.items()):
            if p not in m["files"]:
                files.append({"path": p, "status": "added"})
            elif m["files"][p] != sha:
                files.append({"path": p, "status": "modified"})
        files += [{"path": p, "status": "deleted"} for p in sorted(set(m["files"]) - set(now))]
    else:
        branch = ""
    return {"branch": branch, "files": files, "mode": w.get("mode"), "kind": w.get("kind"),
            "can_push": w.get("kind") == "github", "default_branch": w.get("branch", ""), "repo": w.get("repo")}


def slug_branch(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (title or "changes").lower()).strip("-")[:40] or "changes"
    return f"oracle/{s}"


def _check_branch(w: dict, branch: str) -> str:
    branch = (branch or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,99}", branch) or ".." in branch or branch.endswith((".lock", "/")):
        raise cs.CodeError("choose a branch name with letters, numbers, - _ . and /")
    if w.get("kind") == "github" and branch in (w.get("branch"), "main", "master"):
        raise cs.CodeError("ORACLE doesn't push to the main branch: use a branch of its own and open a pull request")
    return branch


def _identity(w: dict):
    """Make sure git has a name and email for the commit (your GitHub name and private no-reply address)."""
    p = Path(w["path"])
    try:
        if cs._run_git(["config", "user.email"], p).strip():
            return
    except cs.CodeError:
        pass
    from . import connections
    try:
        me = connections._gh("GET", "/user")
        name, email = me.get("name") or me["login"], f"{me['id']}+{me['login']}@users.noreply.github.com"
    except Exception:
        name, email = "ORACLE", "oracle@localhost"
    cs._run_git(["config", "user.name", name], p)
    cs._run_git(["config", "user.email", email], p)


def publish(wid: str, branch: str, message: str, pr: bool = True, title: str = "", body: str = "",
            progress=None) -> dict:
    """Commit everything that changed, push it to `branch`, optionally open a pull request. Returns links."""
    from . import codeagent, connections
    w = cs.get(wid)
    say = progress or (lambda m: None)
    message = (message or "").strip() or "Changes from ORACLE"
    st = status(wid)
    if not st["files"]:
        raise cs.CodeError("there's nothing to commit: no files have changed")
    out = {"files": len(st["files"])}
    if w.get("kind") != "github":  # a local folder or new project: commit only
        if w.get("mode") != "git":
            raise cs.CodeError("this project isn't a git repository, so there's nothing to commit to")
        p = Path(w["path"])
        _identity(w)
        _stage(p, st["files"])
        cs._run_git(["commit", "-m", message], p)
        out.update(commit=cs._run_git(["rev-parse", "--short", "HEAD"], p).strip(), branch=st["branch"])
        codeagent.keep(wid)
        return out
    branch = _check_branch(w, branch)
    token = connections.gh_token()
    if not token:
        raise cs.CodeError("connect GitHub first (Settings → Connections)")
    repo = w["repo"]
    if w.get("mode") == "git":
        p = Path(w["path"])
        _identity(w)
        say(f"committing to {branch}")
        cs._run_git(["checkout", "-B", branch], p)
        _stage(p, st["files"])
        cs._run_git(["commit", "-m", message], p)
        say("pushing to GitHub")
        cs._run_git(["push", "--set-upstream", "origin", branch], p, token)
        sha = cs._run_git(["rev-parse", "HEAD"], p).strip()
    else:
        sha = _publish_api(w, st["files"], branch, message, say)
    out.update(branch=branch, commit=sha[:7], branch_url=f"https://github.com/{repo}/tree/{branch}")
    if pr:
        say("opening the pull request")
        try:
            got = connections._gh("POST", f"/repos/{repo}/pulls", {
                "title": (title or message.splitlines()[0])[:250], "head": branch, "base": w.get("branch") or "main",
                "body": (body or message) + "\n\n---\n_Made with ORACLE Code._"})
            out.update(pr_number=got.get("number"), pr_url=got.get("html_url"))
        except Exception as e:
            existing = _open_pr(repo, branch)
            if existing:
                out.update(pr_number=existing["number"], pr_url=existing["html_url"], pr_note="updated the open pull request")
            else:
                out["pr_error"] = str(e)[:300]
    codeagent.keep(wid)  # what's on GitHub is now the starting point for Keep/Undo
    return out


def _stage(p: Path, files: list):
    """Stage exactly the listed files (so build clutter never sneaks into a commit)."""
    paths = [f["path"] for f in files]
    for i in range(0, len(paths), 100):
        cs._run_git(["add", "-A", "--", *paths[i:i + 100]], p)


def _open_pr(repo: str, branch: str):
    from . import connections
    try:
        owner = repo.split("/")[0]
        got = connections._gh("GET", f"/repos/{repo}/pulls?state=open&head={owner}:{branch}")
        return got[0] if got else None
    except Exception:
        return None


def _publish_api(w: dict, files: list, branch: str, message: str, say) -> str:
    """Commit through GitHub's API: blobs → tree (on top of the base commit) → commit → branch."""
    from . import connections
    repo, base = w["repo"], Path(w["path"])
    m = _manifest(w)
    parent = m.get("sha") or w.get("base")
    head = None
    try:  # pushing again to the same branch: build on top of it
        head = connections._gh("GET", f"/repos/{repo}/git/ref/heads/{branch}")["object"]["sha"]
        parent = head
    except Exception:
        pass
    base_tree = connections._gh("GET", f"/repos/{repo}/git/commits/{parent}")["tree"]["sha"]
    entries = []
    for i, f in enumerate(files, 1):
        say(f"uploading {i} of {len(files)}: {f['path']}")
        if f["status"] == "deleted":
            entries.append({"path": f["path"], "mode": "100644", "type": "blob", "sha": None})
            continue
        data = (base / f["path"]).read_bytes()
        blob = connections._gh("POST", f"/repos/{repo}/git/blobs",
                               {"content": base64.b64encode(data).decode(), "encoding": "base64"})
        mode = "100755" if os.access(base / f["path"], os.X_OK) and os.name != "nt" else "100644"
        entries.append({"path": f["path"], "mode": mode, "type": "blob", "sha": blob["sha"]})
    tree = connections._gh("POST", f"/repos/{repo}/git/trees", {"base_tree": base_tree, "tree": entries})
    commit = connections._gh("POST", f"/repos/{repo}/git/commits",
                             {"message": message, "tree": tree["sha"], "parents": [parent]})
    if head:
        connections._gh("PATCH", f"/repos/{repo}/git/refs/heads/{branch}", {"sha": commit["sha"], "force": False})
    else:
        connections._gh("POST", f"/repos/{repo}/git/refs", {"ref": f"refs/heads/{branch}", "sha": commit["sha"]})
    save_manifest(w, commit["sha"], branch)
    return commit["sha"]


def draft(wid: str, llm, model: str | None, issue: dict | None = None) -> dict:
    """A branch name, commit message and pull request title/description written from the diff."""
    from . import codeagent
    w = cs.get(wid)
    st = status(wid)
    diffs = "\n\n".join(c["diff"] for c in codeagent.changes(wid) if c["status"] != "unchanged")[:12000]
    if not diffs and w.get("mode") == "git":
        try:
            diffs = cs._run_git(["diff", "HEAD"], Path(w["path"]))[:12000]
        except cs.CodeError:
            diffs = ""
    listing = "\n".join(f"{f['status']}: {f['path']}" for f in st["files"][:80])
    title = message = body = ""
    if llm is not None:
        try:
            raw = llm.generate(f"Files:\n{listing}\n\nDiff:\n{diffs}" + (f"\n\nThis fixes issue #{issue['number']}: "
                                                                          f"{issue.get('title', '')}" if issue else ""),
                               system="Write git metadata for these changes. Reply with JSON only: {\"title\": \"short "
                                      "imperative summary under 70 chars\", \"message\": \"commit message: the title, a "
                                      "blank line, then a short body\", \"body\": \"pull request description in Markdown: "
                                      "what changed and why, how it was checked\"}", temperature=0.2, model=model)
            m = re.search(r"\{.*\}", raw, re.S)
            d = json.loads(m.group(0)) if m else {}
            title, message, body = (str(d.get(k) or "").strip() for k in ("title", "message", "body"))
        except Exception:
            pass
    if not title:
        names = ", ".join(Path(f["path"]).name for f in st["files"][:3])
        title = f"Update {names}" + (" and more" if len(st["files"]) > 3 else "")
    if issue:
        title = title if f"#{issue['number']}" in title else f"{title} (#{issue['number']})"
        body = (body or title) + f"\n\nCloses #{issue['number']}"
    return {"branch": slug_branch(issue.get("title") if issue else title), "title": title[:120],
            "message": message or title, "body": body or title}


def issues(wid: str) -> list:
    from . import connections
    w = cs.get(wid)
    if w.get("kind") != "github":
        return []
    got = connections._gh("GET", f"/repos/{w['repo']}/issues?state=open&per_page=50&sort=updated")
    return [{"number": i["number"], "title": i["title"], "body": (i.get("body") or "")[:4000],
             "labels": [l["name"] for l in i.get("labels", [])], "url": i.get("html_url")}
            for i in got if "pull_request" not in i]
