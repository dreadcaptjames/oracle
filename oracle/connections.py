"""Connections to GitHub and Google.

GitHub (a personal access token you create; stored only on this computer):
  * publish a design or a project as a new repository, optionally as a live website (GitHub Pages)
  * publish code from an answer as a gist
  * the same token lets ORACLE read its own releases if they're private (updates)

Google (your own OAuth client, signed in through your browser; ORACLE only gets access to files it
creates, the "drive.file" permission):
  * save pictures, videos, songs, designs and projects to a folder "ORACLE" in your Google Drive
  * save an answer as a Google Doc

Optionally (a box you tick before Connect) ORACLE may also READ your Gmail and Google Drive: search them and
bring emails, attachments and files into a chat or an Investigate case. Read-only: it can't send, change or delete.

Nothing is sent anywhere unless you press one of those buttons.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets as _secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

GH = "https://api.github.com"
G_AUTH = "https://accounts.google.com/o/oauth2/v2/auth"
G_TOKEN = "https://oauth2.googleapis.com/token"
G_REVOKE = "https://oauth2.googleapis.com/revoke"
G_DRIVE = "https://www.googleapis.com/drive/v3"
G_UPLOAD = "https://www.googleapis.com/upload/drive/v3/files"
G_SCOPES = "openid email https://www.googleapis.com/auth/drive.file"
G_READ_SCOPES = "https://www.googleapis.com/auth/drive.readonly https://www.googleapis.com/auth/gmail.readonly"
G_GMAIL = "https://gmail.googleapis.com/gmail/v1/users/me"
# Google's own formats can't be downloaded as they are; they're exported
G_EXPORT = {"application/vnd.google-apps.document": ("text/plain", ".txt"),
            "application/vnd.google-apps.spreadsheet": ("text/csv", ".csv"),
            "application/vnd.google-apps.presentation": ("application/pdf", ".pdf"),
            "application/vnd.google-apps.drawing": ("image/png", ".png")}


class ConnectionError_(Exception):
    pass


# ---------------------------------------------------------------- local secrets

def _secrets_path() -> Path:
    from .imagemodels import _secrets_path as p
    return p()


def _load() -> dict:
    try:
        return json.loads(_secrets_path().read_text())
    except Exception:
        return {}


def _store(**kv):
    data = _load()
    for k, v in kv.items():
        if v is None:
            data.pop(k, None)
        else:
            data[k] = v
    p = _secrets_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data))
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass


def _http(url, data=None, headers=None, method=None, timeout=60):
    """(status, parsed JSON or raw bytes, headers)."""
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "oracle-engine", **(headers or {})},
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            status, hdrs = r.status, r.headers
    except urllib.error.HTTPError as e:
        body, status, hdrs = e.read(), e.code, e.headers
    try:
        parsed = json.loads(body) if body else {}
    except ValueError:
        parsed = body
    return status, parsed, hdrs


# ---------------------------------------------------------------- GitHub

def gh_token() -> str:
    from .updates import github_token
    return github_token()


def _gh(method, path, payload=None):
    tok = gh_token()
    if not tok:
        raise ConnectionError_("connect GitHub first (Settings → Connections)")
    status, data, _ = _http(GH + path, json.dumps(payload).encode() if payload is not None else None,
                            {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json",
                             "X-GitHub-Api-Version": "2022-11-28", "Content-Type": "application/json"}, method)
    if status >= 400:
        msg = data.get("message") if isinstance(data, dict) else str(data)[:200]
        if status in (401,):
            msg = "GitHub refused the token (expired or revoked?)"
        elif status == 403 and "permission" not in str(msg).lower():
            msg = f"{msg} — the token may be missing a permission"
        raise ConnectionError_(f"GitHub: {msg} (HTTP {status})")
    return data


def github_connect(token: str) -> dict:
    from .updates import set_github_token
    token = token.strip()
    status, data, _ = _http(GH + "/user", headers={"Authorization": f"Bearer {token}",
                                                   "Accept": "application/vnd.github+json"})
    if status != 200:
        raise ConnectionError_("GitHub didn't accept that token")
    set_github_token(token)
    _store(github_user=data.get("login"))
    return {"user": data.get("login"), "name": data.get("name")}


def github_disconnect():
    from .updates import set_github_token
    set_github_token("")
    _store(github_user=None)


def github_status() -> dict:
    return {"connected": bool(gh_token()), "user": _load().get("github_user")}


def _repo_name(name: str) -> str:
    n = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.").lower()[:80]
    return n or f"oracle-{time.strftime('%Y%m%d-%H%M%S')}"


def publish_repo(files: dict, name: str, description: str = "", private: bool = True, pages: bool = False,
                 progress=None) -> dict:
    """Create a repository with these files (path -> str|bytes) in one commit. Returns {url, pages_url?}."""
    say = progress or (lambda m: None)
    user = github_status()["user"] or _gh("GET", "/user")["login"]
    base = _repo_name(name)
    repo = None
    for i in range(1, 20):
        cand = base if i == 1 else f"{base}-{i}"
        say(f"creating the repository {user}/{cand}")
        try:
            repo = _gh("POST", "/user/repos", {"name": cand, "description": description[:300], "private": private,
                                               "auto_init": True})
            break
        except ConnectionError_ as e:
            if "name already exists" not in str(e):
                raise
    if not repo:
        raise ConnectionError_("couldn't find a free repository name")
    full, branch = repo["full_name"], repo.get("default_branch") or "main"
    head = None
    for _ in range(10):  # the initial commit can take a moment to appear
        try:
            head = _gh("GET", f"/repos/{full}/git/ref/heads/{branch}")
            break
        except ConnectionError_:
            time.sleep(1)
    if not head:
        raise ConnectionError_("the new repository isn't ready yet; try again in a moment")
    base_commit = _gh("GET", f"/repos/{full}/git/commits/{head['object']['sha']}")
    tree = []
    for i, (path, content) in enumerate(sorted(files.items()), 1):
        say(f"uploading {path} ({i} of {len(files)})")
        raw = content.encode() if isinstance(content, str) else content
        blob = _gh("POST", f"/repos/{full}/git/blobs", {"content": base64.b64encode(raw).decode(), "encoding": "base64"})
        tree.append({"path": path, "mode": "100644", "type": "blob", "sha": blob["sha"]})
    t = _gh("POST", f"/repos/{full}/git/trees", {"base_tree": base_commit["tree"]["sha"], "tree": tree})
    c = _gh("POST", f"/repos/{full}/git/commits", {"message": "Published from ORACLE", "tree": t["sha"],
                                                   "parents": [head["object"]["sha"]]})
    _gh("PATCH", f"/repos/{full}/git/refs/heads/{branch}", {"sha": c["sha"]})
    out = {"url": repo["html_url"], "repo": full}
    if pages:
        say("turning on GitHub Pages")
        try:
            p = _gh("POST", f"/repos/{full}/pages", {"source": {"branch": branch, "path": "/"}})
            out["pages_url"] = p.get("html_url") or f"https://{user.lower()}.github.io/{full.split('/')[1]}/"
            out["pages_note"] = "The site goes live in a minute or two."
        except ConnectionError_ as e:
            out["pages_note"] = (f"The repository was created, but GitHub Pages couldn't be turned on ({e}). "
                                 "Pages on private repositories needs a paid GitHub plan; publish it as public, "
                                 "or turn Pages on in the repository's settings.")
    return out


def publish_gist(files: dict, description: str = "", public: bool = False) -> dict:
    g = _gh("POST", "/gists", {"description": description[:300], "public": public,
                               "files": {Path(p).name: {"content": c} for p, c in files.items()}})
    return {"url": g["html_url"]}


# ---------------------------------------------------------------- Google

def google_setup(client_id: str, client_secret: str):
    cid, sec = client_id.strip(), client_secret.strip()
    if not re.fullmatch(r"[\w.-]+\.apps\.googleusercontent\.com", cid):
        raise ConnectionError_("that doesn't look like a Google OAuth client ID (…apps.googleusercontent.com)")
    _store(google_client={"id": cid, "secret": sec})


def google_status() -> dict:
    d = _load()
    g = d.get("google") or {}
    sc = g.get("scopes") or ""
    return {"configured": bool((d.get("google_client") or {}).get("id")), "connected": bool(g.get("refresh")),
            "email": g.get("email"), "drive_read": "drive.readonly" in sc, "gmail_read": "gmail.readonly" in sc}


_pending = {}


def google_auth_url(redirect_uri: str, read: bool = False) -> str:
    c = _load().get("google_client") or {}
    if not c.get("id"):
        raise ConnectionError_("add your Google OAuth client ID first")
    verifier = _secrets.token_urlsafe(64)
    state = _secrets.token_urlsafe(24)
    _pending.clear()
    _pending[state] = {"verifier": verifier, "redirect": redirect_uri, "t": time.time()}
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    q = {"client_id": c["id"], "redirect_uri": redirect_uri, "response_type": "code",
         "scope": G_SCOPES + (" " + G_READ_SCOPES if read else ""),
         "access_type": "offline", "prompt": "consent", "state": state, "code_challenge": challenge,
         "code_challenge_method": "S256"}
    return G_AUTH + "?" + urllib.parse.urlencode(q)


def google_callback(code: str, state: str) -> dict:
    p = _pending.pop(state, None)
    if not p or time.time() - p["t"] > 900:
        raise ConnectionError_("this sign-in link expired; press Connect again")
    c = _load().get("google_client") or {}
    status, data, _ = _http(G_TOKEN, urllib.parse.urlencode({
        "code": code, "client_id": c.get("id"), "client_secret": c.get("secret", ""), "redirect_uri": p["redirect"],
        "grant_type": "authorization_code", "code_verifier": p["verifier"]}).encode(),
        {"Content-Type": "application/x-www-form-urlencoded"})
    if status != 200 or not data.get("refresh_token"):
        raise ConnectionError_(f"Google didn't complete the sign-in: {data.get('error_description') or data}")
    email = None
    if data.get("id_token"):
        try:
            payload = data["id_token"].split(".")[1]
            email = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))).get("email")
        except Exception:
            pass
    _store(google={"access": data["access_token"], "refresh": data["refresh_token"],
                   "expires": time.time() + int(data.get("expires_in", 3600)) - 60, "email": email,
                   "scopes": data.get("scope", "")})
    return {"email": email}


def google_disconnect():
    g = _load().get("google") or {}
    if g.get("refresh"):
        try:
            _http(G_REVOKE, urllib.parse.urlencode({"token": g["refresh"]}).encode(),
                  {"Content-Type": "application/x-www-form-urlencoded"})
        except Exception:
            pass
    _store(google=None, google_folder=None)


def _google_token() -> str:
    d = _load()
    g, c = d.get("google") or {}, d.get("google_client") or {}
    if not g.get("refresh"):
        raise ConnectionError_("connect Google first (Settings → Connections)")
    if time.time() < g.get("expires", 0):
        return g["access"]
    status, data, _ = _http(G_TOKEN, urllib.parse.urlencode({
        "client_id": c.get("id"), "client_secret": c.get("secret", ""), "refresh_token": g["refresh"],
        "grant_type": "refresh_token"}).encode(), {"Content-Type": "application/x-www-form-urlencoded"})
    if status != 200:
        raise ConnectionError_("Google sign-in expired; press Connect again in Settings → Connections "
                               "(Google asks again every 7 days while your app is in Testing)")
    g.update(access=data["access_token"], expires=time.time() + int(data.get("expires_in", 3600)) - 60)
    _store(google=g)
    return g["access"]


def _drive(method, url, payload=None, headers=None, raw=None):
    h = {"Authorization": f"Bearer {_google_token()}", **(headers or {})}
    body = raw if raw is not None else (json.dumps(payload).encode() if payload is not None else None)
    if payload is not None:
        h.setdefault("Content-Type", "application/json; charset=UTF-8")
    status, data, hdrs = _http(url, body, h, method, timeout=600)
    if status >= 400:
        msg = (data.get("error") or {}).get("message") if isinstance(data, dict) else str(data)[:200]
        if status == 403 and "insufficient" in str(msg).lower():
            raise ConnectionError_("ORACLE isn't allowed to read that yet: in Settings → Connections tick "
                                   "\"Let ORACLE read my Gmail and Drive\" and press Connect again")
        raise ConnectionError_(f"Google: {msg} (HTTP {status})")
    return data, hdrs


def _folder() -> str:
    fid = _load().get("google_folder")
    if fid:
        try:
            f, _ = _drive("GET", f"{G_DRIVE}/files/{fid}?fields=id,trashed")
            if not f.get("trashed"):
                return fid
        except ConnectionError_:
            pass
    f, _ = _drive("POST", f"{G_DRIVE}/files?fields=id", {"name": "ORACLE", "mimeType": "application/vnd.google-apps.folder"})
    _store(google_folder=f["id"])
    return f["id"]


def drive_upload(data: bytes, name: str, mime: str, as_doc: bool = False, progress=None) -> dict:
    """Upload to the ORACLE folder in Drive (resumable). as_doc: convert to a Google Doc. Returns {url, id}."""
    say = progress or (lambda m: None)
    meta = {"name": name, "parents": [_folder()]}
    if as_doc:
        meta["mimeType"] = "application/vnd.google-apps.document"
    say(f"uploading {name} to Google Drive")
    _, hdrs = _drive("POST", f"{G_UPLOAD}?uploadType=resumable&fields=id,webViewLink", meta,
                     {"X-Upload-Content-Type": mime, "X-Upload-Content-Length": str(len(data))})
    loc = hdrs.get("Location")
    if not loc:
        raise ConnectionError_("Google Drive didn't start the upload")
    f, _ = _drive("PUT", loc, raw=data, headers={"Content-Type": mime})
    return {"url": f.get("webViewLink") or f"https://drive.google.com/file/d/{f['id']}/view", "id": f["id"]}


# ---------------------------------------------------------------- reading Drive and Gmail

def _q(s: str) -> str:
    return s.replace("\\", "\\\\").replace("'", "\\'")


def drive_search(query: str, n: int = 25) -> list:
    """Files in your Drive whose name or contents match (newest first)."""
    query = (query or "").strip()
    q = "trashed = false and mimeType != 'application/vnd.google-apps.folder'"
    if query:
        q += f" and (name contains '{_q(query)}' or fullText contains '{_q(query)}')"
    params = {"q": q, "pageSize": max(1, min(n, 100)),
              "fields": "files(id,name,mimeType,modifiedTime,size,owners(displayName))"}
    if not query:  # Drive refuses an order together with a full-text search
        params["orderBy"] = "modifiedTime desc"
    data, _ = _drive("GET", f"{G_DRIVE}/files?" + urllib.parse.urlencode(params))
    return [{"id": f["id"], "name": f["name"], "mime": f.get("mimeType", ""), "modified": f.get("modifiedTime", ""),
             "size": int(f.get("size") or 0), "owner": ((f.get("owners") or [{}])[0]).get("displayName", "")}
            for f in data.get("files", [])]


def drive_fetch(fid: str) -> tuple:
    """(file name, bytes) of a Drive file; Google Docs/Sheets/Slides are exported."""
    if not re.fullmatch(r"[\w-]{10,}", fid or ""):
        raise ConnectionError_("that isn't a Drive file")
    meta, _ = _drive("GET", f"{G_DRIVE}/files/{fid}?fields=name,mimeType,size")
    name, mime = meta.get("name", "file"), meta.get("mimeType", "")
    if mime in G_EXPORT:
        out, ext = G_EXPORT[mime]
        data, _ = _drive("GET", f"{G_DRIVE}/files/{fid}/export?" + urllib.parse.urlencode({"mimeType": out}))
        name = name if name.lower().endswith(ext) else name + ext
    elif mime.startswith("application/vnd.google-apps"):
        raise ConnectionError_(f"{name} is a Google file type ORACLE can't download")
    else:
        if int(meta.get("size") or 0) > 512 * 2**20:
            raise ConnectionError_(f"{name} is larger than 512 MB")
        data, _ = _drive("GET", f"{G_DRIVE}/files/{fid}?alt=media")
    if isinstance(data, (dict, list)):
        data = json.dumps(data).encode()
    elif isinstance(data, str):
        data = data.encode()
    return name, data


def _hdr(msg: dict, name: str) -> str:
    for h in (msg.get("payload") or {}).get("headers", []):
        if h.get("name", "").lower() == name.lower():
            return h.get("value", "")
    return ""


def gmail_search(query: str, n: int = 25) -> list:
    """Email threads matching a Gmail search (the same syntax as Gmail's search box: from:, after:, has:attachment…)."""
    data, _ = _drive("GET", f"{G_GMAIL}/threads?" + urllib.parse.urlencode({"q": query or "", "maxResults": max(1, min(n, 50))}))
    out = []
    for t in data.get("threads", []):
        m, _ = _drive("GET", f"{G_GMAIL}/threads/{t['id']}?" + urllib.parse.urlencode(
            {"format": "metadata", "metadataHeaders": ["From", "Subject", "Date"]}, doseq=True))
        msgs = m.get("messages") or [{}]
        first = msgs[0]
        out.append({"id": t["id"], "subject": _hdr(first, "Subject") or "(no subject)", "from": _hdr(first, "From"),
                    "date": _hdr(msgs[-1], "Date"), "count": len(msgs), "snippet": t.get("snippet", "")})
    return out


def _b64(s: str) -> bytes:
    return base64.urlsafe_b64decode((s or "") + "=" * (-len(s or "") % 4))


def _walk(part: dict, texts: list, files: list):
    mime, body = part.get("mimeType", ""), part.get("body") or {}
    if part.get("filename"):
        files.append({"name": part["filename"], "mime": mime, "id": body.get("attachmentId"), "data": body.get("data"),
                      "size": body.get("size", 0)})
    elif mime == "text/plain" and body.get("data"):
        texts.append(("plain", _b64(body["data"]).decode("utf-8", "replace")))
    elif mime == "text/html" and body.get("data"):
        texts.append(("html", _b64(body["data"]).decode("utf-8", "replace")))
    for p in part.get("parts") or []:
        _walk(p, texts, files)


def _html_text(h: str) -> str:
    import html as _h
    h = re.sub(r"(?is)<(script|style).*?</\1>", "", h)
    h = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>", "\n", h)
    return _h.unescape(re.sub(r"<[^>]+>", "", h))


KEEP_HEADERS = ("From", "To", "Cc", "Bcc", "Reply-To", "Date", "Subject", "Message-ID", "In-Reply-To", "Return-Path",
                "X-Originating-IP", "Authentication-Results", "Received")


def gmail_fetch(tid: str, attachments: bool = True) -> list:
    """An email thread as a text file (with the headers investigators use), plus its attachments: [(name, bytes)]."""
    if not re.fullmatch(r"[0-9a-f]{6,}", tid or ""):
        raise ConnectionError_("that isn't an email thread")
    t, _ = _drive("GET", f"{G_GMAIL}/threads/{tid}?format=full")
    msgs = t.get("messages") or []
    lines, out = [], []
    for i, m in enumerate(msgs, 1):
        lines.append(f"===== Message {i} of {len(msgs)} =====")
        for h in (m.get("payload") or {}).get("headers", []):
            if h.get("name") in KEEP_HEADERS:
                lines.append(f"{h['name']}: {h.get('value', '')}")
        texts, files = [], []
        _walk(m.get("payload") or {}, texts, files)
        body = next((x for k, x in texts if k == "plain"), None) or next((_html_text(x) for k, x in texts if k == "html"), "")
        lines += ["", body.strip(), ""]
        if files:
            lines.append("Attachments: " + ", ".join(f["name"] for f in files))
        if attachments:
            for f in files:
                if f.get("size", 0) > 512 * 2**20:
                    continue
                data = _b64(f["data"]) if f.get("data") else None
                if data is None and f.get("id"):
                    a, _ = _drive("GET", f"{G_GMAIL}/messages/{m['id']}/attachments/{f['id']}")
                    data = _b64(a.get("data", ""))
                if data:
                    out.append((f["name"], data))
        lines.append("")
    subject = _hdr(msgs[0], "Subject") if msgs else "email"
    name = "Email - " + (re.sub(r"[^\w .,()-]+", "_", subject).strip()[:80] or "no subject") + ".txt"
    return [(name, "\n".join(lines).encode("utf-8"))] + out


def status() -> dict:
    return {"github": github_status(), "google": google_status()}
