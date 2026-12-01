"""Web search for ORACLE: find pages, read them, hand the text to the model.

Providers (Settings -> Web search):
  google      Google results through Google's Programmable Search Engine API (your API key and
              search engine ID; 100 searches a day free, then paid by Google)
  brave       Brave Search API (your API key; it has a free monthly allowance)
  searxng     a SearXNG instance (yours, or one you trust), which can gather Google, Bing and
              others' results; no key, the instance must allow format=json
  duckduckgo  DuckDuckGo's HTML results page (no key; the default)
DuckDuckGo and then Wikipedia's search API are used as fallbacks when the chosen provider fails
(no key, quota used up, network trouble), unless fallbacks are turned off.

Only the question text is sent to the search provider, and only when web search is
on. Pages are fetched over HTTP(S) with a size and time limit, and reduced to their
readable text. Set ORACLE_NO_WEB=1 (or turn it off in the app) to disable.
"""
from __future__ import annotations

import concurrent.futures as cf
import html
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 ORACLE/0.5")
DDG_URL = os.environ.get("ORACLE_DDG_URL", "https://html.duckduckgo.com/html/")
WIKI_URL = os.environ.get("ORACLE_WIKI_URL", "https://en.wikipedia.org/w/api.php")
MAX_PAGE_BYTES = 2_000_000
PAGE_CHARS = 4500

_SKIP_SEARCH = re.compile(
    r"^\s*(write|compose|draft|generate)\s+(me\s+)?(a|an|some)?\s*(poem|story|joke|haiku|song|limerick|essay|letter|email)|"
    r"\b(imagine|pretend|brainstorm|role-?play|translate|rephrase|rewrite|proofread|summari[sz]e (this|the following))\b|"
    r"\bwhat do you think\b|\bhow are you\b|^\s*(hi|hello|hey|thanks|thank you)\b", re.I)


class SearchError(Exception):
    pass


def enabled() -> bool:
    return os.environ.get("ORACLE_NO_WEB", "").lower() not in ("1", "true", "yes")


def needs_search(question: str) -> bool:
    """Open questions get searched unless they're plainly creative or conversational."""
    return bool(question.strip()) and not _SKIP_SEARCH.search(question)


def _get(url, data=None, timeout=10, limit=MAX_PAGE_BYTES):
    if not url.lower().startswith(("http://", "https://")):
        raise SearchError(f"refusing non-web URL {url!r}")
    req = urllib.request.Request(url, data=data, headers={
        "User-Agent": UA, "Accept": "text/html,application/json;q=0.9,*/*;q=0.5", "Accept-Language": "en"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ctype = r.headers.get("Content-Type", "")
        raw = r.read(limit + 1)[:limit]
        charset = re.search(r"charset=([\w-]+)", ctype)
        return raw.decode(charset.group(1) if charset else "utf-8", "replace"), ctype


# ------------------------------------------------------------------- providers

def _strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def parse_ddg(page: str) -> list:
    """Results from DuckDuckGo's HTML page: [{title, url, snippet}]."""
    out = []
    for m in re.finditer(r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>(.*?)'
                         r'(?=<a[^>]+class="[^"]*result__a|\Z)', page, re.S):
        href, title, rest = m.groups()
        href = html.unescape(href)
        if "uddg=" in href:  # DuckDuckGo redirect link
            href = urllib.parse.unquote(urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("uddg", [href])[0])
        if href.startswith("//"):
            href = "https:" + href
        if "duckduckgo.com/y.js" in href or not href.startswith("http"):
            continue  # ads / internal links
        sn = re.search(r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|td)>', rest, re.S)
        out.append({"title": _strip_tags(title), "url": href, "snippet": _strip_tags(sn.group(1)) if sn else ""})
    return out


def search_ddg(query: str, n: int) -> list:
    page, _ = _get(DDG_URL, data=urllib.parse.urlencode({"q": query, "kl": "wt-wt"}).encode())
    if "anomaly-modal" in page or "Unfortunately, bots use DuckDuckGo" in page:
        raise SearchError("DuckDuckGo asked for a human check")
    return parse_ddg(page)[:n]


def search_wikipedia(query: str, n: int) -> list:
    q = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query, "format": "json",
                                "srlimit": n, "utf8": 1})
    data = json.loads(_get(f"{WIKI_URL}?{q}")[0])
    base = WIKI_URL.split("/w/api.php")[0]
    return [{"title": h["title"], "url": f"{base}/wiki/{urllib.parse.quote(h['title'].replace(' ', '_'))}",
             "snippet": _strip_tags(h.get("snippet", ""))} for h in data.get("query", {}).get("search", [])]


GOOGLE_URL = os.environ.get("ORACLE_GOOGLE_URL", "https://www.googleapis.com/customsearch/v1")
BRAVE_URL = os.environ.get("ORACLE_BRAVE_URL", "https://api.search.brave.com/res/v1/web/search")
PROVIDERS = {"duckduckgo": "DuckDuckGo", "google": "Google", "brave": "Brave Search", "searxng": "SearXNG"}


def _get_json(url, headers=None, timeout=12):
    req = urllib.request.Request(url, headers={"User-Agent": "oracle-engine", "Accept": "application/json",
                                               **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read(4_000_000))
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read())
            msg = (body.get("error") or {}).get("message") if isinstance(body.get("error"), dict) else body.get("error")
        except Exception:
            msg = None
        if e.code == 429:
            raise SearchError("daily/monthly search quota used up" + (f" ({msg})" if msg else ""))
        if e.code in (401, 403):
            raise SearchError("the API key was refused" + (f" ({msg})" if msg else ""))
        raise SearchError(f"HTTP {e.code}" + (f": {msg}" if msg else ""))


# ------------------------------------------------------------------- settings

def _settings_path():
    from . import setup
    return setup.data_dir() / "search.json"


def settings() -> dict:
    """Provider choice and non-secret options (keys live in the private secrets file)."""
    try:
        d = json.loads(_settings_path().read_text())
    except Exception:
        d = {}
    keys = _keys()
    return {"provider": d.get("provider") if d.get("provider") in PROVIDERS else "duckduckgo",
            "fallback": d.get("fallback", True), "searxng_url": d.get("searxng_url", ""),
            "google_ready": bool(keys.get("google_key") and keys.get("google_cx")),
            "brave_ready": bool(keys.get("brave_key")), "google_cx": keys.get("google_cx", "")}


def _keys() -> dict:
    try:
        from .imagemodels import _secrets_path
        d = json.loads(_secrets_path().read_text())
    except Exception:
        d = {}
    env = {"google_key": os.environ.get("ORACLE_GOOGLE_API_KEY"), "google_cx": os.environ.get("ORACLE_GOOGLE_CX"),
           "brave_key": os.environ.get("ORACLE_BRAVE_API_KEY")}
    return {k: env[k] or d.get(k, "") for k in env}


def set_settings(new: dict) -> dict:
    cur = settings()
    d = {"provider": new.get("provider") if new.get("provider") in PROVIDERS else cur["provider"],
         "fallback": bool(new.get("fallback", cur["fallback"])),
         "searxng_url": str(new.get("searxng_url", cur["searxng_url"])).strip().rstrip("/")[:300]}
    if d["searxng_url"] and not re.match(r"^https?://[\w.-]+(:\d+)?(/[\w./-]*)?$", d["searxng_url"]):
        raise SearchError("the SearXNG address should look like https://search.example.com")
    p = _settings_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d))
    secrets = {k: str(new[k]).strip()[:200] for k in ("google_key", "google_cx", "brave_key") if new.get(k)}
    if secrets:
        from .imagemodels import _secrets_path
        sp = _secrets_path()
        try:
            data = json.loads(sp.read_text())
        except Exception:
            data = {}
        data.update(secrets)
        sp.write_text(json.dumps(data))
        try:
            os.chmod(sp, 0o600)
        except OSError:
            pass
    return settings()


# ------------------------------------------------------------------- key-based providers

def search_google(query: str, n: int) -> list:
    k = _keys()
    if not (k.get("google_key") and k.get("google_cx")):
        raise SearchError("add your Google API key and search engine ID in Settings → Web search")
    q = {"key": k["google_key"], "cx": k["google_cx"], "q": query, "num": max(1, min(n, 10)), "safe": "active"}
    data = _get_json(GOOGLE_URL + "?" + urllib.parse.urlencode(q))
    return [{"title": i.get("title", ""), "url": i["link"], "snippet": i.get("snippet", "")}
            for i in data.get("items", []) if i.get("link", "").startswith("http")][:n]


def search_brave(query: str, n: int) -> list:
    key = _keys().get("brave_key")
    if not key:
        raise SearchError("add your Brave Search API key in Settings → Web search")
    data = _get_json(BRAVE_URL + "?" + urllib.parse.urlencode({"q": query, "count": max(1, min(n, 20))}),
                     {"X-Subscription-Token": key})
    return [{"title": _strip_tags(r.get("title", "")), "url": r["url"], "snippet": _strip_tags(r.get("description", ""))}
            for r in (data.get("web") or {}).get("results", []) if r.get("url", "").startswith("http")][:n]


def search_searxng(query: str, n: int) -> list:
    base = settings()["searxng_url"]
    if not base:
        raise SearchError("add your SearXNG address in Settings → Web search")
    data = _get_json(base + "/search?" + urllib.parse.urlencode({"q": query, "format": "json", "safesearch": 1}))
    return [{"title": r.get("title", ""), "url": r["url"], "snippet": r.get("content", "")}
            for r in data.get("results", []) if r.get("url", "").startswith("http")][:n]


FUNCS = {"google": search_google, "brave": search_brave, "searxng": search_searxng}


def search(query: str, n: int = 6) -> tuple:
    """Returns (results, provider). Raises SearchError if every provider fails."""
    errors = []
    st = settings()
    chain = []
    if st["provider"] in FUNCS:
        chain.append((PROVIDERS[st["provider"]], FUNCS[st["provider"]]))
    if st["provider"] == "duckduckgo" or st["fallback"] or not chain:
        chain += [("DuckDuckGo", search_ddg), ("Wikipedia", search_wikipedia)]
    for name, fn in chain:
        try:
            res = fn(query, n)
            if res:
                return res, name
            errors.append(f"{name}: no results")
        except Exception as e:  # network down, blocked, changed page layout ...
            errors.append(f"{name}: {e}")
    raise SearchError("; ".join(errors))


def fallback_note(provider: str) -> str | None:
    """When the chosen provider wasn't the one that answered, say why (shown in the reasoning)."""
    st = settings()
    chosen = PROVIDERS.get(st["provider"], "DuckDuckGo")
    return None if provider == chosen else f"{chosen} didn't answer, so {provider} was used instead."


# ------------------------------------------------------------------- reading pages

_BOILERPLATE = re.compile(r"\b(cookies?|accept all|subscribe|newsletter|sign (in|up)|log ?in|all rights reserved|"
                          r"privacy policy|terms of (use|service)|advertisement|enable javascript)\b", re.I)


class _Text(HTMLParser):
    SKIP = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "button",
            "select", "template", "iframe", "figure"}
    BLOCK = {"p", "li", "h1", "h2", "h3", "h4", "tr", "pre", "blockquote", "dd", "dt", "br", "div", "section", "article"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip, self.parts, self.title, self._in_title = 0, [], "", False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self.skip:
            self.parts.append(data)


def readable_text(page: str, limit: int = PAGE_CHARS) -> str:
    p = _Text()
    try:
        p.feed(page)
    except Exception:
        pass
    lines = [re.sub(r"\s+", " ", l).strip() for l in "".join(p.parts).split("\n")]
    lines = [l for l in lines if (len(l) > 40 or (l.endswith((".", ":", "?")) and len(l) > 15))  # drop menus/crumbs
             and not (len(l) < 200 and _BOILERPLATE.search(l))]
    text = "\n".join(lines)
    return text[:limit].rsplit(" ", 1)[0] + " …" if len(text) > limit else text


def read(url: str) -> str:
    page, ctype = _get(url, timeout=8)
    if "html" not in ctype and "<html" not in page[:2000].lower():
        return page[:PAGE_CHARS] if ctype.startswith("text/") else ""
    return readable_text(page)


def research(question: str, on_status=None, n_results: int = 6, n_read: int = 3) -> dict:
    """Search, then read the top pages in parallel. Returns {provider, sources:[{n,title,url,snippet,text}]}."""
    say = on_status or (lambda m: None)
    say("searching the web")
    results, provider = search(question, n_results)
    say(f"reading {min(n_read, len(results))} of {len(results)} results from {provider}")
    sources = [dict(r, n=i + 1, text="") for i, r in enumerate(results)]
    with cf.ThreadPoolExecutor(max_workers=n_read) as pool:
        futs = {pool.submit(read, s["url"]): s for s in sources[:n_read]}
        for f in cf.as_completed(futs, timeout=20):
            try:
                futs[f]["text"] = f.result()
            except Exception:
                pass  # unreadable page: its search snippet is still used
    return {"provider": provider, "sources": sources}


def context_block(sources: list) -> str:
    parts = []
    for s in sources:
        body = s.get("text") or s.get("snippet") or ""
        parts.append(f"[{s['n']}] {s['title']}\n{s['url']}\n{body}".strip())
    return "\n\n".join(parts)


def domain(url: str) -> str:
    return urllib.parse.urlparse(url).netloc.removeprefix("www.")
