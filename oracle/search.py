"""Web search for ORACLE: find pages, read them, hand the text to the model.

Providers (no account or API key needed), tried in order:
  1. DuckDuckGo's HTML results page (the main engine)
  2. Mojeek's results page: a general web search with its own independent index, used when DuckDuckGo
     fails, finds nothing, or is cooling down after asking for a human check
  3. Wikipedia's search API (last resort)

Sturdiness:
  * searches are remembered for an hour (pages read for a day), so repeated questions and research
    follow-ups don't search again;
  * DuckDuckGo is asked at most once every 1.5 seconds; if it shows its "are you a human?" check, ORACLE
    leaves it alone for 15 minutes and uses Mojeek meanwhile, instead of making the block last longer.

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
import urllib.parse
import urllib.request
from html.parser import HTMLParser

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 ORACLE/0.5")
DDG_URL = os.environ.get("ORACLE_DDG_URL", "https://html.duckduckgo.com/html/")
MOJEEK_URL = os.environ.get("ORACLE_MOJEEK_URL", "https://www.mojeek.com/search")
SEARCH_TTL, PAGE_TTL = 3600, 86400
DDG_GAP, DDG_COOLDOWN = 1.5, 900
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


import threading as _threading
import time as _time

_pace = {"last": 0.0, "cool_until": 0.0}
_pace_lock = _threading.Lock()


def search_ddg(query: str, n: int) -> list:
    with _pace_lock:
        now = _time.time()
        if now < _pace["cool_until"]:
            raise SearchError(f"DuckDuckGo is cooling down for {int(_pace['cool_until'] - now) // 60 + 1} more min")
        wait = _pace["last"] + DDG_GAP - now
        if wait > 0:
            _time.sleep(wait)
        _pace["last"] = _time.time()
    page, _ = _get(DDG_URL, data=urllib.parse.urlencode({"q": query, "kl": "wt-wt"}).encode())
    if "anomaly-modal" in page or "Unfortunately, bots use DuckDuckGo" in page or "challenge-form" in page:
        _pace["cool_until"] = _time.time() + DDG_COOLDOWN  # back off instead of making the block last longer
        raise SearchError("DuckDuckGo asked for a human check (resting it for 15 minutes)")
    return parse_ddg(page)[:n]


def parse_mojeek(page: str) -> list:
    """Results from Mojeek's results page: [{title, url, snippet}]. Each result has a heading link (class "title")
    and a snippet paragraph (class "s"); a looser pass over heading links covers small layout changes."""
    out, seen = [], set()
    blocks = re.split(r"<li\b", page)
    for b in blocks[1:]:
        a = re.search(r'<a[^>]+class="[^"]*\btitle\b[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', b, re.S) or \
            re.search(r'<h[23][^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', b, re.S)
        if not a:
            continue
        url = html.unescape(a.group(1))
        if not url.startswith("http") or "mojeek.com" in urllib.parse.urlparse(url).netloc or url in seen:
            continue
        sn = re.search(r'<p[^>]+class="[^"]*\bs\b[^"]*"[^>]*>(.*?)</p>', b, re.S)
        seen.add(url)
        out.append({"title": _strip_tags(a.group(2)), "url": url, "snippet": _strip_tags(sn.group(1)) if sn else ""})
    return out


def search_mojeek(query: str, n: int) -> list:
    page, _ = _get(f"{MOJEEK_URL}?{urllib.parse.urlencode({'q': query})}")
    if re.search(r"(?i)captcha|automated queries|access denied", page[:20000]) and "class=\"title\"" not in page:
        raise SearchError("Mojeek refused the search")
    return parse_mojeek(page)[:n]


def search_wikipedia(query: str, n: int) -> list:
    q = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query, "format": "json",
                                "srlimit": n, "utf8": 1})
    data = json.loads(_get(f"{WIKI_URL}?{q}")[0])
    base = WIKI_URL.split("/w/api.php")[0]
    return [{"title": h["title"], "url": f"{base}/wiki/{urllib.parse.quote(h['title'].replace(' ', '_'))}",
             "snippet": _strip_tags(h.get("snippet", ""))} for h in data.get("query", {}).get("search", [])]


_cache: dict = {}
_cache_lock = _threading.Lock()


def _cached(kind: str, key: str, ttl: int):
    with _cache_lock:
        hit = _cache.get((kind, key))
        if hit and _time.time() - hit[0] < ttl:
            return hit[1]
    return None


def _remember(kind: str, key: str, value):
    with _cache_lock:
        if len(_cache) > 500:  # keep memory small: drop the oldest half
            for k, _ in sorted(_cache.items(), key=lambda kv: kv[1][0])[:250]:
                _cache.pop(k, None)
        _cache[(kind, key)] = (_time.time(), value)


def search(query: str, n: int = 6) -> tuple:
    """Returns (results, provider). Raises SearchError if every provider fails."""
    key = f"{n}:{' '.join(query.lower().split())}"
    hit = _cached("search", key, SEARCH_TTL)
    if hit:
        return hit
    errors = []
    for name, fn in (("DuckDuckGo", search_ddg), ("Mojeek", search_mojeek), ("Wikipedia", search_wikipedia)):
        try:
            res = fn(query, n)
            if res:
                _remember("search", key, (res, name))
                return res, name
            errors.append(f"{name}: no results")
        except Exception as e:  # network down, blocked, changed page layout ...
            errors.append(f"{name}: {e}")
    raise SearchError("; ".join(errors))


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
    hit = _cached("page", url, PAGE_TTL)
    if hit is not None:
        return hit
    page, ctype = _get(url, timeout=8)
    if "html" not in ctype and "<html" not in page[:2000].lower():
        text = page[:PAGE_CHARS] if ctype.startswith("text/") else ""
    else:
        text = readable_text(page)
    if text:
        _remember("page", url, text)
    return text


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
