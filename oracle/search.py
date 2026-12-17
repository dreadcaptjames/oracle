"""Web search for ORACLE: find pages, read them, hand the text to the model.

Providers (no account or API key needed), tried in order:
  1. ORACLE's own meta search (SearXNG, run privately on this computer: see metasearch.py), which asks
     Google, Bing, Brave, DuckDuckGo, Startpage, Qwant, Yahoo and Wikipedia at once and merges the results
  2. DuckDuckGo's HTML results page (while SearXNG is being set up, or if it's off or failing)
  3. Wikipedia's search API (last resort)

Sturdiness:
  * searches are remembered for an hour (pages read for a day), so repeated questions and research
    follow-ups don't search again;
  * DuckDuckGo is asked at most once every 1.5 seconds; if it shows its "are you a human?" check, ORACLE
    leaves it alone for 15 minutes instead of making the block last longer.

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
SEARCH_TTL, PAGE_TTL = 3600, 86400
DDG_GAP, DDG_COOLDOWN = 1.5, 900
WIKI_URL = os.environ.get("ORACLE_WIKI_URL", "https://en.wikipedia.org/w/api.php")
MAX_PAGE_BYTES = 2_000_000
PAGE_CHARS = 6000
FULL_CHARS = 150_000   # how much of a page is kept before choosing the parts that matter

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


def search_wikipedia(query: str, n: int) -> list:
    q = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query, "format": "json",
                                "srlimit": n, "utf8": 1})
    data = json.loads(_get(f"{WIKI_URL}?{q}")[0])
    base = WIKI_URL.split("/w/api.php")[0]
    return [{"title": h["title"], "url": f"{base}/wiki/{urllib.parse.quote(h['title'].replace(' ', '_'))}",
             "snippet": _strip_tags(h.get("snippet", ""))} for h in data.get("query", {}).get("search", [])]



def search_searxng(query: str, n: int) -> list:
    from . import metasearch
    if not metasearch.base_url():
        raise SearchError("not ready yet")
    return metasearch.query(query, n)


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
    for name, fn in (("SearXNG", search_searxng), ("DuckDuckGo", search_ddg), ("Wikipedia", search_wikipedia)):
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
        elif tag in ("td", "th"):
            self.parts.append(" | ")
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


def readable_text(page: str, limit: int = PAGE_CHARS, query: str = "") -> str:
    p = _Text()
    try:
        p.feed(page)
    except Exception:
        pass
    lines = [re.sub(r"\s+", " ", l).strip(" |") for l in "".join(p.parts).split("\n")]
    # short lines are kept when they carry content ("Kyle Chandler as Hal Jordan", table rows); menus and crumbs
    # (one or two words) and cookie/sign-in boilerplate are dropped
    lines = [l for l in lines if (len(l) > 40 or len(l.split()) >= 3 or "|" in l or (len(l) > 15 and l.endswith((".", ":", "?"))))
             and not (len(l) < 200 and _BOILERPLATE.search(l))]
    return relevant("\n".join(lines)[:FULL_CHARS], query, limit)


_STOP = set("the a an and or of to in on for is are was were be what who which when where how why do does did it its "
            "this that with about from as at by me my you your can could would will should tell give list".split())


def relevant(text: str, query: str, limit: int) -> str:
    """The parts of a long page that matter for the question: its opening, then the best-matching passages in
    page order (a cast list deep in a page is found for "who plays …")."""
    if len(text) <= limit:
        return text
    if not query:
        return text[:limit].rsplit(" ", 1)[0] + " …"
    words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in _STOP and len(w) > 1}
    if re.search(r"\b(actors?|actress|cast|plays?|starring|stars?|who)\b", query, re.I):
        words |= {"cast", "starring", "stars", "as", "role", "portrays", "plays", "recurring", "main"}
    if re.search(r"\b(season|sequel|renew|next|upcoming|release|premiere|future)\b", query, re.I):
        words |= {"season", "renewed", "renewal", "premiere", "production", "filming", "announced", "release"}
    blocks, cur = [], ""
    for line in text.split("\n"):
        if len(cur) + len(line) > 900 and cur:
            blocks.append(cur)
            cur = ""
        cur += line + "\n"
    if cur:
        blocks.append(cur)
    score = lambda b: sum(1 for w in re.findall(r"[a-z0-9]+", b.lower()) if w in words) / (1 + len(b) / 900)
    chosen, used = {0}, len(blocks[0])
    for i in sorted(range(1, len(blocks)), key=lambda i: -score(blocks[i])):
        if used + len(blocks[i]) > limit:
            continue
        if score(blocks[i]) <= 0:
            break
        chosen.add(i)
        used += len(blocks[i])
    out, last = [], -1
    for i in sorted(chosen):
        if last >= 0 and i != last + 1:
            out.append("…")
        out.append(blocks[i].strip())
        last = i
    return "\n".join(out)


def read(url: str, query: str = "", limit: int = PAGE_CHARS) -> str:
    hit = _cached("page", url, PAGE_TTL)
    if hit is None:
        page, ctype = _get(url, timeout=10)
        if "html" not in ctype and "<html" not in page[:2000].lower():
            hit = page[:FULL_CHARS] if ctype.startswith("text/") else ""
        else:
            hit = readable_text(page, FULL_CHARS)
        if hit:
            _remember("page", url, hit)
    return relevant(hit or "", query, limit)


URL_IN_TEXT = re.compile(r"https?://[^\s<>\"')\]]+", re.I)


def research(question: str, on_status=None, n_results: int = 6, n_read: int = 3) -> dict:
    """Search, then read the top pages in parallel. Returns {provider, sources:[{n,title,url,snippet,text}]}."""
    say = on_status or (lambda m: None)
    say("searching the web")
    results, provider = search(question, n_results)
    if provider != "Wikipedia" and not any("wikipedia.org" in r.get("url", "") for r in results[:n_read]):
        try:  # an encyclopedia article is usually the most complete, current summary (cast, dates, seasons)
            short = " ".join(w for w in re.findall(r"[\w'-]+", question) if w.lower() not in _STOP)[:120]
            wiki = [w for w in search_wikipedia(short or question, 1) if w["url"] not in {r["url"] for r in results}]
            results = wiki[:1] + results
        except Exception:
            pass
        n_read += 1
    say(f"reading {min(n_read, len(results))} of {len(results)} results from {provider}")
    sources = [dict(r, n=i + 1, text="") for i, r in enumerate(results)]
    with cf.ThreadPoolExecutor(max_workers=n_read) as pool:
        futs = {pool.submit(read, s["url"], question): s for s in sources[:n_read]}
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
