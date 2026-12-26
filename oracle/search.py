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
WIKI_UA = "ORACLE-local-assistant/1.0 (personal research tool) python-urllib"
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
    host = urllib.parse.urlparse(url).netloc.lower()
    # Wikimedia refuses browser-looking automated requests (HTTP 429) but welcomes honestly-named tools
    ua = WIKI_UA if host.endswith(("wikipedia.org", "wikimedia.org", "wikidata.org")) else UA
    req = urllib.request.Request(url, data=data, headers={
        "User-Agent": ua, "Accept": "text/html,application/json;q=0.9,*/*;q=0.5", "Accept-Language": "en"})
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


_disk = {"db": None, "failed": False}
DISK_ROWS = 4000


def _db():
    """Searches and pages are also kept on disk, so asking again after a restart is instant (same expiry)."""
    if _disk["db"] is None and not _disk["failed"]:
        try:
            import sqlite3
            from .setup import data_dir
            d = data_dir()
            d.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(str(d / "webcache.sqlite"), check_same_thread=False, timeout=5)
            db.execute("CREATE TABLE IF NOT EXISTS c (kind TEXT, k TEXT, t REAL, v TEXT, PRIMARY KEY (kind, k))")
            db.commit()
            _disk["db"] = db
        except Exception:
            _disk["failed"] = True
    return _disk["db"]


def clear_cache() -> int:
    """Empty both the memory and disk copies; returns how many entries were dropped."""
    with _cache_lock:
        freed = len(_cache)
        _cache.clear()
        try:
            db = _db()
            if db:
                freed = max(freed, db.execute("SELECT COUNT(*) FROM c").fetchone()[0])
                db.execute("DELETE FROM c")
                db.commit()
        except Exception:
            pass
    return freed


def _cached(kind: str, key: str, ttl: int):
    with _cache_lock:
        hit = _cache.get((kind, key))
        if hit and _time.time() - hit[0] < ttl:
            return hit[1]
        try:
            db = _db()
            row = db.execute("SELECT t, v FROM c WHERE kind=? AND k=?", (kind, key)).fetchone() if db else None
        except Exception:
            row = None
    if row and _time.time() - row[0] < ttl:
        try:
            value = json.loads(row[1])
        except Exception:
            return None
        if kind == "search" and isinstance(value, list):
            value = tuple(value)
        with _cache_lock:
            _cache[(kind, key)] = (row[0], value)
        return value
    return None


def _remember(kind: str, key: str, value):
    now = _time.time()
    with _cache_lock:
        if len(_cache) > 500:  # keep memory small: drop the oldest half
            for k, _ in sorted(_cache.items(), key=lambda kv: kv[1][0])[:250]:
                _cache.pop(k, None)
        _cache[(kind, key)] = (now, value)
        try:
            db = _db()
            if db:
                db.execute("INSERT OR REPLACE INTO c VALUES (?,?,?,?)", (kind, key, now, json.dumps(value)))
                if int(now) % 50 == 0:  # now and then, drop the oldest rows
                    db.execute("DELETE FROM c WHERE rowid IN (SELECT rowid FROM c ORDER BY t DESC LIMIT -1 OFFSET ?)",
                               (DISK_ROWS,))
                db.commit()
        except Exception:
            pass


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


# ------------------------------------------------------------------- broad search (v0.59.31)
# One raw question sent to one engine misses a lot ("speculate about season 2 of Lanterns" finds nothing
# useful). So ORACLE plans a few focused queries, asks several engines (and a news feed for anything
# recent) at once, merges what they find, and reads more of the best pages.

BING_RSS = os.environ.get("ORACLE_BING_URL", "https://www.bing.com/search")
NEWS_RSS = os.environ.get("ORACLE_NEWS_URL", "https://news.google.com/rss/search")
_RECENT = re.compile(r"\b(today|tonight|yesterday|this (week|month|year|season)|latest|newest|recent(ly)?|current(ly)?|"
                     r"now|news|upcoming|new|next|announced?|renew(ed|al)?|release(d| date)?|premiere[sd]?|season \d+|"
                     r"sequel|cast(ing)?|trailer|score|election|price|stock|20\d\d|still|anymore|update[sd]?)\b", re.I)
_ASPECTS = [
    (re.compile(r"\b(cast|actors?|actress|star(s|ring)?|who plays|played by|characters?)\b", re.I), "cast"),
    (re.compile(r"\bseason\s*(\d+)\b", re.I), "season {0}"),
    (re.compile(r"\b(renew(ed|al)?|cancel+ed|next season|sequel)\b", re.I), "renewed"),
    (re.compile(r"\b(release|premiere|air|come out|coming out|launch)\w*\b", re.I), "release date"),
    (re.compile(r"\b(plot|story|ending|spoilers?|episodes?)\b", re.I), "plot episodes"),
]
_MEDIA = re.compile(r"\b(hbo|max|netflix|hulu|disney\+?|prime video|apple tv\+?|amazon|peacock|paramount\+?|"
                    r"show|series|tv|movie|film|season|episode)\b", re.I)


_NETWORKS = re.compile(r"^(hbo|max|hbo max|netflix|hulu|disney\+?|prime video|amazon|apple tv\+?|peacock|paramount\+?|"
                       r"fx|amc|showtime|starz|bbc|itv|cbs|nbc|abc|fox|cw|dc|marvel)$", re.I)


def recent(question: str) -> bool:
    """Does the question depend on what's happening now (news, upcoming seasons, latest versions ...)?"""
    return bool(_RECENT.search(question))


def _subject(question: str) -> str:
    """The thing being asked about: capitalised names (and quoted titles) first, else the content words."""
    q = URL_IN_TEXT.sub(" ", question)
    quoted = re.findall(r"[\"“]([^\"”]{2,60})[\"”]", q)
    names = []
    for m in re.finditer(r"\b[A-Z][\w&+-]*(?:\.\w+)*(?:'s)?(?:[ \t]+(?:(?:of|the|and|&)[ \t]+)?[A-Z][\w&+-]*(?:'s)?)*", q):
        n = re.sub(r"'s\b", "", m.group(0)).strip(" .")
        whole = n
        words = n.split()
        while words and words[0].lower() in _STOP | {"is", "tell", "who", "what", "does", "did", "will", "can"}:
            words = words[1:]
        n = " ".join(words)
        if not n:
            continue
        start = m.start() == 0 or re.search(r"[.!?]\s*$", q[:m.start()])
        if start and " " not in whole and not n.isupper():
            continue  # "Speculate", "Who", "Tell" ... a capital only because a sentence starts there
        if n.lower() not in _STOP | {"i", "im"}:
            names.append(n)
    picked = quoted + names
    if picked:
        out = " ".join(dict.fromkeys(picked))
    else:
        out = " ".join(w for w in re.findall(r"[\w'+-]+", q) if w.lower() not in _STOP and len(w) > 2)
    return " ".join(out.split()[:8])


def plan_queries(question: str, llm=None, today=None, limit: int = 4) -> list:
    """2-4 short web queries for a question: the subject, the subject + each aspect asked about, the year for
    anything recent. The language model refines them when it's available; the rules below always work."""
    import datetime as _dt
    year = (today or _dt.date.today()).year
    q = URL_IN_TEXT.sub(" ", question).strip()
    subj = _subject(q) or q[:80]
    # the title is the subject; a network ("HBO") only narrows it down, so it goes after the title
    parts = subj.split()
    nets = [w for w in parts if _NETWORKS.match(w)]
    core = " ".join(w for w in parts if not _NETWORKS.match(w)) or subj
    media = [m.lower() for m in _MEDIA.findall(q) if m.lower() not in ("show", "tv", "season", "episode")]
    extra = " ".join(dict.fromkeys(nets + [m for m in media if not _NETWORKS.match(m)]))[:30]
    base = f"{core} {extra}".strip()
    subj = core
    out = [base]
    for rx, tmpl in _ASPECTS:
        m = rx.search(q)
        if m:
            out.append(f"{base} {tmpl.format(*(g for g in m.groups() if g) if '{0}' in tmpl else ())}".strip())
    if recent(q):
        out.append(f"{subj} news {year}")
    if llm is not None:
        try:
            got = llm(
                "Write 3 short web search queries (3-8 words each, one per line, nothing else) that together find "
                f"the facts needed to answer this. Today is {(today or _dt.date.today()).isoformat()}; include the "
                f"year for anything recent. Name the subject exactly as written.\n\nQuestion: {q}")
            for line in (got or "").splitlines():
                line = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line).strip().strip('"')
                if 2 <= len(line.split()) <= 12 and len(line) < 100:
                    out.insert(1, line)
        except Exception:
            pass
    seen, final = set(), []
    for x in out:
        k = " ".join(x.lower().split())
        if k and k not in seen:
            seen.add(k)
            final.append(x)
    return final[:limit]


def parse_rss(page: str) -> list:
    out = []
    for item in re.findall(r"<item>(.*?)</item>", page, re.S):
        def tag(t):
            m = re.search(rf"<{t}[^>]*>(.*?)</{t}>", item, re.S)
            return html.unescape(re.sub(r"^<!\[CDATA\[|\]\]>$", "", m.group(1).strip())) if m else ""
        url = tag("link")
        if url.startswith("http"):
            out.append({"title": _strip_tags(tag("title")), "url": url, "snippet": _strip_tags(tag("description"))[:400],
                        "date": tag("pubDate")})
    return out


def search_bing(query: str, n: int) -> list:
    page, _ = _get(BING_RSS + "?" + urllib.parse.urlencode({"q": query, "format": "rss", "count": max(n, 10)}))
    return parse_rss(page)[:n]


def search_news(query: str, n: int) -> list:
    page, _ = _get(NEWS_RSS + "?" + urllib.parse.urlencode({"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}))
    res = parse_rss(page)
    for r in res:
        r["title"] = re.sub(r"\s+-\s+[^-]{2,40}$", "", r["title"])  # " - Variety" suffix
    return res[:n]


def _norm_url(u: str) -> str:
    p = urllib.parse.urlparse(u)
    host = re.sub(r"(^|\.)(www|m|mobile)\.", r"\1", p.netloc.lower())
    return (host + urllib.parse.unquote(p.path).rstrip("/")).lower()


def broad_search(queries: list, n: int = 10, news: bool = False, providers=None, subject: str = "",
                 context: str = "") -> dict:
    """Every query on every engine at once; results merged (pages several engines/queries agree on rise).
    Returns {results, provider, log:[...], queries}."""
    if providers is None:
        providers = [("SearXNG", search_searxng), ("Bing", search_bing), ("DuckDuckGo", search_ddg)]
        providers.append(("Wikipedia", search_wikipedia))
        if news:
            providers.append(("News", search_news))
    jobs = [(name, fn, q) for q in queries for name, fn in providers
            if not (name == "Wikipedia" and q is not queries[0])]  # one encyclopedia lookup is enough
    log, merged, used = [], {}, []

    def run(job):
        name, fn, q = job
        key = f"{name}:{' '.join(q.lower().split())}"
        hit = _cached("bsearch", key, SEARCH_TTL)
        if hit is not None:
            return job, hit, None
        try:
            res = fn(q, 8) or []
            _remember("bsearch", key, res)
            return job, res, None
        except Exception as e:
            return job, [], e

    with cf.ThreadPoolExecutor(max_workers=min(12, len(jobs) or 1)) as pool:
        for (name, fn, q), res, err in pool.map(run, jobs):
            log.append(f"{name} · “{q}”: " + (f"failed ({str(err)[:60]})" if err else f"{len(res)} results"))
            if res and name not in used:
                used.append(name)
            for rank, r in enumerate(res):
                r = dict(r, url=re.sub(r"://(\w+)\.m\.wikipedia\.org", r"://\1.wikipedia.org", r["url"]))
                k = _norm_url(r["url"])
                if not k:
                    continue
                score = 1.0 / (rank + 1) + (0.6 if name == "News" else 0) + (1.2 if "wikipedia.org" in k else 0)
                if k in merged:
                    merged[k]["score"] += score + 0.5
                    if len(r.get("snippet", "")) > len(merged[k].get("snippet", "")):
                        merged[k]["snippet"] = r["snippet"]
                else:
                    merged[k] = dict(r, score=score, via=name)
    core = [w.lower() for w in re.findall(r"[\w'+-]+", subject or "") if w.lower() not in _STOP and len(w) > 1]
    for r in merged.values():
        title = (r.get("title", "") + " " + r["url"]).lower()
        hits = sum(w in title for w in core)
        if core:
            r["score"] += 0.8 * hits + (1.5 if hits == len(core) else 0) - (1.5 if not hits else 0)
        if "wikipedia.org" in r["url"] and not hits and core:
            r["score"] -= 1.2  # an encyclopedia page about something else
        ctx = [w.lower() for w in context.split()]
        if ctx:  # "Lanterns" the TV series, not lanterns for the garden
            blob = title + " " + r.get("snippet", "").lower()
            r["score"] += 1.0 if any(re.search(rf"\b{re.escape(w)}\b", blob) for w in ctx) else -2.0
        if urllib.parse.urlparse(r["url"]).path in ("", "/"):
            r["score"] -= 1.0  # a site's front page says nothing specific
    results = sorted(merged.values(), key=lambda r: -r["score"])[:n]
    if not results:
        raise SearchError("; ".join(log) or "no search engines answered")
    return {"results": results, "provider": " + ".join(used), "log": log, "queries": list(queries)}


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


@__import__("oracle.perf", fromlist=["x"]).timed("web search")
def research(question: str, on_status=None, n_results: int = 6, n_read: int = 3, queries=None,
             llm=None) -> dict:
    """Plan focused queries, search several engines at once, then read the best pages in parallel.
    Returns {provider, sources:[{n,title,url,snippet,text}], queries, log}."""
    say = on_status or (lambda m: None)
    queries = queries or plan_queries(question, llm)
    say("searching the web: " + " · ".join(f"“{q}”" for q in queries))
    subj = " ".join(w for w in _subject(question).split() if not _NETWORKS.match(w))
    ctx = " ".join(dict.fromkeys(m.lower() for m in _MEDIA.findall(question)))
    if ctx:
        ctx += " tv television episode episodes cast season streaming"
    from . import directsources
    with cf.ThreadPoolExecutor(max_workers=1) as bg:
        direct_f = bg.submit(directsources.lookup, question, subj)
        try:
            found = broad_search(queries, max(n_results, 10), news=recent(question), subject=subj, context=ctx)
        except SearchError as e:  # every engine failed: the direct sources may still answer
            found = {"results": [], "provider": "", "log": [str(e)]}
        try:
            direct = direct_f.result(timeout=20)
        except Exception:
            direct = []
    if direct:
        have = {_norm_url(d["url"]) for d in direct}
        found["results"] = [r for r in found["results"] if _norm_url(r["url"]) not in have]
        names = list(dict.fromkeys(d["via"] for d in direct))
        found["provider"] = " + ".join([p for p in [found["provider"]] if p] + names)
        found["log"].append("Direct sources: " + ", ".join(f"{d['via']} · {d['title'][:50]}" for d in direct))
    elif not found["results"]:
        raise SearchError("; ".join(found["log"]))
    results, provider = found["results"], found["provider"]
    n_read = max(n_read, 4)
    say(f"reading {min(n_read, len(results))} of {len(results)} results from {provider}")
    sources = [dict(d, n=i + 1) for i, d in enumerate(direct)]
    sources += [dict(r, n=len(sources) + i + 1, text="") for i, r in enumerate(results)]
    with cf.ThreadPoolExecutor(max_workers=n_read) as pool:
        # news.google.com links only redirect in a browser: their headline and summary are used as they are
        readable = [s for s in sources if not s["text"] and "news.google.com" not in s["url"]][:n_read + 3]
        futs = {pool.submit(read, s["url"], question): s for s in readable}
        try:
            for f in cf.as_completed(futs, timeout=25):
                try:
                    futs[f]["text"] = f.result()
                except Exception:
                    pass  # unreadable page: its search snippet is still used
        except cf.TimeoutError:
            pass
    # keep the pages that were read, and every snippet, but no more than n_read full pages
    got = [s for s in sources if s["text"] and not s.get("via") in directsources.NAMES]
    for s in got[n_read:]:
        s["text"] = ""
    return {"provider": provider, "sources": sources, "queries": queries, "log": found["log"]}


def context_block(sources: list) -> str:
    parts = []
    for s in sources:
        body = s.get("text") or s.get("snippet") or ""
        parts.append(f"[{s['n']}] {s['title']}\n{s['url']}\n{body}".strip())
    return "\n\n".join(parts)


def domain(url: str) -> str:
    return urllib.parse.urlparse(url).netloc.removeprefix("www.")
