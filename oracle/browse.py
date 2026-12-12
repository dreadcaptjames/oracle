"""Browse: go to a website and find what was asked, returning direct links.

  "go to Civitai and find a good model for comic book characters"
  "on Hugging Face, find a small model for transcribing speech"
  "/browse store.steampowered.com co-op horror games under $20"

1. The request is understood: which site, what to find, what "good" means there.
2. Sites with a public search service are searched directly, with several phrasings, which returns real
   listings with their numbers (downloads, ratings, stars, base model): Civitai, Hugging Face, GitHub, Reddit,
   Steam. Any other site is browsed like a person would: its search page and the web's results for that site
   are read, and the most promising links are followed (up to about 8 pages). Pages that only show content after
   running scripts are rendered in a hidden browser (installed the first time it's needed).
3. The candidates are ranked against the request and the answer gives the best ones with direct links.
"""
from __future__ import annotations

import json
import re
import urllib.parse

from .core import Answer

SITES = {  # name or domain → (canonical name, home)
    "civitai": ("Civitai", "https://civitai.com"), "civitai.com": ("Civitai", "https://civitai.com"),
    "hugging face": ("Hugging Face", "https://huggingface.co"), "huggingface": ("Hugging Face", "https://huggingface.co"),
    "huggingface.co": ("Hugging Face", "https://huggingface.co"), "github": ("GitHub", "https://github.com"),
    "github.com": ("GitHub", "https://github.com"), "reddit": ("Reddit", "https://www.reddit.com"),
    "reddit.com": ("Reddit", "https://www.reddit.com"), "steam": ("Steam", "https://store.steampowered.com"),
    "store.steampowered.com": ("Steam", "https://store.steampowered.com"),
}
_BROWSE = re.compile(r"\b(?:go to|go on|visit|browse|open|check|look (?:on|at|through)|search(?: on)?|on|over at|from)\s+"
                     r"(?:the\s+)?(?:website\s+|site\s+)?(?P<site>civitai(?:\.com)?|hugging ?face(?:\.co)?|github(?:\.com)?|"
                     r"reddit(?:\.com)?|steam|(?:[a-z0-9-]+\.)+[a-z]{2,})\b", re.I)
_FIND = re.compile(r"\b(find|look for|search for|get|show|give|recommend|pick|suggest|list|best|good|top)\b", re.I)


_URL = re.compile(r"https?://[^\s<>\"')]+", re.I)
_NAMED = [  # a site named in words: "look up the Wacom website and …", "look up ArtStation and browse it"
    re.compile(r"\b(?:look up|find|go to|go on|open|visit|browse|check out|pull up|head to)\s+(?:the\s+)?(?:official\s+)?"
               r"(?P<name>[\w&'+ .-]{2,60}?)\s+(?:official\s+)?(?:website|web ?site|site|homepage|home page|web ?page|online "
               r"store|store|shop)\b", re.I),
    re.compile(r"\blook up\s+(?:the\s+)?(?P<name>[\w&'+ .-]{2,60}?)\s+(?:and|then|,)\s+(?:then\s+)?(?:browse|find|look|"
               r"search|see|check|get|show|tell)", re.I),
    re.compile(r"\bbrowse\s+(?:the\s+)?(?P<name>[A-Z][\w&'+.-]{1,40}(?:\s+[A-Z][\w&'+.-]{1,40}){0,3})\b(?!\.)"),
]


def wants_browse(question: str) -> bool:
    q = question or ""
    m = _BROWSE.search(q)
    if m and _FIND.search(q[m.end():] + " " + q[:m.start()]):
        return True
    if re.search(r"\b(browse|go to|visit|open|look (?:at|through))\s+https?://", q, re.I):
        return True
    return any(p.search(q) for p in _NAMED)


def named_site(question: str) -> str | None:
    """The site's name when it's given in words ('the Wacom website' -> 'Wacom')."""
    for p in _NAMED:
        m = p.search(question or "")
        if m:
            name = re.sub(r"^(?:the|a|an|their|its)\s+", "", m.group("name").strip(" .,"), flags=re.I)
            if name and name.lower() not in ("it", "this", "that", "web", "internet", "site"):
                return name
    return None


def resolve_site(name: str) -> tuple:
    """(name, home url, domain) for a site named in words, found with a web search for its official site."""
    key = name.lower().strip()
    if key in SITES or key.replace(" ", "") in SITES:
        n, home = SITES.get(key) or SITES[key.replace(" ", "")]
        return n, home, urllib.parse.urlsplit(home).hostname
    if re.fullmatch(r"(?:[a-z0-9-]+\.)+[a-z]{2,}", key):
        return key, "https://" + key, key
    from . import search
    res, _ = search.search(f"{name} official website", 8)
    words = [w for w in re.findall(r"[a-z0-9]+", key) if len(w) > 2] or [key]
    skip = ("wikipedia.org", "facebook.com", "twitter.com", "x.com", "instagram.com", "linkedin.com", "youtube.com",
            "reddit.com", "amazon.", "yelp.com", "tripadvisor.")
    for r in res:  # the first result whose address carries the name, else the first that isn't a directory
        host = (urllib.parse.urlsplit(r["url"]).hostname or "").lower()
        if host and not any(s in host for s in skip) and any(w in host.replace("-", "") for w in words):
            return name, f"https://{host}", host
    for r in res:
        host = (urllib.parse.urlsplit(r["url"]).hostname or "").lower()
        if host and not any(s in host for s in skip):
            return name, f"https://{host}", host
    return None, None, None


def site_of(question: str) -> tuple:
    """(name, home url, domain) of the site in the request, or (None, None, None)."""
    m = _BROWSE.search(question or "")
    if not m:
        return None, None, None
    s = m.group("site").lower().replace(" ", "")
    s = "hugging face" if s.startswith("huggingface") and s not in SITES else s
    if s in SITES:
        name, home = SITES[s]
    else:
        name, home = s, "https://" + s
    return name, home, urllib.parse.urlsplit(home).hostname


def _get_json(url: str, timeout: int = 20):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "ORACLE/1.0 (local assistant)", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# ---------------------------------------------------------------- sites with a public search service

def civitai(query: str, kind: str | None = None) -> list:
    """Civitai models: [{title, url, stats, about}]. kind: Checkpoint, LORA, TextualInversion… (None: any)."""
    p = {"query": query, "limit": 20, "sort": "Highest Rated",
         "nsfw": "true" if __import__("oracle.adult", fromlist=["x"]).enabled() else "false"}
    if kind:
        p["types"] = kind
    try:
        data = _get_json("https://civitai.com/api/v1/models?" + urllib.parse.urlencode(p))
    except Exception:  # if Civitai rejects an option, search with just the words
        data = _get_json("https://civitai.com/api/v1/models?" + urllib.parse.urlencode({"query": query, "limit": 20}))
    out = []
    for m in data.get("items", []):
        st = m.get("stats") or {}
        v = (m.get("modelVersions") or [{}])[0]
        out.append({"title": m.get("name", ""), "url": f"https://civitai.com/models/{m.get('id')}",
                    "stats": {"type": m.get("type"), "base model": v.get("baseModel"),
                              "downloads": st.get("downloadCount"), "rating": st.get("rating"),
                              "likes": st.get("thumbsUpCount"), "creator": (m.get("creator") or {}).get("username")},
                    "about": ", ".join((m.get("tags") or [])[:12])})
    return out


def huggingface(query: str, kind: str | None = None) -> list:
    data = _get_json("https://huggingface.co/api/models?" + urllib.parse.urlencode(
        {"search": query, "sort": "downloads", "direction": -1, "limit": 20}))
    return [{"title": m.get("id", ""), "url": f"https://huggingface.co/{m.get('id')}",
             "stats": {"task": m.get("pipeline_tag"), "downloads": m.get("downloads"), "likes": m.get("likes")},
             "about": ", ".join((m.get("tags") or [])[:12])} for m in data]


def github(query: str, kind: str | None = None) -> list:
    data = _get_json("https://api.github.com/search/repositories?" + urllib.parse.urlencode(
        {"q": query, "sort": "stars", "per_page": 20}))
    return [{"title": r.get("full_name", ""), "url": r.get("html_url"),
             "stats": {"stars": r.get("stargazers_count"), "language": r.get("language"),
                       "updated": (r.get("pushed_at") or "")[:10]},
             "about": r.get("description") or ""} for r in data.get("items", [])]


def reddit(query: str, kind: str | None = None) -> list:
    data = _get_json("https://www.reddit.com/search.json?" + urllib.parse.urlencode(
        {"q": query, "sort": "relevance", "limit": 20, "t": "year"}))
    out = []
    for c in (data.get("data") or {}).get("children", []):
        d = c.get("data") or {}
        out.append({"title": d.get("title", ""), "url": "https://www.reddit.com" + d.get("permalink", ""),
                    "stats": {"subreddit": d.get("subreddit_name_prefixed"), "score": d.get("score"),
                              "comments": d.get("num_comments")}, "about": (d.get("selftext") or "")[:400]})
    return out


def steam(query: str, kind: str | None = None) -> list:
    data = _get_json("https://store.steampowered.com/api/storesearch/?" + urllib.parse.urlencode(
        {"term": query, "cc": "us", "l": "english"}))
    out = []
    for g in data.get("items", []):
        price = (g.get("price") or {}).get("final")
        out.append({"title": g.get("name", ""), "url": f"https://store.steampowered.com/app/{g.get('id')}",
                    "stats": {"price": f"${price / 100:.2f}" if isinstance(price, int) else "free / not listed",
                              "metascore": g.get("metascore") or None}, "about": ""})
    return out


ADAPTERS = {"Civitai": civitai, "Hugging Face": huggingface, "GitHub": github, "Reddit": reddit, "Steam": steam}


# ---------------------------------------------------------------- any other site

def read_page(url: str, render: bool = True) -> dict:
    """{url, title, text, links: [(text, url)]} of a page; rendered in a hidden browser if it's script-only."""
    from . import search
    page, ctype = search._get(url, timeout=12)
    title = re.search(r"<title[^>]*>(.*?)</title>", page, re.S | re.I)
    text = search.readable_text(page, 6000)
    if render and len(text) < 400 and "html" in ctype:
        try:
            page = render_page(url)
            text = search.readable_text(page, 6000)
        except Exception:
            pass
    links, seen = [], set()
    for href, label in re.findall(r'<a[^>]+href="([^"#]+)"[^>]*>(.*?)</a>', page, re.S | re.I):
        u = urllib.parse.urljoin(url, href.strip())
        lab = re.sub(r"<[^>]+>|\s+", " ", label).strip()[:100]
        if u.startswith("http") and u not in seen and lab:
            seen.add(u)
            links.append((lab, u))
    return {"url": url, "title": re.sub(r"\s+", " ", title.group(1)).strip() if title else url, "text": text,
            "links": links[:150]}


RENDER_WORKER = r'''
import json, sys
job = json.load(open(sys.argv[1], encoding="utf-8"))
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36")
    pg.goto(job["url"], wait_until="domcontentloaded", timeout=30000)
    pg.wait_for_timeout(2500)
    open(job["out"], "w", encoding="utf-8").write(pg.content())
    b.close()
'''


def _ensure_browser(progress=None):
    """The hidden Chromium the page renderer uses (installed once, ~150 MB)."""
    import time
    from . import songgen
    py = songgen.ensure_python(progress)
    stamp = songgen.env_dir() / "browser.json"
    if not stamp.exists():
        songgen._pip(py, ["playwright>=1.40"], progress, "installing the page renderer (one time)")
        import subprocess
        subprocess.run([str(py), "-m", "playwright", "install", "chromium"], check=True, capture_output=True,
                       timeout=1800)
        stamp.write_text(json.dumps({"when": time.time()}))
    return py


SHOT_WORKER = r'''
import json, sys
job = json.load(open(sys.argv[1], encoding="utf-8"))
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1440, "height": 900},
                    user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36")
    pg.goto(job["url"], wait_until="domcontentloaded", timeout=30000)
    pg.wait_for_timeout(2500)
    pg.screenshot(path=job["out"])
    b.close()
'''


def screenshot(url: str, out, progress=None):
    """A 1440×900 screenshot of the page's first screen (the taste engine studies websites from these)."""
    from . import enhance
    _ensure_browser(progress)
    enhance._run_worker(SHOT_WORKER, "screenshot", {"url": url, "out": str(out)}, progress, "photographing the page")
    from pathlib import Path
    if not Path(out).is_file():
        raise RuntimeError("the page couldn't be photographed")
    return out


def render_page(url: str, progress=None) -> str:
    """The page's HTML after its scripts ran, from a hidden Chromium (installed once, ~150 MB)."""
    import time
    from . import enhance, imagegen
    _ensure_browser(progress)
    out = imagegen.images_dir() / "work" / f"page-{time.time_ns()}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    enhance._run_worker(RENDER_WORKER, "render", {"url": url, "out": str(out)}, progress, "opening the page")
    try:
        return out.read_text("utf-8", "replace")
    finally:
        out.unlink(missing_ok=True)


NAV_SYSTEM = """You are browsing a website for the user. You see the current page's text and its links. Reply with JSON
only, one of:
{"open": "a URL from the links (or a search URL on this site)", "why": "..."}
{"enough": true}   when you've seen enough good candidates to answer
Prefer the site's own search results and the detail pages of promising items. Never leave the site."""


class BrowseSolver:
    name = "browse"

    def __init__(self, llm=None, model=None):
        self.llm, self.model = llm, model

    def _llm_json(self, prompt, system, default):
        if self.llm is None:
            return default
        try:
            raw = self.llm.generate(prompt, system=system, temperature=0.2, model=self.model)
            m = re.search(r"\{.*\}", raw, re.S)
            return json.loads(m.group(0)) if m else default
        except Exception:
            return default

    def plan(self, question: str, say=None) -> dict:
        start_url = None
        u = _URL.search(question or "")
        if u:  # "browse https://example.com/shop and find …": start right there
            start_url = u.group(0).rstrip(".,")
            host = urllib.parse.urlsplit(start_url).hostname or ""
            name, home, domain = SITES.get(host, (host, None))[0], f"https://{host}", host
        else:
            name, home, domain = site_of(question)
        if not name or (named_site(question) and not _BROWSE.search(question or "")):
            nm = named_site(question)
            if nm:
                (say or (lambda m: None))(f"looking up the {nm} website")
                try:
                    r = resolve_site(nm)
                except Exception:
                    r = (None, None, None)
                if r[0]:
                    name, home, domain = r
        goal = re.sub(_BROWSE.pattern, "", question, flags=re.I).strip(" ,.and") or question
        p = self._llm_json(f"Site: {name}\nRequest: {question}", 'Plan a search of this site. Reply with JSON only: '
                           '{"goal": "what the user wants, precisely", "queries": ["2-4 short search phrases for the '
                           'site\'s own search box"], "kind": "for Civitai: Checkpoint, LORA or \\"\\" (any); else \\"\\"", '
                           '"good_means": "how to judge quality on this site (e.g. rating, downloads, recent, base model)"}',
                           {})
        queries = [str(q) for q in p.get("queries") or [] if str(q).strip()][:4]
        if not queries:
            words = re.sub(r"\b(find|look for|search for|get|show|give|me|a|an|the|good|best|some|link|links|to it|"
                           r"and|please|model|models|for)\b", " ", goal, flags=re.I)
            queries = [" ".join(words.split()[:5]) or goal[:60]]
        if not _FIND.search(re.sub(r"\b(?:find|look up)\b.{0,40}?\b(?:website|site)\b", "", question, flags=re.I)) and not p.get("goal"):
            goal = "an overview of what this site offers: its main sections, what's notable, and where to start"
        return {"site": name, "home": home, "domain": domain, "goal": p.get("goal") or goal, "queries": queries,
                "start": start_url,
                "kind": (p.get("kind") or None) if name == "Civitai" else None,
                "good_means": p.get("good_means") or "relevance, popularity and ratings"}

    def solve(self, question: str, on_status=None) -> Answer:
        say = on_status or (lambda m: None)
        plan = self.plan(question, say)
        if not plan["site"]:
            return Answer("Which website should I look on? Say it like “go to civitai.com and find …”.", "browse", 0.0,
                          [], meta={"kind": "unknown"})
        trace = [f"Site: {plan['site']} · looking for: {plan['goal']}", "Searches: " + "; ".join(plan["queries"])]
        cands = []
        adapter = ADAPTERS.get(plan["site"])
        if adapter:
            for q in plan["queries"]:
                say(f"searching {plan['site']} for “{q}”")
                try:
                    cands += adapter(q, plan["kind"])
                except Exception as e:
                    trace.append(f"{plan['site']} search failed for “{q}”: {e}")
            if not cands and plan["kind"]:  # the type filter may have been too strict
                try:
                    cands += adapter(plan["queries"][0], None)
                except Exception:
                    pass
        if not cands:
            cands = self._browse(plan, say, trace)
        seen, uniq = set(), []
        for c in cands:
            if c.get("url") and c["url"] not in seen:
                seen.add(c["url"])
                uniq.append(c)
        if not uniq:
            return Answer(f"I couldn't find anything on {plan['site']} for that. The site may be unreachable, or it "
                          "may need a sign-in to show results.", "browse", 0.1, trace, meta={"kind": "unknown"})
        trace.append(f"Found {len(uniq)} candidates.")
        return self._answer(question, plan, uniq[:40], trace, say)

    def _browse(self, plan, say, trace) -> list:
        """Generic browsing: the site's search page + the web's results for the site, then follow links."""
        from . import search
        domain = plan["domain"]
        pages, cands = [], []
        start = ([plan["start"]] if plan.get("start") else []) + [plan["home"],
                 f"{plan['home']}/search?q={urllib.parse.quote(plan['queries'][0])}"]
        try:
            res, _ = search.search(f"site:{domain} {plan['queries'][0]}", 8)
            cands += [{"title": r["title"], "url": r["url"], "stats": {}, "about": r.get("snippet", "")}
                      for r in res if domain in (urllib.parse.urlsplit(r["url"]).hostname or "")]
            start += [c["url"] for c in cands[:2]]
        except Exception as e:
            trace.append(f"Web search for the site failed: {e}")
        queue, visited = list(start), set()
        while queue and len(visited) < 8:
            url = queue.pop(0)
            if url in visited or domain not in (urllib.parse.urlsplit(url).hostname or ""):
                continue
            visited.add(url)
            say(f"reading {url[:90]}")
            try:
                pg = read_page(url)
            except Exception:
                continue
            pages.append(pg)
            cands.append({"title": pg["title"], "url": url, "stats": {}, "about": pg["text"][:1500]})
            if self.llm is None:
                continue
            links = "\n".join(f"- {t}: {u}" for t, u in pg["links"]
                              if domain in (urllib.parse.urlsplit(u).hostname or ""))[:6000]
            nxt = self._llm_json(f"Looking for: {plan['goal']}\n\nPage: {pg['title']} ({url})\n{pg['text'][:3000]}"
                                 f"\n\nLinks:\n{links}", NAV_SYSTEM, {"enough": True})
            if nxt.get("enough"):
                break
            if isinstance(nxt.get("open"), str):
                queue.insert(0, urllib.parse.urljoin(url, nxt["open"]))
        trace.append(f"Browsed {len(visited)} page(s) on {domain}.")
        return cands

    def _answer(self, question, plan, cands, trace, say) -> Answer:
        listing = "\n".join(f"[{i}] {c['title']} — {c['url']}\n    " +
                            ", ".join(f"{k}: {v}" for k, v in c["stats"].items() if v not in (None, "")) +
                            (f"\n    {c['about'][:600]}" if c.get("about") else "") for i, c in enumerate(cands, 1))
        sources = [{"n": i, "title": c["title"], "url": c["url"]} for i, c in enumerate(cands, 1)]
        if self.llm is None:
            top = sorted(cands, key=lambda c: -(c["stats"].get("downloads") or c["stats"].get("stars") or 0))[:5]
            body = "\n".join(f"- [{c['title']}]({c['url']})" + (" — " + ", ".join(f"{k} {v}" for k, v in c["stats"].items()
                                                                               if v not in (None, "")) if c["stats"] else "")
                             for c in top)
            return Answer(f"Here's what I found on {plan['site']}:\n\n{body}", "browse", 0.6, trace, format="markdown",
                          meta={"kind": "sourced", "sources": sources, "cited": []})
        say("comparing what I found")
        text = self.llm.generate(
            f"The user asked: {question}\nWhat they want: {plan['goal']}\nOn {plan['site']}, judge quality by: "
            f"{plan['good_means']}\n\nCandidates found on the site:\n{listing}",
            system="Pick the best 1-5 candidates for the user's request from the list (never invent items or links). "
                   "For each give: the name as a Markdown link to its exact URL, one or two sentences on why it fits, "
                   "and the key numbers shown (downloads, rating, base model, stars, price...). Put the single best "
                   "pick first and say it's the top pick. Mention anything to check (licence, base model, NSFW). "
                   "Cite candidates as [n]. Be concise.", temperature=0.3, model=self.model)
        cited = sorted({int(x) for x in re.findall(r"\[(\d+)\]", text) if 0 < int(x) <= len(cands)})
        known = {c["url"] for c in cands}
        for u in set(re.findall(r"\]\((https?://[^)\s]+)\)", text)):  # links must be ones that were really found
            if u not in known:
                text = text.replace(f"]({u})", "]")
                trace.append(f"Removed a link that wasn't among the results: {u}")
        return Answer(text.strip(), f"browse:{self.model}", 0.8, trace, format="markdown",
                      meta={"kind": "sourced", "sources": sources, "cited": cited})
