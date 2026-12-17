"""Direct sources: go straight to sites that publish the facts, no search engine in between.

Search engines are only needed to discover pages nobody knows the address of. For many questions ORACLE
already knows where the answer lives:
  * TV shows: TVmaze's free public API (cast, characters, seasons, episodes, air dates, next episode,
    network, status) - no account or key;
  * entertainment news: the RSS feeds of Variety, Deadline and The Hollywood Reporter;
  * general news: BBC News and NPR feeds.
These are asked alongside the search engines; when the engines block ORACLE, these still answer.
Only the subject's name is sent (to TVmaze); the news feeds are fetched whole and filtered here.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import re
import urllib.parse

from . import search

TVMAZE = "https://api.tvmaze.com"
ENTERTAINMENT_FEEDS = [("Variety", "https://variety.com/feed/"),
                       ("Deadline", "https://deadline.com/feed/"),
                       ("The Hollywood Reporter", "https://www.hollywoodreporter.com/feed/")]
NEWS_FEEDS = [("BBC News", "https://feeds.bbci.co.uk/news/rss.xml"),
              ("NPR", "https://feeds.npr.org/1001/rss.xml")]
_TV = re.compile(r"\b(show|series|tv|season|episodes?|sitcom|miniseries|hbo|netflix|hulu|disney|prime video|"
                 r"apple tv|peacock|paramount|showrunner|renew(ed|al)?|cast)\b", re.I)


def is_tv(question: str) -> bool:
    return bool(_TV.search(question))


def _json(url):
    return json.loads(search._get(url, timeout=8)[0])


def tvmaze(subject: str) -> dict | None:
    """One show's facts as a source, or None if TVmaze doesn't know it."""
    q = urllib.parse.urlencode({"q": subject})
    try:
        show = _json(f"{TVMAZE}/singlesearch/shows?{q}&embed[]=cast&embed[]=seasons&embed[]=nextepisode"
                     f"&embed[]=previousepisode")
    except Exception:
        return None
    if not show or not show.get("name"):
        return None
    words = [w for w in re.findall(r"\w+", subject.lower()) if len(w) > 2]
    if words and not any(w in show["name"].lower() for w in words):
        return None  # TVmaze's closest match is a different show
    emb = show.get("_embedded", {})
    net = (show.get("network") or show.get("webChannel") or {}).get("name", "")
    lines = [f"{show['name']} — TV series" + (f" on {net}" if net else ""),
             f"Status: {show.get('status', '?')}. Premiered: {show.get('premiered') or '?'}."
             + (f" Ended: {show['ended']}." if show.get("ended") else ""),
             "Genres: " + ", ".join(show.get("genres") or []) if show.get("genres") else ""]
    summary = search._strip_tags(show.get("summary") or "")
    if summary:
        lines.append("Summary: " + summary)
    cast = emb.get("cast") or []
    if cast:
        lines.append("Cast (actor as character):")
        lines += [f"  {c['person']['name']} as {(c.get('character') or {}).get('name', '?')}" for c in cast[:25]]
    seasons = emb.get("seasons") or []
    if seasons:
        lines.append(f"Seasons listed: {len(seasons)}")
        lines += [f"  Season {s['number']}: {s.get('episodeOrder') or '?'} episodes, "
                  f"{s.get('premiereDate') or 'date not announced'} to {s.get('endDate') or '?'}" for s in seasons]
    for key, label in (("previousepisode", "Latest aired episode"), ("nextepisode", "Next episode")):
        e = emb.get(key)
        if e:
            lines.append(f"{label}: S{e.get('season')}E{e.get('number')} “{e.get('name')}” on {e.get('airdate')}")
    return {"title": f"{show['name']} (TVmaze show database)", "url": show.get("url") or f"{TVMAZE}/shows/{show['id']}",
            "snippet": summary[:300], "text": "\n".join(l for l in lines if l), "via": "TVmaze"}


def feed_items(feeds, subject: str, limit: int = 4) -> list:
    """Items from news feeds that mention every word of the subject."""
    words = [w for w in re.findall(r"\w+", subject.lower()) if len(w) > 2]
    if not words:
        return []

    def one(feed):
        name, url = feed
        try:
            return name, search.parse_rss(search._get(url, timeout=8)[0])
        except Exception:
            return name, []
    out = []
    with cf.ThreadPoolExecutor(max_workers=len(feeds)) as pool:
        for name, items in pool.map(one, feeds):
            for it in items:
                blob = (it["title"] + " " + it.get("snippet", "")).lower()
                if all(re.search(rf"\b{re.escape(w)}\b", blob) for w in words):
                    date = f" ({it['date']})" if it.get("date") else ""
                    out.append(dict(it, title=f"{it['title']} — {name}", via=name,
                                    text=f"{it['title']}{date}\n{it.get('snippet', '')}"))
    return out[:limit]


def lookup(question: str, subject: str) -> list:
    """Direct sources for a question: [{title,url,snippet,text,via}] (text already filled)."""
    if not subject:
        return []
    jobs = []
    tv = is_tv(question)
    if tv:
        jobs.append(lambda: [x for x in [tvmaze(subject)] if x])
        jobs.append(lambda: feed_items(ENTERTAINMENT_FEEDS, subject))
    if search.recent(question) and not tv:
        jobs.append(lambda: feed_items(NEWS_FEEDS, subject))
    out = []
    with cf.ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
        for got in pool.map(lambda f: f(), jobs):
            out += got
    return out

NAMES = {"TVmaze"} | {n for n, _ in ENTERTAINMENT_FEEDS + NEWS_FEEDS}
