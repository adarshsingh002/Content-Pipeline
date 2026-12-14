"""Web research: Tavily if TAVILY_API_KEY is set, else Wikipedia + DuckDuckGo (SPEC §2, §8).

    sources = search_sources(queries, max_sources=8, backend=default_backend())

Results from all queries are de-duplicated by normalised URL and by title. Sources are
then picked round-robin across queries so every query contributes, up to `max_sources`.
Only picked sources get their page text fetched. `snippet` is capped at 800 chars and
`content` at 4000; `content` falls back to the snippet when fetching fails. Ids are
S1, S2, ... in pick order.

`MockSearch` is the deterministic offline backend used by tests and `--mock` runs.
"""

from __future__ import annotations

import html
import logging
import os
import re
from typing import Protocol
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel

from pipeline.state import Source

log = logging.getLogger(__name__)

SNIPPET_MAX = 800
CONTENT_MAX = 4000


class RawResult(BaseModel):
    title: str
    url: str | None = None
    snippet: str = ""
    content: str | None = None      # full text if the backend already has it


class SearchBackend(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[RawResult]: ...

    def fetch(self, url: str) -> str | None: ...


# --------------------------------------------------------------------------- core

def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    space = cut.rfind(" ")
    return (cut[:space] if space > limit * 0.8 else cut).rstrip() + "…"


def normalise_url(url: str | None) -> str | None:
    if not url:
        return None
    p = urlsplit(url.strip())
    host = p.netloc.lower().removeprefix("www.").removeprefix("m.")
    return f"{host}{p.path.rstrip('/')}".lower() + (f"?{p.query}" if p.query else "")


def _domain(url: str | None) -> str | None:
    if not url:
        return None
    try:
        from urllib.parse import urlparse
        return urlparse(url).netloc.removeprefix("www.") or None
    except Exception:
        return None


_STOP = {
    "the", "and", "for", "with", "how", "what", "when", "where", "why", "from", "that", "this",
    "into", "your", "about", "are", "was", "were", "can", "will", "not", "but", "use", "using",
    "definition", "example", "examples", "tutorial", "guide", "overview", "introduction", "step",
}


def _keywords(text: str | None) -> set[str]:
    if not text:
        return set()
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in _STOP}


def _is_relevant(r: RawResult, query: str, topic: str | None = None) -> bool:
    kws = _keywords(topic) | _keywords(query)
    if not kws:
        return True
    hay = f"{r.title or ''} {r.snippet or ''} {r.url or ''}".lower()
    return any(k in hay for k in kws)


def pick_results(
    queries: list[str],
    max_sources: int,
    backend: SearchBackend,
    on_event: Any = None,
    topic: str | None = None,
) -> list[RawResult]:
    """Search every query, de-duplicate, and pick round-robin across queries up to `max_sources`."""
    per_query = max(2, -(-max_sources // max(1, len(queries))) + 1)
    buckets: list[list[RawResult]] = []
    for qi, q in enumerate(queries):
        if on_event:
            on_event({"kind": "query_started", "query": q, "provider": backend.name, "status": "running"})
        try:
            res = backend.search(q, per_query)
            buckets.append([(q, r) for r in res])
            if on_event:
                on_event({"kind": "query_completed", "query": q, "provider": backend.name,
                          "status": "completed", "count": len(res)})
        except Exception as e:  # one failing query must not sink the run
            log.warning("search failed for %r via %s: %s", q, backend.name, e)
            buckets.append([])
            if on_event:
                on_event({"kind": "query_failed", "query": q, "provider": backend.name,
                          "status": "failed", "detail": str(e)[:200]})

    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    picked: list[RawResult] = []
    depth = 0
    while len(picked) < max_sources and any(depth < len(b) for b in buckets):
        for b in buckets:
            if depth >= len(b) or len(picked) >= max_sources:
                continue
            q, r = b[depth]
            url_key, title_key = normalise_url(r.url), _clean(r.title).lower()
            if not title_key or (url_key and url_key in seen_urls) or title_key in seen_titles:
                continue
            if not _is_relevant(r, q, topic):
                if on_event:
                    on_event({"kind": "source_skipped", "url": r.url, "domain": _domain(r.url),
                              "title": _clean(r.title), "status": "irrelevant"})
                continue
            if url_key:
                seen_urls.add(url_key)
            seen_titles.add(title_key)
            picked.append(r)
        depth += 1
    return picked


def score_source(
    title: str,
    url: str | None,
    snippet: str,
    content: str,
    topic: str | None = None,
) -> tuple[int, str, dict[str, int]]:
    """Deterministic 0-100 source quality score: keyword relevance (50) + domain authority (30) + richness (20)."""
    from pipeline.rag.authority import tier as domain_tier

    kws = _keywords(topic)
    if kws:
        hay = f"{title or ''} {snippet or ''}".lower()
        matched = sum(1 for k in kws if k in hay)
        kw_pts = round(50 * matched / len(kws))
    else:
        kw_pts = 0

    t = domain_tier(url)
    auth_pts = 30 if t == 0 else (15 if t == 1 else 0)
    rich_pts = 20 if (content.strip() and len(content.strip()) > len(snippet.strip())) else 0

    total = min(100, kw_pts + auth_pts + rich_pts)
    q_tier = "high" if total >= 75 else ("medium" if total >= 45 else "low")
    return total, q_tier, {"keyword_relevance": kw_pts, "domain_authority": auth_pts, "content_richness": rich_pts}


def search_sources(
    queries: list[str],
    max_sources: int,
    backend: SearchBackend,
    on_event: Any = None,
    topic: str | None = None,
) -> list[Source]:
    picked = pick_results(queries, max_sources, backend, on_event=on_event, topic=topic)
    sources = []
    for i, r in enumerate(picked, start=1):
        title = _clean(r.title)
        dom = _domain(r.url)
        if on_event:
            on_event({"kind": "source_found", "url": r.url, "domain": dom, "title": title, "status": "discovered"})
        snippet = _truncate(_clean(r.snippet) or title, SNIPPET_MAX)
        content = _clean(r.content)
        if not content and r.url:
            if on_event:
                on_event({"kind": "source_fetching", "url": r.url, "domain": dom, "title": title, "status": "fetching"})
            try:
                content = _clean(backend.fetch(r.url))
                if on_event:
                    on_event({"kind": "source_completed", "url": r.url, "domain": dom, "title": title,
                              "status": "retrieved" if content else "empty"})
            except Exception as e:
                log.info("fetch failed for %s: %s", r.url, e)
                if on_event:
                    on_event({"kind": "source_failed", "url": r.url, "domain": dom, "title": title,
                              "status": "failed", "detail": str(e)[:200]})
        elif on_event:
            on_event({"kind": "source_completed", "url": r.url, "domain": dom, "title": title, "status": "retrieved"})
        final_content = _truncate(content or snippet, CONTENT_MAX)
        q_score, q_tier, q_bd = score_source(title, r.url, snippet, final_content, topic)
        if on_event:
            on_event({"kind": "source_scored", "url": r.url, "domain": dom, "title": title,
                      "status": q_tier, "count": q_score})
        sources.append(Source(id=f"S{i}", title=title, url=r.url, snippet=snippet,
                              content=final_content, quality_score=q_score,
                              quality_tier=q_tier, quality_breakdown=q_bd))
    return sources


# --------------------------------------------------------------------------- backends

_TAGS = re.compile(r"<(script|style|noscript|nav|header|footer)\b.*?</\1>", re.S | re.I)


def html_to_text(page: str) -> str:
    page = _TAGS.sub(" ", page)
    page = re.sub(r"<[^>]+>", " ", page)
    return _clean(html.unescape(page))


def fetch_page_text(url: str, timeout: float = 10.0) -> str | None:
    resp = httpx.get(url, timeout=timeout, follow_redirects=True,
                     headers={"User-Agent": "content-pipeline/0.1 (research bot)"})
    if resp.status_code != 200 or "html" not in resp.headers.get("content-type", "html"):
        return None
    return html_to_text(resp.text)


class TavilySearch:
    name = "tavily"

    def __init__(self, api_key: str) -> None:
        from tavily import TavilyClient

        self._client = TavilyClient(api_key=api_key)

    def search(self, query: str, k: int) -> list[RawResult]:
        data = self._client.search(query, max_results=k, include_raw_content=True)
        return [RawResult(title=r.get("title", ""), url=r.get("url"), snippet=r.get("content", ""),
                          content=r.get("raw_content")) for r in data.get("results", [])]

    def fetch(self, url: str) -> str | None:
        return fetch_page_text(url)


class WikiDDGSearch:
    """Wikipedia first (clean text), then DuckDuckGo for the long tail."""

    name = "wikipedia+duckduckgo"

    def search(self, query: str, k: int) -> list[RawResult]:
        results = self._wikipedia(query, max(1, k // 2))
        try:
            results += self._ddg(query, k - len(results))
        except Exception as e:
            log.info("duckduckgo failed for %r: %s", query, e)
        return results

    def _wikipedia(self, query: str, k: int) -> list[RawResult]:
        import wikipedia

        out = []
        try:
            titles = wikipedia.search(query, results=k)
        except Exception as e:
            log.info("wikipedia search failed for %r: %s", query, e)
            return out
        for t in titles:
            try:
                page = wikipedia.page(t, auto_suggest=False)
            except Exception:       # disambiguation, missing page, network
                continue
            out.append(RawResult(title=f"{page.title} — Wikipedia", url=page.url,
                                 snippet=page.summary, content=page.content))
        return out

    def _ddg(self, query: str, k: int) -> list[RawResult]:
        if k <= 0:
            return []
        from duckduckgo_search import DDGS

        return [RawResult(title=r.get("title", ""), url=r.get("href"), snippet=r.get("body", ""))
                for r in DDGS().text(query, max_results=k)]

    def fetch(self, url: str) -> str | None:
        return fetch_page_text(url)


class MockSearch:
    """Deterministic offline results. Content is longer than the snippet and marked."""

    name = "mock"
    SITES = ["cp-algorithms.com", "en.wikipedia.org", "codeforces.com", "usaco.guide", "cses.fi", "oi-wiki.org"]

    def search(self, query: str, k: int) -> list[RawResult]:
        slug = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-")
        out = []
        for i in range(k):
            site = self.SITES[(len(slug) + i) % len(self.SITES)]
            out.append(RawResult(
                title=f"{query} — {site}", url=f"https://{site}/{slug}",
                snippet=f"Reference notes on {query}: definition, standard construction and complexity.",
                content=(f"FULL TEXT of {site} on {query}. It defines the structure, proves the invariant, "
                         f"states that queries run in O(log n) and building takes O(n), lists practice "
                         f"problems and warns about off-by-one errors and overflow. ") * 3,
            ))
        return out

    def fetch(self, url: str) -> str | None:
        return None


def default_backend(mock: bool = False) -> SearchBackend:
    if mock:
        return MockSearch()
    from pipeline.llm.client import load_env

    load_env()
    key = os.environ.get("TAVILY_API_KEY", "").strip()
    if key:
        return TavilySearch(key)
    return WikiDDGSearch()
