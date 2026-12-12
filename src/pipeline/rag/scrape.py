"""Polite page fetching for the RAG step: robots.txt, User-Agent, timeouts, page cap, skip failures.

Pages whose text the search backend already returned (Tavily raw_content, Wikipedia) are not scraped.
Only URLs without text are fetched, and only if robots.txt allows it.
"""

from __future__ import annotations

import logging
from typing import Callable
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx
from pydantic import BaseModel

from pipeline.tools.search import RawResult, _clean, normalise_url

log = logging.getLogger(__name__)

USER_AGENT = "content-pipeline/0.1 (research bot; honours robots.txt)"


class Page(BaseModel):
    title: str
    url: str | None
    text: str


class RobotsCache:
    """One robots.txt per host, fetched once per run. Rules follow RFC 9309:
    4xx = no rules (allowed); 5xx or an unreachable robots.txt = disallowed (be conservative)."""

    def __init__(self, user_agent: str = USER_AGENT, timeout: float = 5.0,
                 get: Callable[[str], httpx.Response] | None = None) -> None:
        self.user_agent = user_agent
        self._get = get or (lambda u: httpx.get(u, timeout=timeout, follow_redirects=True,
                                                headers={"User-Agent": user_agent}))
        self._cache: dict[str, RobotFileParser | bool] = {}

    def allowed(self, url: str) -> bool:
        p = urlsplit(url)
        if p.scheme not in ("http", "https") or not p.netloc:
            return False
        host = f"{p.scheme}://{p.netloc}"
        if host not in self._cache:
            self._cache[host] = self._load(host)
        rules = self._cache[host]
        if isinstance(rules, bool):
            return rules
        return rules.can_fetch(self.user_agent, url)

    def _load(self, host: str) -> RobotFileParser | bool:
        try:
            r = self._get(host + "/robots.txt")
        except Exception as e:
            log.info("robots.txt unreachable for %s (%s): not fetching", host, e)
            return False
        if 400 <= r.status_code < 500:
            return True
        if r.status_code != 200:
            return False
        rp = RobotFileParser()
        rp.parse(r.text.splitlines())
        return rp


class PageFetcher:
    """Turns search results into pages with text, at most `max_pages`, never failing the run."""

    def __init__(self, fetch: Callable[[str], str | None], max_pages: int, robots: RobotsCache | None = None) -> None:
        self.fetch = fetch
        self.max_pages = max_pages
        self.robots = robots or RobotsCache()
        self.skipped: list[tuple[str, str]] = []        # (url, reason), for logs and tests

    def pages(self, results: list[RawResult]) -> list[Page]:
        out: list[Page] = []
        seen: set[str] = set()
        for r in results:
            if len(out) >= self.max_pages:
                break
            key = normalise_url(r.url) or _clean(r.title).lower()
            if not key or key in seen:
                continue
            seen.add(key)
            text = _clean(r.content)
            if not text and r.url:
                text = self._fetch(r.url)
            text = text or _clean(r.snippet)             # a snippet is still evidence; an empty page is not
            if text:
                out.append(Page(title=_clean(r.title) or (r.url or "untitled"), url=r.url, text=text))
        return out

    def _fetch(self, url: str) -> str:
        try:
            if not self.robots.allowed(url):
                self.skipped.append((url, "robots.txt"))
                return ""
            return _clean(self.fetch(url))
        except Exception as e:                            # timeouts, DNS, TLS, anything: skip the page
            self.skipped.append((url, f"{type(e).__name__}"))
            log.info("skipping %s: %s", url, e)
            return ""
