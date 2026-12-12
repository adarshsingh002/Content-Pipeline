"""Source authority tiers, used only to decide which pages are scraped first when there are more than `rag.max_pages`.

0 = authoritative (encyclopaedias, government, universities, international bodies, wire services, major outlets, NGOs, standards)
1 = unknown / ordinary (the default)
2 = low (social posts, self-publishing platforms, forums, content farms)

Tiers only order candidates (stable sort); a low-tier page is still used when nothing better was found.
"""

from __future__ import annotations

from urllib.parse import urlsplit

HIGH = {
    "wikipedia.org", "britannica.com", "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "nytimes.com",
    "theguardian.com", "washingtonpost.com", "ft.com", "economist.com", "thehindu.com", "indianexpress.com",
    "hrw.org", "amnesty.org", "worldbank.org", "imf.org", "oecd.org", "un.org", "who.int", "nature.com",
    "science.org", "arxiv.org", "ieee.org", "acm.org", "w3.org", "ietf.org", "python.org", "mozilla.org",
    "github.com", "stackoverflow.com", "pewresearch.org", "brookings.edu",
}
LOW = {
    "linkedin.com", "medium.com", "quora.com", "pinterest.com", "facebook.com", "instagram.com", "x.com",
    "twitter.com", "tiktok.com", "reddit.com", "substack.com", "blogspot.com", "wordpress.com", "tumblr.com",
    "slideshare.net", "scribd.com", "youtube.com",
}
HIGH_SUFFIXES = (".gov", ".edu", ".int", ".mil")
HIGH_SECOND_LEVEL = {"gov", "edu", "ac", "nic"}        # data.example.gov.in, cs.ox.ac.uk, x.nic.in


def _matches(host: str, domains: set[str]) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def tier(url: str | None) -> int:
    if not url:
        return 1
    host = (urlsplit(url.strip()).hostname or "").lower()
    if not host or "." not in host:
        return 1
    if _matches(host, LOW):
        return 2
    labels = host.split(".")
    if _matches(host, HIGH) or host.endswith(HIGH_SUFFIXES) or any(l in HIGH_SECOND_LEVEL for l in labels[1:-1]):
        return 0
    return 1
