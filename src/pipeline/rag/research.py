"""RAG research: scrape, chunk, index for this run only, retrieve per query and per section.

    sources = RAGResearch(backend, cfg).sources(queries, sections, max_sources, topic)

The retrieved chunks become the same `Source` objects the plain search path produces (ids S1, S2,
snippet <= 800 chars, content <= 4000), so the Writer, Editor and Fact-Checker work unchanged and the
Fact-Checker checks claims against real page text.
"""

from __future__ import annotations

import logging
from typing import Callable

from pipeline import RagConfig
from pipeline.rag.authority import tier
from pipeline.rag.chunking import Chunk, chunk_page
from pipeline.rag.embedders import Embedder, EmbeddingError
from pipeline.rag.retriever import BM25Retriever, DenseRetriever, Retriever, ScoredChunk
from pipeline.rag.scrape import PageFetcher
from pipeline.state import Source
from pipeline.tools.search import CONTENT_MAX, SNIPPET_MAX, SearchBackend, _truncate, pick_results

log = logging.getLogger(__name__)

class RAGResearch:
    def __init__(self, backend: SearchBackend, cfg: RagConfig, *, embedder: Embedder | None = None,
                 fetch: Callable[[str], str | None] | None = None, extra: Retriever | None = None,
                 fetcher: PageFetcher | None = None) -> None:
        self.backend, self.cfg, self.embedder, self.extra = backend, cfg, embedder, extra
        self.fetcher = fetcher or PageFetcher(fetch or backend.fetch, cfg.max_pages)
        self.retriever_name = "bm25"

    # -- public

    def sources(self, queries: list[str], sections: list[str], max_sources: int, topic: str = "") -> list[Source]:
        results = self._candidates(queries)
        pages = self.fetcher.pages(results)
        size = min(self.cfg.chunk_size, CONTENT_MAX // 3)    # room to attach the neighbouring chunks
        chunks: list[Chunk] = []
        for i, p in enumerate(pages):
            chunks += chunk_page(i, p.title, p.url, p.text, size, self.cfg.chunk_overlap)
        if not chunks:
            return []
        index = self._index(chunks)
        asks = list(dict.fromkeys([*queries, *(f"{topic} {s}".strip() for s in sections)]))
        ranked = [self._retrieve(index, q) for q in asks]
        return self._merge(ranked, chunks, max_sources)

    # -- internals

    def _candidates(self, queries: list[str]):
        if not self.cfg.prefer_authoritative:
            return pick_results(queries, self.cfg.max_pages, self.backend)
        pool = pick_results(queries, self.cfg.max_pages * 2, self.backend)     # look wider, then keep the best pages
        return sorted(pool, key=lambda r: tier(r.url))[: self.cfg.max_pages]  # stable: search order within a tier

    def _index(self, chunks: list[Chunk]):
        if self.embedder is not None:
            try:
                dense = DenseRetriever(self.embedder)
                dense.add(chunks)
                self.retriever_name = self.embedder.name
                return dense
            except EmbeddingError as e:
                log.warning("embeddings failed (%s); falling back to BM25", e)
        bm25 = BM25Retriever()
        bm25.add(chunks)
        self.retriever_name = "bm25"
        return bm25

    def _retrieve(self, index, query: str) -> list[ScoredChunk]:
        try:
            hits = index.retrieve(query, self.cfg.top_k)
        except EmbeddingError as e:                      # the query embedding failed mid-run
            log.warning("query embedding failed (%s); BM25 for the rest", e)
            return []
        if self.extra is not None:
            try:
                hits = [*hits, *self.extra.retrieve(query, self.cfg.top_k)]
            except Exception as e:
                log.warning("extra retriever failed: %s", e)
        return hits

    def _merge(self, ranked: list[list[ScoredChunk]], chunks: list[Chunk], max_sources: int) -> list[Source]:
        by_page: dict[tuple[str, int], Chunk] = {}
        for c in chunks:
            by_page[(c.id.split(":")[0], c.position)] = c
        seen_ids: set[str] = set()
        per_url: dict[str, int] = {}
        picked: list[Chunk] = []
        depth = 0
        while len(picked) < max_sources and any(depth < len(r) for r in ranked):
            for r in ranked:
                if depth >= len(r) or len(picked) >= max_sources:
                    continue
                c = r[depth].chunk
                key = c.url or c.title
                if c.id in seen_ids or per_url.get(key, 0) >= self.cfg.max_chunks_per_url:
                    continue
                seen_ids.add(c.id)
                per_url[key] = per_url.get(key, 0) + 1
                picked.append(c)
            depth += 1
        sources = []
        for i, c in enumerate(picked, start=1):
            page = c.id.split(":")[0]
            window = [by_page.get((page, c.position + d)) for d in (-1, 0, 1)]
            text = " ".join(w.text for w in window if w is not None)
            sources.append(Source(id=f"S{i}", title=c.title, url=c.url, snippet=_truncate(c.text, SNIPPET_MAX),
                                  content=_truncate(text, CONTENT_MAX)))
        return sources
