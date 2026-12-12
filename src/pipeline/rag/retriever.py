"""Retrievers: the interface the Researcher talks to, plus in-memory BM25 and dense implementations.

`Retriever` is the extension point. A persistent dataset index can implement `retrieve()` later and
be passed to the Researcher as `AgentDeps.retriever`; nothing else has to change.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol, runtime_checkable

from pydantic import BaseModel

from pipeline.rag.chunking import Chunk
from pipeline.rag.embedders import Embedder

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
STOPWORDS = frozenset("a an and are as at be by for from has have in is it its of on or that the this to was were "
                      "with which who what when how about into over than then their they he she his her".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall((text or "").lower()) if t not in STOPWORDS]


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float


@runtime_checkable
class Retriever(Protocol):
    """Returns the `k` chunks most relevant to `query`, best first. Scores are only comparable per call."""

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]: ...


class InMemoryRetriever(Retriever, Protocol):
    def add(self, chunks: list[Chunk]) -> None: ...


class BM25Retriever:
    """Okapi BM25 over the chunks of one run. No key, no dependencies."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.chunks: list[Chunk] = []
        self._tf: list[Counter[str]] = []
        self._len: list[int] = []
        self._df: Counter[str] = Counter()

    def add(self, chunks: list[Chunk]) -> None:
        for c in chunks:
            toks = tokenize(c.title + " " + c.text)
            self.chunks.append(c)
            self._tf.append(Counter(toks))
            self._len.append(len(toks))
            self._df.update(set(toks))

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        q = set(tokenize(query))
        n = len(self.chunks)
        if not q or not n:
            return []
        avg = (sum(self._len) / n) or 1.0
        scored: list[tuple[float, int]] = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if not f:
                    continue
                idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self._len[i] / avg))
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [ScoredChunk(chunk=self.chunks[i], score=s) for s, i in scored[:k]]


class DenseRetriever:
    """Cosine similarity over embeddings from any `Embedder` (provider or mock)."""

    BATCH = 64

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self._vecs: list[list[float]] = []

    def add(self, chunks: list[Chunk]) -> None:
        for i in range(0, len(chunks), self.BATCH):
            batch = chunks[i:i + self.BATCH]
            vecs = self.embedder.embed([c.title + "\n" + c.text for c in batch])
            if len(vecs) != len(batch):
                raise ValueError("embedder returned a different number of vectors than texts")
            self.chunks.extend(batch)
            self._vecs.extend(_unit(v) for v in vecs)

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        if not self.chunks:
            return []
        q = _unit(self.embedder.embed([query])[0])
        scored = sorted(((sum(a * b for a, b in zip(q, v)), i) for i, v in enumerate(self._vecs)),
                        key=lambda x: (-x[0], x[1]))
        return [ScoredChunk(chunk=self.chunks[i], score=s) for s, i in scored[:k] if s > 0]


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]
