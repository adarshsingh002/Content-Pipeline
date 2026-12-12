"""Embeddings behind a tiny interface: provider embeddings over httpx, or a deterministic mock.

The BM25 fallback is a Retriever, not an Embedder (see retriever.py): `make_embedder` returns None
when no embedding provider is available and the RAG step then uses BM25.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from typing import Any, Protocol

import httpx

log = logging.getLogger(__name__)

OPENAI_MODEL = "text-embedding-3-small"
GEMINI_MODEL = "gemini-embedding-001"
EMBED_TIMEOUT_S = 30.0


class EmbeddingError(RuntimeError):
    """The embedding provider failed; the RAG step falls back to BM25."""


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class MockEmbedder:
    """Deterministic bag-of-words hashing embedder. Same text, same vector; shared words, similar vectors."""

    name = "mock"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                h = int.from_bytes(hashlib.md5(w.encode()).digest()[:4], "big")
                v[h % self.dim] += 1.0
            out.append(v)
        return out


class ProviderEmbedder:
    """OpenAI or Gemini embeddings with the API key already configured for that provider."""

    def __init__(self, provider: str, api_key: str, *, model: str | None = None,
                 client: httpx.Client | None = None) -> None:
        if provider not in ("openai", "gemini"):
            raise ValueError(f"no embeddings endpoint for provider {provider!r}; use openai or gemini")
        self.provider = provider
        self.name = f"{provider}-embeddings"
        self.model = model or (OPENAI_MODEL if provider == "openai" else GEMINI_MODEL)
        self._key = api_key
        self._client = client or httpx.Client(timeout=EMBED_TIMEOUT_S)

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            if self.provider == "openai":
                r = self._client.post("https://api.openai.com/v1/embeddings",
                                      headers={"Authorization": f"Bearer {self._key}"},
                                      json={"model": self.model, "input": texts})
                self._ok(r)
                rows = sorted(r.json()["data"], key=lambda d: d["index"])
                return [d["embedding"] for d in rows]
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:batchEmbedContents"
            reqs = [{"model": f"models/{self.model}", "content": {"parts": [{"text": t}]}} for t in texts]
            r = self._client.post(url, headers={"x-goog-api-key": self._key}, json={"requests": reqs})
            self._ok(r)
            return [e["values"] for e in r.json()["embeddings"]]
        except httpx.HTTPError as e:
            raise EmbeddingError(f"{self.provider}: {type(e).__name__}: {e}") from e
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise EmbeddingError(f"{self.provider}: unexpected embeddings response") from e

    def _ok(self, r: httpx.Response) -> None:
        if r.status_code != 200:
            raise EmbeddingError(f"{self.provider}: HTTP {r.status_code}: {r.text[:200]}")


def make_embedder(kind: str, *, preferred: str | None = None, mock: bool = False) -> Embedder | None:
    """kind: auto | provider | bm25 | mock. Returns None for "use BM25".

    auto: a real embedding provider if its key is set (the configured provider first, then gemini,
    then openai), else None. A mock LLM run never touches the network, so auto means MockEmbedder there.
    """
    from pipeline.llm.client import ENV_KEYS, load_env

    if kind == "mock":
        return MockEmbedder()
    if kind == "bm25":
        return None
    if kind not in ("auto", "provider"):
        raise ValueError(f"unknown rag.embedder {kind!r}; expected auto, provider, bm25 or mock")
    if mock:
        return MockEmbedder()
    load_env()
    order = [p for p in dict.fromkeys([preferred, "gemini", "openai"]) if p in ("gemini", "openai")]
    for p in order:
        key = os.environ.get(ENV_KEYS[p], "").strip()
        if key:
            return ProviderEmbedder(p, key)
    if kind == "provider":
        raise EmbeddingError("rag.embedder is 'provider' but no GEMINI_API_KEY or OPENAI_API_KEY is set")
    log.info("no embedding key set; RAG uses BM25")
    return None


__all__ = ["Embedder", "EmbeddingError", "MockEmbedder", "ProviderEmbedder", "make_embedder"]
