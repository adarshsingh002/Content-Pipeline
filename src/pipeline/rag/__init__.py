"""Retrieval-augmented research (see docs/DESIGN.md). Everything here is per-run and in memory."""

from pipeline.rag.chunking import Chunk, chunk_text
from pipeline.rag.embedders import Embedder, EmbeddingError, MockEmbedder, ProviderEmbedder, make_embedder
from pipeline.rag.research import RAGResearch
from pipeline.rag.retriever import BM25Retriever, DenseRetriever, Retriever, ScoredChunk
from pipeline.rag.scrape import PageFetcher, RobotsCache

__all__ = ["BM25Retriever", "Chunk", "DenseRetriever", "Embedder", "EmbeddingError", "MockEmbedder", "PageFetcher",
           "ProviderEmbedder", "RAGResearch", "Retriever", "RobotsCache", "ScoredChunk", "chunk_text", "make_embedder"]
