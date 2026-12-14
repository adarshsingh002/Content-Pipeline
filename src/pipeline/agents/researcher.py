"""Researcher: plan + queries (LLM) → search (plain, or RAG when `rag.enabled`) → research notes (LLM).

Sees: topic, audience, context, profile.research. The first LLM call also plans the angles to research
(profiles with `research.angles`); what the notes must contain comes from `profile.research_requires`.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from pipeline.agents.base import BaseAgent, OutputCheckError, bullets, user_context_block
from pipeline.agents.writer import render_sources
from pipeline.events import ResearchEvent
from pipeline.state import PipelineState, ResearchNotes
from pipeline.telemetry import Telemetry
from pipeline.tools.search import SearchBackend, default_backend, search_sources

KEY_POINTS = (6, 15)


class QueriesOut(BaseModel):
    queries: list[str] = Field(min_length=1)
    angles: list[str] = []                       # planning output; optional so plain scripts still validate


class NotesOut(BaseModel):
    key_points: list[str]
    subtopics: list[str] = []
    examples: list[str] = []
    complexity_facts: list[str] = []
    pitfalls: list[str] = []


class Researcher(BaseAgent):
    name = "researcher"

    def backend(self) -> SearchBackend:
        if self.deps.search is not None:
            return self.deps.search
        return default_backend(mock=getattr(self.llm, "provider", "") == "mock")

    def find_sources(self, queries: list[str], angles: list[str], profile, state: PipelineState):
        """Plain search, or RAG (scrape, chunk, retrieve) when config.rag.enabled. RAG falls back to plain search."""
        max_sources = profile.research.max_sources
        rag = self.config.rag
        if not rag.enabled:
            return search_sources(queries, max_sources, self.backend(),
                                  on_event=lambda ev: self.emit("research_activity", ev),
                                  topic=state.topic)
        from pipeline.rag import RAGResearch, make_embedder

        backend = self.backend()
        mock = getattr(self.llm, "provider", "") == "mock"
        embedder = self.deps.embedder if self.deps.embedder is not None else make_embedder(
            rag.embedder, preferred=self.config.provider, mock=mock)
        fetch = backend.fetch if mock or getattr(backend, "name", "") == "mock" else None
        if fetch is None:
            from pipeline.tools.search import _domain, fetch_page_text

            def fetch(url: str) -> str | None:
                dom = _domain(url)
                self.emit("research_activity", {"kind": "source_fetching", "url": url, "domain": dom, "status": "fetching"})
                try:
                    txt = fetch_page_text(url, timeout=rag.timeout_s)
                    self.emit("research_activity", {"kind": "source_completed", "url": url, "domain": dom,
                                                    "status": "retrieved" if txt else "empty"})
                    return txt
                except Exception as e:
                    self.emit("research_activity", {"kind": "source_failed", "url": url, "domain": dom,
                                                    "status": "failed", "detail": str(e)[:200]})
                    raise

        sections = [*profile.sections, *angles]
        found = RAGResearch(backend, rag, embedder=embedder, fetch=fetch, extra=self.deps.retriever).sources(
            queries, list(dict.fromkeys(sections)), max_sources, state.topic)
        return found or search_sources(queries, max_sources, backend)

    def run(self, state: PipelineState, tel: Telemetry) -> tuple[dict[str, Any], str]:
        profile = self.profile(state)
        n_queries, max_sources = profile.research.n_queries, profile.research.max_sources
        common = dict(post_label=profile.label, post_blurb=profile.blurb, topic=state.topic,
                      audience=state.audience, user_context=user_context_block(state.context),
                      **profile.prompt_values(self.name))

        # 1. queries
        q = self.ask(tel, self.prompt("queries", n_queries=n_queries, **common), QueriesOut, step="queries")
        queries = list(dict.fromkeys(s.strip() for s in q.queries if s.strip()))[:n_queries]
        angles = list(dict.fromkeys(a.strip() for a in q.angles if a.strip()))[:8]
        self.emit("research_activity", {"kind": "queries_generated", "queries": queries})

        # 2. search (plain, or retrieval-augmented)
        sources = self.find_sources(queries, angles, profile, state)
        from pipeline.tools.search import _domain, score_source
        for s in sources:
            if s.quality_score is None:
                q_score, q_tier, q_bd = score_source(s.title, s.url, s.snippet, s.content, state.topic)
                s.quality_score, s.quality_tier, s.quality_breakdown = q_score, q_tier, q_bd
                self.emit("research_activity", {"kind": "source_scored", "url": s.url, "domain": _domain(s.url),
                                                "title": s.title, "status": q_tier, "count": q_score})
        self.emit("research_activity", {"kind": "notes_extracting", "count": len(sources)})

        # 3. notes (snippets only; Source.content is for the Fact-Checker)
        req = profile.research_requires
        source_text = render_sources(sources, self.config.limits.snippet_chars) \
            if sources else "(no sources were found; keep claims general and uncited)"

        def check(n: NotesOut) -> None:
            if len(n.key_points) < KEY_POINTS[0]:
                raise OutputCheckError(f"key_points has {len(n.key_points)} items; need at least {KEY_POINTS[0]}")
            missing = [f for f, needed, ok in (("complexity_facts", req.complexity_facts, n.complexity_facts),
                                               ("pitfalls", req.pitfalls, n.pitfalls)) if needed and not ok]
            if len(n.examples) < req.min_examples:
                missing.append(f"examples (need >= {req.min_examples})")
            if missing:
                raise OutputCheckError("missing required notes: " + ", ".join(missing))

        notes_out = self.ask(tel, self.prompt("notes", queries=bullets(queries), sources=source_text, **common),
                             NotesOut, step="notes", check=check)

        notes = ResearchNotes(queries=queries, key_points=notes_out.key_points[:KEY_POINTS[1]],
                              subtopics=notes_out.subtopics, examples=notes_out.examples,
                              complexity_facts=notes_out.complexity_facts, pitfalls=notes_out.pitfalls,
                              sources=sources)
        self.emit("research", ResearchEvent.from_notes(notes))
        return {"research": notes}, (f"{len(sources)} sources, {len(notes.key_points)} key points")
