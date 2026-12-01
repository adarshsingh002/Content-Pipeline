"""Researcher (SPEC §8): queries (LLM) → search → research notes (LLM).

Sees: topic, audience, context, profile.research (§7).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from pipeline.agents.base import BaseAgent, OutputCheckError, bullets, user_context_block
from pipeline.events import ResearchEvent
from pipeline.state import PipelineState, ResearchNotes
from pipeline.telemetry import Telemetry
from pipeline.tools.search import SearchBackend, default_backend, search_sources

KEY_POINTS = (6, 15)
TECHNICAL_TYPES = {"tutorial", "editorial", "cheatsheet"}   # need complexity, >= 2 examples, pitfalls


class QueriesOut(BaseModel):
    queries: list[str] = Field(min_length=1)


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

    def run(self, state: PipelineState, tel: Telemetry) -> tuple[dict[str, Any], str]:
        profile = self.profile(state)
        n_queries, max_sources = profile.research.n_queries, profile.research.max_sources
        common = dict(post_label=profile.label, post_blurb=profile.blurb, topic=state.topic,
                      audience=state.audience, user_context=user_context_block(state.context))

        # 1. queries
        q = self.ask(tel, self.prompt("queries", n_queries=n_queries, **common), QueriesOut, step="queries")
        queries = list(dict.fromkeys(s.strip() for s in q.queries if s.strip()))[:n_queries]

        # 2. search
        sources = search_sources(queries, max_sources, self.backend())

        # 3. notes (snippets only; Source.content is for the Fact-Checker)
        technical = profile.id in TECHNICAL_TYPES
        requirements = ("- This post type REQUIRES: at least one complexity fact, at least 2 examples "
                        "or practice problems, and at least one pitfall." if technical else "")
        source_text = "\n".join(f"[{s.id}] {s.title}{f' — {s.url}' if s.url else ''}\n    {s.snippet}"
                                for s in sources) or "(no sources were found; keep claims general and uncited)"

        def check(n: NotesOut) -> None:
            if len(n.key_points) < KEY_POINTS[0]:
                raise OutputCheckError(f"key_points has {len(n.key_points)} items; need at least {KEY_POINTS[0]}")
            if technical:
                missing = [f for f, ok in (("complexity_facts", n.complexity_facts),
                                           ("pitfalls", n.pitfalls)) if not ok]
                if len(n.examples) < 2:
                    missing.append("examples (need >= 2)")
                if missing:
                    raise OutputCheckError("missing required notes: " + ", ".join(missing))

        notes_out = self.ask(tel, self.prompt("notes", queries=bullets(queries), sources=source_text,
                                              requirements=requirements, **common),
                             NotesOut, step="notes", check=check)

        notes = ResearchNotes(queries=queries, key_points=notes_out.key_points[:KEY_POINTS[1]],
                              subtopics=notes_out.subtopics, examples=notes_out.examples,
                              complexity_facts=notes_out.complexity_facts, pitfalls=notes_out.pitfalls,
                              sources=sources)
        self.emit("research", ResearchEvent.from_notes(notes))
        return {"research": notes}, (f"{len(sources)} sources, {len(notes.key_points)} key points")
