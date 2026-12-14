"""Shared pipeline state (SPEC §5).

Models are written exactly as in the spec. Values the spec says are "computed in
code" (`word_count`, `overall`, `support_rate`) are plain fields here; the nodes that
create these objects compute them and never take them from LLM output.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel


class Source(BaseModel):
    id: str                       # "S1", "S2", ...
    title: str
    url: str | None
    snippet: str                  # <= 800 chars, shown to Writer/Editor/UI
    content: str                  # <= 4000 chars of page text, used ONLY by Fact-Checker
    quality_score: int | None = None
    quality_tier: str | None = None
    quality_breakdown: dict[str, int] | None = None


class ResearchNotes(BaseModel):
    queries: list[str]
    key_points: list[str]         # 6–15 facts, each citing source ids
    subtopics: list[str]
    examples: list[str]           # worked examples / sample problems
    complexity_facts: list[str]   # may be [] for linkedin/thread
    pitfalls: list[str]
    sources: list[Source]


class Draft(BaseModel):
    version: int                  # 1..(max_revisions + 2): initial, revisions, one fact-fix
    mode: Literal["initial", "revision", "fact_fix"]
    title: str
    markdown: str
    word_count: int               # computed in code, never from the LLM


class ResolvedCount(BaseModel):
    resolved: int
    total: int


class EditorReview(BaseModel):
    round: int                    # 1-based
    draft_version: int
    scores: dict[str, int]        # accuracy, depth, clarity, structure, density: 1–10
    overall: float                # mean of scores, computed in code
    llm_verdict: Literal["approve", "revise"]
    verdict: Literal["approve", "revise"]   # after the deterministic rule (§6.2)
    issues: list[str]             # format issues first, then LLM issues; max 8 total
    resolved_previous: ResolvedCount | None  # {resolved: int, total: int}, rounds >= 2


class ClaimCheck(BaseModel):
    claim: str
    status: Literal["supported", "unsupported", "contradicted"]
    source_ids: list[str]
    note: str | None
    evidence: str | None = None


class FactCheckReport(BaseModel):
    draft_version: int
    checks: list[ClaimCheck]
    support_rate: float           # supported / total, computed in code
    compile: bool | None          # None = no code or g++ unavailable
    passed: bool                  # support_rate >= profile threshold and no "contradicted"


class AgentCall(BaseModel):
    agent: str
    round: int
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cost_usd: float
    model: str
    attempt: int                  # 1 = first try; retries are recorded too and count toward the budget


class PipelineState(BaseModel):
    run_id: str
    post_type: str
    topic: str
    context: str = ""             # user-supplied brief, <= 4000 chars
    audience: str
    emotion: Literal["anger", "fear", "joy", "love", "sadness", "surprise"] | None = None   # social post types only
    max_revisions: int = 3
    token_budget: int = 80_000
    research: ResearchNotes | None = None
    drafts: list[Draft] = []
    reviews: list[EditorReview] = []
    fact_checks: list[FactCheckReport] = []
    writer_mode: Literal["initial", "revision", "fact_fix"] = "initial"
    revision_round: int = 0       # Writer revisions done (editor-driven only)
    fact_fix_used: bool = False
    halt: str | None = None       # set by guarded(); routers send the run to publish/abort
    status: Literal["running", "published", "published_with_warnings", "failed", "cancelled"] = "running"
    stop_reason: str | None = None
    published_version: int | None = None
    calls: list[AgentCall] = []
    step_count: int = 0           # agent node executions only (publish excluded)


# --------------------------------------------------------------------------- helpers

_WORD_RE = re.compile(r"\b[\w'’+-]+\b", re.ASCII)  # ASCII: JS \w and \b are ASCII-only


def count_words(text: str) -> int:
    """Word count used for `Draft.word_count`.

    Same regex as the frontend's `words()` helper in web/index.html, so the UI and
    the server agree. It counts everything in the markdown, code blocks included.
    """
    return len(_WORD_RE.findall(text))


def best_draft(state: PipelineState) -> Draft | None:
    """The reviewed draft with the highest `overall`; ties go to the later version (§5).

    Fact-fix drafts are never reviewed, so they are never returned here. Returns None
    when no draft has been reviewed yet.
    """
    overall_by_version = {r.draft_version: r.overall for r in state.reviews}
    reviewed = [d for d in state.drafts if d.version in overall_by_version]
    if not reviewed:
        return None
    return max(reviewed, key=lambda d: (overall_by_version[d.version], d.version))
