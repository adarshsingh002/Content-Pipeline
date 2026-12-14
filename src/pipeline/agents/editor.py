"""Editor (SPEC §8, node duties §6.2).

Sees (§7): topic, audience, context, profile (words, sections, editor_rubric, limits),
the latest draft, research.key_points and the previous review's issues. It never sees
sources, older drafts or earlier scores.

In code: `overall` = mean of the five scores; `format_check` issues are prepended (max 8
issues total); verdict = "approve" iff overall >= approve_threshold and
min(scores) >= min_criterion_score and there are no format issues. A disagreement with the
LLM's verdict is logged. On "revise", sets writer_mode = "revision" while
revision_round < max_revisions, else stop_reason = "revision_budget_exhausted".
"""

from __future__ import annotations

import logging
from statistics import fmean
from typing import Any, Literal

from pydantic import BaseModel, Field

from pipeline.agents.base import AgentError, BaseAgent, OutputCheckError, bullets, user_context_block
from pipeline.emotions import prompt_values as emotion_values
from pipeline.events import ReviewEvent
from pipeline.format_check import format_check
from pipeline.post_types import PostTypeProfile
from pipeline.state import EditorReview, PipelineState, ResolvedCount
from pipeline.telemetry import Telemetry

log = logging.getLogger(__name__)

CRITERIA = ("accuracy", "depth", "clarity", "structure", "density")
MAX_ISSUES = 8


class Scores(BaseModel):
    accuracy: int = Field(ge=1, le=10)
    depth: int = Field(ge=1, le=10)
    clarity: int = Field(ge=1, le=10)
    structure: int = Field(ge=1, le=10)
    density: int = Field(ge=1, le=10)


class RevisionInstruction(BaseModel):
    section: str
    problem: str
    suggestion: str


class EditorOut(BaseModel):
    scores: Scores
    verdict: Literal["approve", "revise"]
    issues: list[str] = []
    instructions: list[RevisionInstruction] = []
    resolved_previous: ResolvedCount | None = None
    # anything else the LLM sends (e.g. "overall", "word_count") is ignored


def render_editor_spec(p: PostTypeProfile) -> str:
    sections = " → ".join(p.sections) if p.sections else "free form (no ## headings)"
    lines = [f"- Post type: {p.label}", f"- Length: {p.words[0]}–{p.words[1]} words",
             f"- Required sections, in order: {sections}"]
    if p.limits:
        lines.append("- Limits: " + ", ".join(f"{k} = {v}" for k, v in p.limits.items()))
    return "\n".join(lines)


class Editor(BaseAgent):
    name = "editor"

    def start_fields(self, state: PipelineState) -> dict[str, Any]:
        return {"round": len(state.reviews) + 1}

    def run(self, state: PipelineState, tel: Telemetry) -> tuple[dict[str, Any], str]:
        if not state.drafts:
            raise AgentError(self.name, "no draft to review")
        profile = self.profile(state)
        draft = state.drafts[-1]
        rnd = len(state.reviews) + 1
        prev_issues = state.reviews[-1].issues if state.reviews else []

        previous = ("Issues raised in the previous round (first decide how many of these the draft now "
                    "resolves and report it in resolved_previous; total = " + str(len(prev_issues)) + "):\n"
                    + bullets(prev_issues)) if rnd >= 2 else "This is the first review (resolved_previous: null)."
        messages = self.prompt(
            "user", spec=render_editor_spec(profile), type_guidance=profile.editor_rubric.strip(),
            max_issues=MAX_ISSUES, topic=state.topic, audience=state.audience,
            user_context=user_context_block(state.context),
            key_points=bullets(state.research.key_points if state.research else []),
            previous=previous, draft=draft.markdown, **profile.prompt_values(self.name),
            **emotion_values(self.name, state.emotion if profile.emotions else None))

        def check(o: EditorOut) -> None:
            if rnd >= 2 and o.resolved_previous is None:
                raise OutputCheckError("resolved_previous is required: report how many of the "
                                       f"{len(prev_issues)} previous issues are resolved")

        out = self.ask(tel, messages, EditorOut, round=rnd, check=check)

        scores = {c: getattr(out.scores, c) for c in CRITERIA}
        overall = round(fmean(scores.values()), 2)
        fmt = format_check(profile, draft)
        structured = [
            f"[{i.section.strip()}] {i.problem.strip()} — Fix: {i.suggestion.strip()}"
            for i in out.instructions
            if i.section.strip() and i.problem.strip() and i.suggestion.strip()
        ]
        plain = [i.strip() for i in out.issues if i.strip()]
        issues = [*fmt, *structured, *plain][:MAX_ISSUES]
        approve = (overall >= self.config.approve_threshold
                   and min(scores.values()) >= self.config.min_criterion_score and not fmt)
        verdict = "approve" if approve else "revise"
        if verdict != out.verdict:
            log.warning("editor rule override (round %d): LLM said %s, rule says %s "
                        "(overall %.2f, min %d, %d format issues)",
                        rnd, out.verdict, verdict, overall, min(scores.values()), len(fmt))

        resolved = None
        if rnd >= 2:
            total = len(prev_issues)
            resolved = ResolvedCount(resolved=max(0, min(out.resolved_previous.resolved, total)), total=total)

        review = EditorReview(round=rnd, draft_version=draft.version, scores=scores, overall=overall,
                              llm_verdict=out.verdict, verdict=verdict, issues=issues,
                              resolved_previous=resolved)
        self.emit("review", ReviewEvent.model_validate(review.model_dump()))

        updates: dict[str, Any] = {"reviews": [*state.reviews, review]}
        if verdict == "revise":
            if state.revision_round < state.max_revisions:
                updates["writer_mode"] = "revision"
            else:
                updates["stop_reason"] = "revision_budget_exhausted"
        override = f" (rule override: LLM said {out.verdict})" if verdict != out.verdict else ""
        return updates, f"round {rnd}: {overall:.1f} → {verdict}{override}"
