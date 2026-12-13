from __future__ import annotations

import json

import pytest

from pipeline import Config, load_config
from pipeline.state import (
    AgentCall, ClaimCheck, Draft, EditorReview, FactCheckReport, PipelineState, ResearchNotes,
    ResolvedCount, Source, best_draft, count_words,
)


def _review(version: int, overall: float, rnd: int = 1) -> EditorReview:
    return EditorReview(
        round=rnd, draft_version=version,
        scores={"accuracy": 8, "depth": 7, "clarity": 9, "structure": 8, "density": 7},
        overall=overall, llm_verdict="approve", verdict="revise",
        issues=["Section Complexity lacks a justification."],
        resolved_previous=ResolvedCount(resolved=1, total=2) if rnd >= 2 else None,
    )


def _draft(version: int, mode="initial") -> Draft:
    md = f"# T\n\n## Intuition\n\nVersion {version} [S1]."
    return Draft(version=version, mode=mode, title="T", markdown=md, word_count=count_words(md))


@pytest.fixture
def full_state() -> PipelineState:
    sources = [
        Source(id="S1", title="CP-Algorithms", url="https://cp-algorithms.com/", snippet="s" * 800, content="c" * 4000),
        Source(id="S2", title="Lecture notes", url=None, snippet="snip", content="snip"),
    ]
    research = ResearchNotes(
        queries=["q1", "q2"], key_points=["kp [S1]"] * 6, subtopics=["Intuition"],
        examples=["ex [S2]"], complexity_facts=[], pitfalls=["off-by-one [S1]"], sources=sources,
    )
    report = FactCheckReport(
        draft_version=2,
        checks=[ClaimCheck(claim="O(log n) query", status="supported", source_ids=["S1"], note=None),
                ClaimCheck(claim="first published 1979", status="unsupported", source_ids=[], note="no source")],
        support_rate=0.5, compile=None, passed=False,
    )
    call = AgentCall(agent="writer", round=1, prompt_tokens=1200, completion_tokens=900,
                     latency_ms=1532.5, cost_usd=0.0014, model="llama-3.3-70b-versatile", attempt=2)
    return PipelineState(
        run_id="r1", post_type="tutorial", topic="segment tree", context="focus on lazy tags",
        audience="ICPC contestants", research=research,
        drafts=[_draft(1), _draft(2, "revision"), _draft(3, "fact_fix")],
        reviews=[_review(1, 7.0), _review(2, 7.8, rnd=2)], fact_checks=[report],
        writer_mode="fact_fix", revision_round=1, fact_fix_used=True, halt="token_budget",
        status="published_with_warnings", stop_reason="token_budget", published_version=3,
        calls=[call], step_count=7,
    )


def test_pipeline_state_round_trips_json(full_state):
    raw = full_state.model_dump_json()
    again = PipelineState.model_validate_json(raw)
    assert again == full_state
    assert json.loads(raw)["research"]["sources"][1]["url"] is None


@pytest.mark.parametrize("model", [
    Source(id="S1", title="t", url=None, snippet="s", content="c"),
    _draft(1),
    _review(2, 8.4, rnd=2),
    ClaimCheck(claim="c", status="contradicted", source_ids=["S1"], note="n"),
    FactCheckReport(draft_version=1, checks=[], support_rate=1.0, compile=True, passed=True),
    AgentCall(agent="editor", round=0, prompt_tokens=0, completion_tokens=0, latency_ms=0.0,
              cost_usd=0.0, model="mock-1", attempt=1),
    ResolvedCount(resolved=0, total=3),
], ids=lambda m: type(m).__name__)
def test_each_model_round_trips_json(model):
    assert type(model).model_validate_json(model.model_dump_json()) == model


def test_minimal_state_defaults_round_trip():
    s = PipelineState(run_id="r", post_type="thread", topic="x", audience="Developers on X")
    assert (s.context, s.max_revisions, s.token_budget, s.status, s.writer_mode) == ("", 3, 80_000, "running", "initial")
    assert PipelineState.model_validate_json(s.model_dump_json()) == s


def test_default_lists_are_not_shared():
    a = PipelineState(run_id="a", post_type="blog", topic="x", audience="y")
    b = PipelineState(run_id="b", post_type="blog", topic="x", audience="y")
    a.drafts.append(_draft(1))
    assert b.drafts == []


@pytest.mark.parametrize("bad", [
    {"status": "done"}, {"writer_mode": "rewrite"}, {"audience": None},
])
def test_state_rejects_invalid_values(bad):
    with pytest.raises(ValueError):
        PipelineState(**{"run_id": "r", "post_type": "blog", "topic": "x", "audience": "y", **bad})


def test_best_draft_highest_overall_ties_to_later_version():
    s = PipelineState(run_id="r", post_type="tutorial", topic="x", audience="y",
                      drafts=[_draft(1), _draft(2, "revision"), _draft(3, "revision"), _draft(4, "fact_fix")],
                      reviews=[_review(1, 8.2), _review(2, 7.0, 2), _review(3, 8.2, 3)])
    assert best_draft(s).version == 3          # tie with v1 -> later; fact-fix v4 is unreviewed
    s.reviews[0].overall = 9.0
    assert best_draft(s).version == 1          # best, not last


def test_best_draft_none_without_reviews():
    s = PipelineState(run_id="r", post_type="tutorial", topic="x", audience="y", drafts=[_draft(1)])
    assert best_draft(s) is None


def test_count_words_matches_frontend_regex():
    assert count_words("") == 0
    assert count_words("## Two words") == 2
    assert count_words("It's O(n log n) [S1], isn’t it?") == 8   # It's O n log n S1 isn’t it
    assert count_words("a + b - c") == 3                          # lone symbols are not words


def test_config_matches_spec():
    cfg = load_config()
    # config.yaml equals the built-in defaults except the deliberately tighter per-run ceilings
    cfg = cfg.model_copy(update={"rag": cfg.rag.model_copy(update={"enabled": False}),      # rag on/off and the emotion
                                 "emotions": cfg.emotions.model_copy(update={"dataset_path": None})})  # dataset are local choices
    cfg = cfg.model_copy(update={"fallback_model": None})                                   # fallback is a local choice
    assert cfg == Config(max_revisions=1, token_budget=50_000)
    assert cfg.prices_per_million["llama-3.3-70b-versatile"].in_ == 0.59
    assert Config().step_cap() == 12 and Config().step_cap(0) == 6 and cfg.step_cap() == 8
    assert Config(max_steps=20).step_cap(3) == 20
