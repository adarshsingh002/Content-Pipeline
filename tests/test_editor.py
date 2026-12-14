from __future__ import annotations

import logging

import pytest
from helpers import apply, make_deps, make_state
from test_writer import assert_context_only_in_tags, draft, researched, review

from pipeline.agents.editor import Editor
from pipeline.agents.writer import Writer
from pipeline.llm.mock import MockLLM
from pipeline.post_types import all_profiles


def scores(**over):
    return {"accuracy": 9, "depth": 9, "clarity": 9, "structure": 9, "density": 9, **over}


def out(verdict="approve", issues=(), resolved=None, **sc):
    return {"scores": scores(**sc), "verdict": verdict, "issues": list(issues), "resolved_previous": resolved}


def written(post_type="tutorial"):
    s = researched(post_type)
    return apply(s, Writer(make_deps(post_type=post_type)[0])(s))


def run_editor(state, *responses):
    llm = MockLLM(post_type=state.post_type, script={"editor": list(responses)} if responses else None)
    deps, sink = make_deps(llm, post_type=state.post_type)
    return Editor(deps)(state), llm, sink


@pytest.mark.parametrize("profile", all_profiles(), ids=lambda p: p.id)
def test_mock_draft_approved_every_type(profile):
    s = written(profile.id)
    upd, _, sink = run_editor(s)
    [r] = upd["reviews"]
    assert (r.round, r.draft_version, r.overall, r.verdict, r.issues) == (1, 1, 9.0, "approve", [])
    assert r.resolved_previous is None and "writer_mode" not in upd and "stop_reason" not in upd
    assert sink.names() == ["node_started", "call", "review", "node_finished"]
    assert sink.events[0].data["round"] == 1


def test_overall_computed_in_code_ignoring_llm_value():
    upd, _, _ = run_editor(written(), {**out(accuracy=10, depth=8, clarity=9, structure=7, density=9), "overall": 2.0})
    assert upd["reviews"][0].overall == pytest.approx(8.6)


def test_rule_override_llm_approve_with_a_five(caplog):
    with caplog.at_level(logging.WARNING, logger="pipeline.agents.editor"):
        upd, _, sink = run_editor(written(), out("approve", depth=5))
    r = upd["reviews"][0]
    assert (r.llm_verdict, r.verdict) == ("approve", "revise")
    assert upd["writer_mode"] == "revision"
    assert "rule override" in caplog.text
    assert "rule override" in sink.events[-1].data["summary"]


def test_low_overall_forces_revise_even_if_each_score_ok():
    upd, _, _ = run_editor(written(), out("approve", accuracy=7, depth=7, clarity=7, structure=7, density=7))
    assert upd["reviews"][0].verdict == "revise"


def test_llm_revise_overridden_to_approve_when_rule_passes():
    upd, _, _ = run_editor(written(), out("revise", issues=["Section X could be tighter."]))
    r = upd["reviews"][0]
    assert (r.llm_verdict, r.verdict) == ("revise", "approve") and "writer_mode" not in upd


def test_format_issue_forces_revise_with_high_scores():
    s = written()
    broken = s.drafts[0].model_copy(update={"markdown": s.drafts[0].markdown.replace("## Complexity", "## Cost")})
    upd, _, _ = run_editor(s.model_copy(update={"drafts": [broken]}), out("approve", accuracy=10, depth=10))
    r = upd["reviews"][0]
    assert r.verdict == "revise" and r.overall >= 9
    assert "Complexity" in r.issues[0]                       # format issues come first


def test_issues_capped_at_eight_format_first():
    s = written()
    d = s.drafts[0].model_copy(update={"markdown": "## Intuition\n\nshort.\n"})   # many format issues
    upd, _, _ = run_editor(s.model_copy(update={"drafts": [d]}), out("revise", issues=[f"LLM issue {i}" for i in range(8)]))
    issues = upd["reviews"][0].issues
    assert len(issues) == 8 and not issues[0].startswith("LLM issue")


def test_revise_at_budget_sets_stop_reason():
    s = written().model_copy(update={"revision_round": 3, "max_revisions": 3})
    upd, _, _ = run_editor(s, out("revise", depth=4))
    assert upd["stop_reason"] == "revision_budget_exhausted" and "writer_mode" not in upd


def test_max_revisions_zero_never_requests_revision():
    upd, _, _ = run_editor(written().model_copy(update={"max_revisions": 0}), out("revise", depth=4))
    assert upd["stop_reason"] == "revision_budget_exhausted"


def second_round_state():
    s = written()
    return s.model_copy(update=dict(
        drafts=[draft(1, "OLD-DRAFT-MARKER"), s.drafts[0].model_copy(update={"version": 2, "mode": "revision"})],
        reviews=[review(1, 1, "PREV-ISSUE-MARKER", 6.4)], revision_round=1))


def test_round_two_resolved_previous_required_and_clamped():
    s = second_round_state()
    upd, llm, sink = run_editor(s, out(resolved=None), out(resolved={"resolved": 5, "total": 9}))
    r = upd["reviews"][-1]
    assert r.round == 2 and r.draft_version == 2
    assert r.resolved_previous.model_dump() == {"resolved": 1, "total": 1}    # total from code, clamped
    assert "resolved_previous is required" in llm.calls[1].messages[-1]["content"]
    assert sink.events[0].data["round"] == 2


def test_round_one_resolved_previous_forced_none():
    upd, _, _ = run_editor(written(), out(resolved={"resolved": 2, "total": 2}))
    assert upd["reviews"][0].resolved_previous is None


def test_bad_scores_retried():
    upd, llm, _ = run_editor(written(), out(depth=11), {"scores": {"accuracy": 9}, "verdict": "approve"}, out())
    assert len(llm.calls) == 3 and upd["reviews"][0].verdict == "approve"


def test_editor_prompt_context():
    s = second_round_state()
    _, llm, _ = run_editor(s, out(resolved={"resolved": 1, "total": 1}))
    p = llm.calls[0].prompt
    assert s.drafts[-1].markdown.strip()[:60] in p and s.research.key_points[0] in p
    assert "PREV-ISSUE-MARKER" in p
    assert "OLD-DRAFT-MARKER" not in p                       # no older drafts
    assert "6.4" not in p and '"depth": 4' not in p          # no earlier scores
    for src in s.research.sources:                           # no sources at all
        assert src.snippet not in p and src.content not in p
    assert "FULL TEXT" not in p
    assert_context_only_in_tags(p)


def test_structured_revision_instructions_formatted():
    payload = out(depth=5, verdict="revise", issues=["plain issue"])
    payload["instructions"] = [
        {"section": "Complexity", "problem": "Missing space bound", "suggestion": "Add O(n) space analysis"}
    ]
    upd, _, _ = run_editor(written(), payload)
    r = upd["reviews"][0]
    assert r.issues == [
        "[Complexity] Missing space bound — Fix: Add O(n) space analysis",
        "plain issue",
    ]
