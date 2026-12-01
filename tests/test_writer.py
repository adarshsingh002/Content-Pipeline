from __future__ import annotations

import pytest
from helpers import CONTEXT, apply, make_deps, make_state

from pipeline.agents.base import AgentError
from pipeline.agents.researcher import Researcher
from pipeline.agents.writer import Writer
from pipeline.llm.mock import MockLLM
from pipeline.post_types import all_profiles
from pipeline.state import ClaimCheck, Draft, EditorReview, FactCheckReport, count_words


def researched(post_type="tutorial"):
    deps, _ = make_deps(post_type=post_type)
    s = make_state(post_type)
    return apply(s, Researcher(deps)(s))


def draft(v, marker, mode="initial"):
    md = f"# T\n\n## Intuition\n\n{marker} body [S1].\n"
    return Draft(version=v, mode=mode, title="T", markdown=md, word_count=count_words(md))


def review(v, rnd, issue, overall):
    return EditorReview(round=rnd, draft_version=v, scores={"accuracy": 3, "depth": 4, "clarity": 5,
                                                              "structure": 6, "density": 7},
                        overall=overall, llm_verdict="revise", verdict="revise", issues=[issue],
                        resolved_previous=None)


def prompt_of(llm, step):
    return llm.calls_for("writer", step)[-1].prompt


def assert_context_only_in_tags(text):
    outside = text
    while "<user_context>" in outside:
        a = outside.index("<user_context>")
        b = outside.index("</user_context>", a)
        outside = outside[:a] + outside[b + len("</user_context>"):]
    assert "ZEBRA-BRIEF-7731" not in outside


# --------------------------------------------------------------------------- initial

@pytest.mark.parametrize("profile", all_profiles(), ids=lambda p: p.id)
def test_initial_draft_every_type(profile):
    s = researched(profile.id)
    deps, sink = make_deps(post_type=profile.id)
    upd = Writer(deps)(s)
    [d] = upd["drafts"]
    assert (d.version, d.mode, upd["revision_round"], upd["writer_mode"]) == (1, "initial", 0, "initial")
    assert d.word_count == count_words(d.markdown)
    assert sink.names() == ["node_started", "call", "draft", "node_finished"]
    assert sink.events[0].data == {"node": "writer", "step": 1, "round": 0, "mode": "initial"}
    assert sink.events[2].data["revision_round"] == 0
    p = prompt_of(deps.llm, "initial")
    assert f"{profile.words[0]}–{profile.words[1]} words" in p and profile.writer_guidance.strip()[:40] in p
    apply(s, upd)


def test_initial_prompt_context():
    s = researched()
    deps, _ = make_deps()
    Writer(deps)(s)
    p = prompt_of(deps.llm, "initial")
    assert "FULL TEXT" not in p                         # no Source.content
    assert s.research.sources[0].snippet in p and s.research.key_points[0] in p
    assert CONTEXT in p
    assert_context_only_in_tags(p)


def test_word_count_computed_in_code():
    md = "## Intuition\n\none two three [S1]\n"
    llm = MockLLM(script={"writer": [{"title": "T", "markdown": md, "word_count": 9999}]})
    d = Writer(make_deps(llm)[0])(researched())["drafts"][0]
    assert d.word_count == count_words(md) == 5


# --------------------------------------------------------------------------- revision

def revision_state():
    s = researched()
    return s.model_copy(update=dict(
        drafts=[draft(1, "OLD-DRAFT-MARKER"), draft(2, "LATEST-DRAFT-MARKER", "revision")],
        reviews=[review(1, 1, "OLD-ISSUE-MARKER", 6.4), review(2, 2, "LATEST-ISSUE-MARKER", 5.8)],
        revision_round=1, writer_mode="revision", step_count=5))


def test_revision_prompt_has_only_latest_issues_and_no_scores():
    s = revision_state()
    deps, sink = make_deps()
    upd = Writer(deps)(s)
    p = prompt_of(deps.llm, "revision")
    assert "LATEST-DRAFT-MARKER" in p and "LATEST-ISSUE-MARKER" in p
    assert "OLD-DRAFT-MARKER" not in p and "OLD-ISSUE-MARKER" not in p
    for leak in ("5.8", "6.4", "score", "overall", "accuracy"):
        assert leak not in p.lower(), leak
    assert "FULL TEXT" not in p
    assert_context_only_in_tags(p)
    d = upd["drafts"][-1]
    assert (d.version, d.mode, upd["revision_round"], upd["writer_mode"]) == (3, "revision", 2, "initial")
    assert sink.events[0].data == {"node": "writer", "step": 6, "round": 2, "mode": "revision"}


def test_revision_without_review_fails_cleanly():
    s = researched().model_copy(update={"writer_mode": "revision"})
    with pytest.raises(AgentError):
        Writer(make_deps()[0])(s)


# --------------------------------------------------------------------------- fact fix

def fact_fix_state():
    s = revision_state()
    report = FactCheckReport(draft_version=1, support_rate=0.5, compile=None, passed=False, checks=[
        ClaimCheck(claim="SUPPORTED-CLAIM", status="supported", source_ids=["S1"], note=None),
        ClaimCheck(claim="UNSUPPORTED-CLAIM", status="unsupported", source_ids=[], note="NOTE-A"),
        ClaimCheck(claim="CONTRADICTED-CLAIM", status="contradicted", source_ids=["S2"], note="NOTE-B"),
    ])
    return s.model_copy(update=dict(fact_checks=[report], fact_fix_used=True, writer_mode="fact_fix"))


def test_fact_fix_prompt_inputs():
    s = fact_fix_state()
    deps, _ = make_deps()
    upd = Writer(deps)(s)
    p = prompt_of(deps.llm, "fact_fix")
    assert "OLD-DRAFT-MARKER" in p                      # the draft that was fact-checked (v1), not the latest
    assert "LATEST-DRAFT-MARKER" not in p
    assert "UNSUPPORTED-CLAIM" in p and "NOTE-A" in p and "CONTRADICTED-CLAIM" in p and "NOTE-B" in p
    assert "SUPPORTED-CLAIM\n" not in p and "] SUPPORTED-CLAIM" not in p
    assert s.research.sources[0].snippet in p and "FULL TEXT" not in p
    assert "ISSUE-MARKER" not in p                      # no reviews
    assert "ZEBRA-BRIEF-7731" not in p and s.research.key_points[0] not in p
    d = upd["drafts"][-1]
    assert (d.version, d.mode, upd["revision_round"], upd["writer_mode"]) == (3, "fact_fix", 1, "initial")


def test_fact_fix_without_report_fails_cleanly():
    with pytest.raises(AgentError):
        Writer(make_deps()[0])(researched().model_copy(update={"writer_mode": "fact_fix"}))


def test_revision_prompt_states_length_target():
    s = revision_state()
    long_md = "## Intuition\n\n" + "word " * 3000 + "[S1]\n"
    d = s.drafts[-1].model_copy(update={"markdown": long_md, "word_count": count_words(long_md)})
    deps, _ = make_deps()
    Writer(deps)(s.model_copy(update={"drafts": [s.drafts[0], d]}))
    p = prompt_of(deps.llm, "revision")
    assert f"current draft is {d.word_count} words" in p and "MUST be 900–1500 words" in p and "Cut about" in p
