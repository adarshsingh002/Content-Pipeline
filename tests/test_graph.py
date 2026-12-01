from __future__ import annotations

import json

import pytest
from helpers import make_state
from test_fact_checker import claims

from pipeline import Config
from pipeline.agents.base import AgentDeps
from pipeline.events import EVENT_MODELS, ListSink, read_jsonl
from pipeline.graph import (
    CancelToken, after_editor, after_fact_checker, after_researcher, after_writer, halted, max_steps, run_pipeline,
)
from pipeline.llm.mock import MockLLM
from pipeline.post_types import all_profiles
from pipeline.state import Draft, PipelineState
from pipeline.tools.search import MockSearch


def ed(verdict="revise", **sc):
    scores = {"accuracy": 9, "depth": 9, "clarity": 9, "structure": 9, "density": 9, **sc}
    return {"scores": scores, "verdict": verdict, "issues": ["Section Intuition lacks an example."],
            "resolved_previous": {"resolved": 0, "total": 1}}


REVISE = ed("revise", depth=5)
APPROVE = ed("approve")
FAIL = claims(5, 5)
PASS = claims(10)


def run(tmp_path, script=None, *, config=None, cancel=None, post_type="tutorial", **state_kw):
    llm = MockLLM(script=script, post_type=post_type, topic="segment tree")
    deps = AgentDeps(llm=llm, config=config or Config(), search=MockSearch(), cxx=None, sleep=lambda _: None,
                     metrics_path=tmp_path / "metrics.jsonl")
    sink = ListSink()
    final = run_pipeline(make_state(post_type, run_id="run", **state_kw), deps, cancel=cancel,
                         runs_dir=tmp_path, sinks=[sink])
    return final, llm, sink


def path(sink):
    nodes = [e.data["node"] for e in sink.events if e.event == "node_started"]
    return nodes + (["publish"] if sink.names()[-1] == "run_finished" else [])


def short(sink):
    return "".join({"researcher": "R", "writer": "W", "editor": "E", "fact_checker": "F", "publish": "P"}[n]
                   for n in path(sink))


# --------------------------------------------------------------------------- routes

def test_approve_first_time(tmp_path):
    final, _, sink = run(tmp_path)
    assert short(sink) == "RWEFP"
    assert (final.revision_round, final.status, final.stop_reason) == (0, "published", "fact_check_passed")
    assert final.published_version == 1 and final.step_count == 4
    out = tmp_path / "run"
    assert (out / "article.md").read_text() == final.drafts[0].markdown
    assert {p.name for p in out.iterdir()} == {"article.md", "state.json", "trace.json", "events.jsonl"}
    assert PipelineState.model_validate_json((out / "state.json").read_text()) == final
    trace = json.loads((out / "trace.json").read_text())
    assert [n["node"] for n in trace["nodes"]] == ["researcher", "writer", "editor", "fact_checker", "publish"]
    assert len(trace["calls"]) == len(final.calls)


def test_editor_rejects_three_times(tmp_path):
    # v1 has the highest overall (9.0) but depth 5 forces revise; later drafts score lower.
    script = {"editor": [ed("revise", depth=5), ed("revise", depth=5, accuracy=6),
                         ed("revise", depth=5, accuracy=6), ed("revise", depth=5, accuracy=7)]}
    final, llm, sink = run(tmp_path, script)
    assert short(sink) == "RWEWEWEWEFP"
    assert final.revision_round == 3 and len(final.reviews) == 4
    assert [d.mode for d in final.drafts] == ["initial", "revision", "revision", "revision"]
    assert final.fact_checks[0].draft_version == 1                  # best, not last
    assert final.stop_reason == "revision_budget_exhausted" and final.status == "published"
    assert final.published_version == 1


def test_editor_rejects_twice_then_approves(tmp_path):
    final, _, sink = run(tmp_path, {"editor": [REVISE, REVISE, APPROVE]})
    assert short(sink) == "RWEWEWEFP"
    assert final.revision_round == 2 and final.status == "published"
    assert final.fact_checks[0].draft_version == 3


def test_fact_check_fails_once_then_passes(tmp_path):
    final, llm, sink = run(tmp_path, {"fact_checker": [FAIL, PASS]})
    assert short(sink) == "RWEFWFP"
    assert [d.mode for d in final.drafts] == ["initial", "fact_fix"]
    assert len(llm.calls_for("editor")) == 1                         # editor not called after the fix
    assert final.fact_checks[1].draft_version == 2
    assert (final.status, final.published_version, final.stop_reason) == ("published", 2, "fact_check_passed")


def test_fact_check_fails_twice(tmp_path):
    final, _, sink = run(tmp_path, {"fact_checker": [FAIL, FAIL]})
    assert short(sink) == "RWEFWFP"
    assert final.status == "published_with_warnings" and final.stop_reason == "fact_check_failed"
    article = (tmp_path / "run" / "article.md").read_text()
    assert "## Fact-check warnings" in article and "**unsupported**: u0" in article
    assert sink.events[-1].data["article_markdown"] == article


def test_worst_legal_path(tmp_path):
    final, _, sink = run(tmp_path, {"editor": [REVISE] * 4, "fact_checker": [FAIL, FAIL]})
    assert short(sink) == "RWEWEWEWEFWFP"
    assert final.step_count == 12 == max_steps(final, AgentDeps(llm=None, config=Config()))
    assert final.status != "failed" and final.halt is None
    assert final.revision_round == 3 and len(final.drafts) == 5      # max_revisions + 2


def test_max_revisions_zero(tmp_path):
    final, _, sink = run(tmp_path, {"editor": [REVISE]}, max_revisions=0)
    assert max_steps(final, AgentDeps(llm=None, config=Config())) == 6
    assert short(sink) == "RWEFP"
    assert len(final.reviews) == 1 and final.revision_round == 0
    assert final.stop_reason == "revision_budget_exhausted"


def test_max_revisions_zero_worst_path_fits_cap(tmp_path):
    final, _, _ = run(tmp_path, {"editor": [REVISE], "fact_checker": [FAIL, FAIL]}, max_revisions=0)
    assert final.step_count == 6 and final.status == "published_with_warnings"


# --------------------------------------------------------------------------- guards

def test_token_budget_halt_makes_no_llm_call(tmp_path):
    cfg = Config(token_estimates={"researcher": 4000, "writer": 6000, "editor": 10**6, "fact_checker": 6000})
    final, llm, sink = run(tmp_path, config=cfg)
    assert short(sink) == "RWP"
    assert llm.calls_for("editor") == []
    assert final.halt == "token_budget" and final.stop_reason == "token_budget"
    assert final.status == "published_with_warnings"
    assert "not fact-checked" in (tmp_path / "run" / "article.md").read_text()
    assert {"reason": "token_budget"} in [e.data for e in sink.events if e.event == "guard"]


def test_token_budget_uses_mean_of_previous_calls(tmp_path):
    # Writer runs once; its real tokens become the estimate for the revision writer.
    final, llm, _ = run(tmp_path, {"editor": [REVISE] * 4})
    w_tokens = [c.prompt_tokens + c.completion_tokens for c in final.calls if c.agent == "writer"]
    from pipeline.graph import estimate_next_call
    assert estimate_next_call(final, "writer", AgentDeps(llm=None, config=Config())) == round(sum(w_tokens) / len(w_tokens))


def test_cancel_before_start(tmp_path):
    tok = CancelToken()
    tok.cancel()
    final, llm, sink = run(tmp_path, cancel=tok)
    assert llm.calls == [] and final.status == "cancelled" and final.stop_reason == "cancelled"
    out = tmp_path / "run"
    assert (out / "state.json").exists() and (out / "trace.json").exists() and not (out / "article.md").exists()
    assert sink.events[-1].data["article_markdown"] is None


def test_cancel_mid_run(tmp_path):
    tok = CancelToken()

    def write_then_cancel(messages):
        tok.cancel()
        return {"title": "T", "markdown": "## Intuition\n\nx [S1]\n"}

    final, llm, sink = run(tmp_path, {"writer": [write_then_cancel]}, cancel=tok)
    assert short(sink) == "RWP" and llm.calls_for("editor") == []
    assert final.status == "cancelled" and final.published_version is None


def test_step_limit_safety_net(tmp_path):
    final, _, sink = run(tmp_path, {"editor": [REVISE] * 4}, config=Config(max_steps=5))
    assert final.halt == "step_limit" and final.step_count == 5
    assert final.status == "published_with_warnings"


# --------------------------------------------------------------------------- errors (§6.6)

def test_agent_error_before_any_draft(tmp_path):
    final, _, sink = run(tmp_path, {"researcher.queries": ["x", "y", "z"]})
    assert final.status == "failed" and final.stop_reason == "agent_error:researcher"
    assert len(final.calls) == 3 and final.step_count == 1          # failed attempts kept
    assert not (tmp_path / "run" / "article.md").exists()
    assert sink.names()[-1] == "run_finished"


def test_agent_error_after_a_draft(tmp_path):
    final, _, sink = run(tmp_path, {"editor": [REVISE, "bad", "bad", "bad"]})
    assert short(sink) == "RWEWEP"
    assert final.status == "published_with_warnings"
    assert final.stop_reason.startswith("agent_error:") and final.stop_reason == "agent_error:editor"
    assert final.published_version == 1                             # best reviewed draft
    assert [c.attempt for c in final.calls if c.agent == "editor"][-3:] == [1, 2, 3]


def test_writer_error_on_fact_fix_publishes_checked_draft(tmp_path):
    final, _, _ = run(tmp_path, {"fact_checker": [FAIL], "writer": [{"title": "T", "markdown": "## A\n\nx\n"}, "!", "!", "!"]})
    assert final.status == "published_with_warnings" and final.stop_reason == "agent_error:writer"
    assert final.published_version == 1


# --------------------------------------------------------------------------- editor rules in the graph

def test_rule_override_in_graph(tmp_path):
    final, _, _ = run(tmp_path, {"editor": [ed("approve", depth=5), APPROVE]})
    assert final.reviews[0].llm_verdict == "approve" and final.reviews[0].verdict == "revise"
    assert final.revision_round == 1


def test_format_issue_forces_revise_in_graph(tmp_path):
    bad = {"title": "T", "markdown": "## Intuition\n\nToo short [S1].\n"}
    final, _, _ = run(tmp_path, {"writer": [bad]})
    assert final.reviews[0].scores["depth"] == 9 and final.reviews[0].verdict == "revise"
    assert final.revision_round == 1 and final.status == "published"


# --------------------------------------------------------------------------- routers and events

def _state(**kw):
    d = Draft(version=1, mode=kw.pop("mode", "initial"), title="t", markdown="m", word_count=1)
    return make_state(drafts=[d], **kw)


@pytest.mark.parametrize("router,kw,expected", [
    (after_researcher, {}, "writer"),
    (after_writer, {}, "editor"),
    (after_writer, {"mode": "fact_fix"}, "fact_checker"),
    (after_writer, {"writer_mode": "fact_fix"}, "editor"),          # reads the draft's mode, not writer_mode
    (after_editor, {"writer_mode": "revision"}, "writer"),
    (after_editor, {}, "fact_checker"),
    (after_fact_checker, {"writer_mode": "fact_fix"}, "writer"),
    (after_fact_checker, {}, "publish"),
    (after_editor, {"writer_mode": "revision", "halt": "cancelled"}, "publish"),
    (after_writer, {"halt": "token_budget"}, "publish"),
])
def test_routers_are_pure(router, kw, expected):
    s = _state(**kw)
    before = s.model_dump()
    assert router(s) == expected
    assert s.model_dump() == before
    assert halted(s) == ("publish" if s.halt else None)


def test_every_event_validates_and_ends_with_run_finished(tmp_path):
    final, _, sink = run(tmp_path, {"editor": [REVISE, APPROVE], "fact_checker": [FAIL, PASS]})
    events = read_jsonl(tmp_path / "run" / "events.jsonl")
    assert events == sink.events and events[-1].event == "run_finished"
    assert [e.id for e in events] == list(range(1, len(events) + 1))
    for e in events:
        assert isinstance(e.payload(), EVENT_MODELS[e.event])
    assert sum(e.event == "call" for e in events) == len(final.calls)
    lines = (tmp_path / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == len(final.calls)


@pytest.mark.parametrize("profile", all_profiles(), ids=lambda p: p.id)
def test_every_post_type_end_to_end(tmp_path, profile):
    final, _, sink = run(tmp_path, post_type=profile.id)
    assert final.status == "published" and short(sink) == "RWEFP"
    assert final.reviews[0].issues == []                            # mock output passes format_check
