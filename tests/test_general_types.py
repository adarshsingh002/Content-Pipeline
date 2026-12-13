"""General-topic post types: profiles, neutral prompts, per-profile research/compile rules, API shape."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from golden_support import GOLDEN, OLD_TYPES
from helpers import make_deps, make_state
from test_fact_checker import GOOD_CPP, run_fc, with_markdown
from test_editor import written

from pipeline import Config
from pipeline.agents.base import AgentError
from pipeline.agents.researcher import Researcher
from pipeline.api import create_app
from pipeline.format_check import format_check
from pipeline.graph import run_pipeline
from pipeline.llm.mock import MockLLM
from pipeline.post_types import (FRONTEND_FIELDS, NEUTRAL_MIN_THRESHOLD, PostTypeProfile, get_profile,
                                 load_post_types)

NEW_TYPES = ["explainer", "biography", "news_brief", "report"]


# --------------------------------------------------------------------------- profiles

@pytest.mark.parametrize("pid", NEW_TYPES)
def test_new_profile_loads_and_is_general(pid):
    p = get_profile(pid)
    assert isinstance(p, PostTypeProfile)
    assert p.general and p.neutrality and p.code == "none" and not p.compiles_code
    assert p.fact_check.threshold >= max(NEUTRAL_MIN_THRESHOLD, get_profile("tutorial").fact_check.threshold)
    assert p.sections and p.audiences and p.examples and p.editor_rubric.strip() and p.writer_guidance.strip()
    assert "C++" not in p.writer_guidance and "ICPC" not in p.writer_guidance
    assert "complexity" not in " ".join(p.sections).lower()


def test_biography_is_the_strictest_and_news_brief_short():
    assert get_profile("biography").fact_check.threshold == 0.90
    lo, hi = get_profile("news_brief").words
    assert hi <= 500


def test_neutrality_profile_with_low_threshold_is_rejected():
    raw = get_profile("explainer").model_dump()
    raw["fact_check"] = {"claims": (5, 9), "threshold": 0.80}
    with pytest.raises(ValueError, match="threshold"):
        PostTypeProfile.model_validate(raw)


def test_original_profiles_keep_legacy_behaviour():
    for pid in ("tutorial", "editorial", "cheatsheet"):
        r = get_profile(pid).research_requires
        assert (r.complexity_facts, r.min_examples, r.pitfalls) == (True, 2, True)
        assert get_profile(pid).code_instruction == " of complete ICPC-style C++17 (```cpp)"
    for pid in ("blog", "linkedin", "thread"):
        r = get_profile(pid).research_requires
        assert (r.complexity_facts, r.min_examples, r.pitfalls) == (False, 0, False)
    assert not any(get_profile(p).general or get_profile(p).neutrality for p in OLD_TYPES)


# --------------------------------------------------------------------------- end to end (offline)

@pytest.mark.parametrize("pid", NEW_TYPES)
def test_pipeline_runs_for_new_type(pid, tmp_path):
    p = get_profile(pid)
    llm = MockLLM(post_type=pid, topic="the 2019 budget")
    deps, sink = make_deps(llm, post_type=pid)
    state = make_state(pid, topic="the 2019 budget", context="")
    final = run_pipeline(state, deps, runs_dir=tmp_path, sinks=[sink])
    assert final.status == "published", final.stop_reason
    draft = final.drafts[-1]
    assert format_check(p, draft) == []
    assert final.fact_checks[-1].compile is None
    assert "O(log n)" not in "".join(final.research.key_points + final.research.complexity_facts)
    names = sink.names()
    assert names[0] == "node_started" and names[-1] == "run_finished"
    assert {n for n in names} <= {"node_started", "node_finished", "research", "draft", "review", "fact_check",
                                  "call", "guard", "run_finished", "error"}


# --------------------------------------------------------------------------- researcher: per-profile rules, planning

def notes(**kw):
    base = dict(key_points=[f"Fact {i} [S1]" for i in range(6)], subtopics=[], examples=[], complexity_facts=[],
                pitfalls=[])
    return {**base, **kw}


def run_researcher(pid, script):
    llm = MockLLM(post_type=pid, script=script)
    deps, _ = make_deps(llm, post_type=pid)
    return Researcher(deps)(make_state(pid)), llm


def test_general_type_does_not_need_complexity_examples_or_pitfalls():
    upd, _ = run_researcher("news_brief", {"researcher.notes": [notes()]})
    assert upd["research"].complexity_facts == [] and upd["research"].pitfalls == []


def test_technical_type_still_requires_them():
    with pytest.raises(AgentError, match="missing required notes"):
        run_researcher("tutorial", {"researcher.notes": [notes()] * 3})


def test_each_profile_requirement_is_enforced():
    with pytest.raises(AgentError, match=r"examples \(need >= 3\)"):
        run_researcher("biography", {"researcher.notes": [notes(pitfalls=["a dispute"], examples=["one"])] * 3})
    upd, _ = run_researcher("biography", {"researcher.notes": [notes(pitfalls=["a dispute"], examples=list("abc"))]})
    assert upd["research"].pitfalls == ["a dispute"]


def test_planning_call_asks_for_angles_only_for_planning_profiles():
    _, llm = run_researcher("biography", None)
    q = llm.calls_for("researcher", "queries")[0]
    text = q.prompt
    assert "angles" in text and "timeline" in text and "criticism and support" in text
    assert "time/space complexity" not in text
    _, llm = run_researcher("tutorial", None)
    assert "angles" not in llm.calls_for("researcher", "queries")[0].prompt


def test_queries_reply_without_angles_still_validates():
    upd, _ = run_researcher("explainer", {"researcher.queries": [{"queries": ["a b", "c d"]}]})
    assert upd["research"].queries == ["a b", "c d"]


def test_research_notes_shape_is_backward_compatible():
    upd, _ = run_researcher("explainer", None)
    assert set(upd["research"].model_dump()) == {"queries", "key_points", "subtopics", "examples",
                                                 "complexity_facts", "pitfalls", "sources"}


# --------------------------------------------------------------------------- neutrality in prompts

@pytest.mark.parametrize("pid", ["biography", "news_brief"])
def test_neutrality_rules_reach_every_agent(pid, tmp_path):
    llm = MockLLM(post_type=pid, topic="x")
    deps, _ = make_deps(llm, post_type=pid)
    run_pipeline(make_state(pid, topic="x", context=""), deps, runs_dir=tmp_path)
    for agent in ("researcher", "writer", "editor", "fact_checker"):
        system = next(c for c in llm.calls if c.agent == agent).messages[0]["content"]
        assert "Neutrality rules" in system, agent
    writer = next(c for c in llm.calls if c.agent == "writer").messages[0]["content"]
    assert "Attribute every contested" in writer and "competing viewpoints" in writer
    researcher = next(c for c in llm.calls if c.agent == "researcher" and c.step == "notes").messages[1]["content"]
    assert "REQUIRES" not in researcher or "complexity fact" not in researcher


def test_no_neutrality_text_for_original_types(tmp_path):
    llm = MockLLM(post_type="tutorial", topic="x")
    deps, _ = make_deps(llm)
    run_pipeline(make_state(topic="x"), deps, runs_dir=tmp_path)
    assert all("Neutrality" not in m["content"] for c in llm.calls for m in c.messages)


# --------------------------------------------------------------------------- fact-checker: compile only for code profiles

def test_code_free_profile_skips_compile_even_with_a_cpp_block(monkeypatch):
    seen = []

    def fake(blocks, cxx):
        seen.append(blocks)
        from pipeline.agents.fact_checker import CompileResult
        return CompileResult(None)

    monkeypatch.setattr("pipeline.agents.fact_checker.compile_cpp", fake)
    s = with_markdown(written("explainer"), "Intro [S1].\n\n" + GOOD_CPP + "\n")
    upd, _, _ = run_fc(s, cxx="/usr/bin/g++")
    assert seen == [[]] and upd["fact_checks"][0].compile is None
    s = with_markdown(written("tutorial"), "Intro [S1].\n\n" + GOOD_CPP + "\n")
    run_fc(s, cxx="/usr/bin/g++")
    assert len(seen[-1]) == 1                                         # a code profile still compiles


# --------------------------------------------------------------------------- API shape

def test_api_post_types_same_shape_and_old_types_unchanged(tmp_path):
    with TestClient(create_app(mock=True, runs_dir=tmp_path, config=Config())) as c:
        got = c.get("/api/post-types").json()
    assert [p["id"] for p in got][:6] == OLD_TYPES and [p["id"] for p in got][6:] == NEW_TYPES
    assert all(set(p) - {"emotions"} == set(FRONTEND_FIELDS) for p in got)
    assert [p["id"] for p in got if "emotions" in p] == ["linkedin"]       # additive, and only where offered
    want = json.loads((GOLDEN / "static.json").read_text())["post_types"]
    assert {p["id"]: {k: v for k, v in p.items() if k != "emotions"} for p in got if p["id"] in OLD_TYPES} == want


@pytest.mark.parametrize("pid", NEW_TYPES)
def test_api_accepts_new_types_with_same_request_and_events(pid, tmp_path):
    import time
    app = create_app(mock=True, runs_dir=tmp_path, mock_latency_s=0, cxx=None, config=Config())
    with TestClient(app) as c:
        body = {"post_type": pid, "topic": "a topic", "audience": get_profile(pid).default_audience}
        r = c.post("/api/runs", json=body)
        assert r.status_code == 202
        rid = r.json()["run_id"]
        for _ in range(500):
            if c.get(f"/api/runs/{rid}").json()["status"] != "running":
                break
            time.sleep(0.02)
        assert c.get(f"/api/runs/{rid}").json()["status"] == "published"
        assert c.get(f"/api/runs/{rid}/article.md").status_code == 200
