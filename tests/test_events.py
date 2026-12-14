from __future__ import annotations

import io
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from pipeline.events import (
    EVENT_MODELS, ConsoleSink, DraftEvent, Emitter, Event, JsonlSink, ListSink, ResearchEvent, read_jsonl,
)
from pipeline.state import AgentCall, Draft, ResearchNotes, Source

# SPEC §10.3, field by field. "x?" fields are optional.
DRAFT = ["version", "mode", "title", "markdown", "word_count"]
SPEC_EVENTS = {
    "node_started": ["node", "step", "round", "mode"],
    "node_finished": ["node", "step", "summary"],
    "research": ["queries", "key_points", "subtopics", "examples", "complexity_facts", "pitfalls", "sources"],
    "draft": DRAFT + ["revision_round"],
    "review": ["round", "draft_version", "scores", "overall", "llm_verdict", "verdict", "issues", "resolved_previous"],
    "fact_check": ["draft_version", "checks", "support_rate", "compile", "passed"],
    "call": ["agent", "round", "prompt_tokens", "completion_tokens", "latency_ms", "cost_usd", "model", "attempt"],
    "guard": ["reason"],
    "run_finished": ["status", "stop_reason", "article_markdown", "best_version", "total_tokens"],
    "error": ["message", "node"],
}
INDEX_HTML = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(encoding="utf-8")


def test_event_names_match_spec():
    assert set(EVENT_MODELS) == set(SPEC_EVENTS) | {"research_activity"}


@pytest.mark.parametrize("name", list(SPEC_EVENTS))
def test_event_field_names_match_spec(name):
    assert list(EVENT_MODELS[name].model_fields) == SPEC_EVENTS[name]


def test_frontend_handles_every_spec_event():
    handled = set(re.findall(r'case "(\w+)":', INDEX_HTML))
    assert set(SPEC_EVENTS) <= handled


def test_research_event_drops_source_content():
    notes = ResearchNotes(queries=["q"], key_points=["k [S1]"], subtopics=[], examples=[], complexity_facts=[],
                          pitfalls=[], sources=[Source(id="S1", title="t", url=None, snippet="s", content="SECRET")])
    ev = Event.build(1, "research", ResearchEvent.from_notes(notes))
    assert ev.data["sources"][0] == {
        "id": "S1", "title": "t", "url": None, "snippet": "s",
        "quality_score": None, "quality_tier": None, "quality_breakdown": None,
    }
    with pytest.raises(ValidationError):                    # passing content directly is rejected
        Event.build(2, "research", notes)


def test_optional_fields_omitted_when_none():
    assert Event.build(1, "node_started", {"node": "editor", "step": 3}).data == {"node": "editor", "step": 3}
    w = Event.build(2, "node_started", {"node": "writer", "step": 2, "round": 1, "mode": "revision"})
    assert w.data == {"node": "writer", "step": 2, "round": 1, "mode": "revision"}
    assert "node" not in Event.build(3, "error", {"message": "boom"}).data
    # required-but-nullable fields stay as null
    rf = Event.build(4, "run_finished", {"status": "failed", "stop_reason": None, "article_markdown": None,
                                         "best_version": None, "total_tokens": 0})
    assert rf.data["article_markdown"] is None and "best_version" in rf.data


def test_draft_event_from_draft():
    d = Draft(version=2, mode="revision", title="T", markdown="m", word_count=1)
    ev = Event.build(1, "draft", DraftEvent.from_draft(d, revision_round=1))
    assert ev.data == {**d.model_dump(), "revision_round": 1}


@pytest.mark.parametrize("name,data", [
    ("nonsense", {}),
    ("guard", {"reason": "x", "extra": 1}),
    ("node_started", {"node": "planner", "step": 1}),
    ("run_finished", {"status": "running", "stop_reason": None, "article_markdown": None,
                      "best_version": None, "total_tokens": 0}),
])
def test_invalid_events_rejected(name, data):
    with pytest.raises((ValueError, ValidationError)):
        Event.build(1, name, data)


def test_emitter_ids_sinks_and_jsonl_roundtrip(tmp_path):
    lst, out = ListSink(), io.StringIO()
    path = tmp_path / "r" / "events.jsonl"
    em = Emitter([lst, JsonlSink(path), ConsoleSink(out)])
    em.emit("node_started", {"node": "researcher", "step": 1})
    em.emit("call", AgentCall(agent="researcher", round=0, prompt_tokens=10, completion_tokens=5,
                              latency_ms=12.5, cost_usd=0.0, model="mock-1", attempt=1))
    em.emit("guard", {"reason": "token_budget"})

    assert [e.id for e in lst.events] == [1, 2, 3]
    assert lst.names() == ["node_started", "call", "guard"]
    assert read_jsonl(path) == lst.events
    for e in lst.events:
        assert isinstance(e.payload(), EVENT_MODELS[e.event])
    printed = out.getvalue().splitlines()
    assert printed[0].endswith("researcher") and "guard: token_budget" in printed[2]


def test_console_sink_can_hide_calls():
    out = io.StringIO()
    Emitter([ConsoleSink(out, show_calls=False)]).emit(
        "call", {"agent": "a", "round": 0, "prompt_tokens": 1, "completion_tokens": 1, "latency_ms": 1.0,
                 "cost_usd": 0.0, "model": "m", "attempt": 1})
    assert out.getvalue() == ""
