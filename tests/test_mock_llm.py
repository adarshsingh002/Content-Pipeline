from __future__ import annotations

import json
import re

import pytest

from pipeline.llm.client import LLMTransportError
from pipeline.llm.mock import MockLLM, MockScriptExhausted
from pipeline.post_types import all_profiles
from pipeline.state import count_words

MSG = [{"role": "system", "content": "You are the editor. Reply in JSON."},
       {"role": "user", "content": "Review this draft."}]
REVISE = {"scores": {"accuracy": 5}, "verdict": "revise", "issues": ["Section X lacks depth."]}
APPROVE = {"scores": {"accuracy": 9}, "verdict": "approve", "issues": []}
FAIL = {"checks": [{"claim": "c", "status": "contradicted", "source_ids": [], "note": "n"}]}
PASS = {"checks": [{"claim": "c", "status": "supported", "source_ids": ["S1"], "note": None}]}


def test_scripted_responses_returned_in_order_per_agent():
    llm = MockLLM(script={"editor": [REVISE, REVISE, APPROVE], "fact_checker": [FAIL, PASS]})
    seq = [("editor", REVISE), ("fact_checker", FAIL), ("editor", REVISE),
           ("editor", APPROVE), ("fact_checker", PASS)]
    for agent, expected in seq:
        text, usage = llm.chat(MSG, json_mode=True, agent=agent)
        assert json.loads(text) == expected
        assert usage.prompt_tokens > 0 and usage.completion_tokens > 0
    assert [c.agent for c in llm.calls] == [a for a, _ in seq]
    assert all(c.scripted for c in llm.calls)
    assert llm.remaining("editor") == 0


def test_falls_back_to_default_after_script_is_used_up():
    llm = MockLLM(script={"editor": [REVISE]})
    assert json.loads(llm.chat(MSG, agent="editor")[0])["verdict"] == "revise"
    second = json.loads(llm.chat(MSG, agent="editor")[0])
    assert second["verdict"] == "approve" and not llm.calls[-1].scripted


def test_strict_mode_raises_when_exhausted():
    llm = MockLLM(script={"editor": [APPROVE]}, strict=True)
    llm.chat(MSG, agent="editor")
    with pytest.raises(MockScriptExhausted):
        llm.chat(MSG, agent="editor")


def test_entry_kinds_string_exception_and_callable():
    seen = []
    llm = MockLLM(script={"writer": [
        "not json at all",
        LLMTransportError("connection reset"),
        LLMTransportError,
        lambda messages: seen.append(messages) or {"title": "T", "markdown": "# T"},
    ]})
    assert llm.chat(MSG, agent="writer")[0] == "not json at all"
    with pytest.raises(LLMTransportError, match="connection reset"):
        llm.chat(MSG, agent="writer")
    with pytest.raises(LLMTransportError):
        llm.chat(MSG, agent="writer")
    assert json.loads(llm.chat(MSG, agent="writer")[0])["title"] == "T"
    assert seen == [MSG]
    assert [c.error is not None for c in llm.calls] == [False, True, True, False]


def test_step_specific_script_wins_over_agent_script():
    llm = MockLLM(script={"researcher.queries": [{"queries": ["a"]}], "researcher": [{"x": 1}]})
    assert json.loads(llm.chat(MSG, agent="researcher", step="queries")[0]) == {"queries": ["a"]}
    assert json.loads(llm.chat(MSG, agent="researcher", step="notes")[0]) == {"x": 1}


def test_calls_record_prompts_for_context_tests():
    llm = MockLLM()
    llm.chat(MSG, model="m", temperature=0.2, json_mode=True, agent="editor")
    call = llm.calls_for("editor")[0]
    assert call.messages == MSG and call.model == "m" and call.temperature == 0.2 and call.json_mode
    assert "Review this draft." in call.prompt


def test_defaults_are_deterministic():
    a, b = MockLLM(post_type="blog", topic="KMP"), MockLLM(post_type="blog", topic="KMP")
    for agent in ("researcher", "researcher", "writer", "editor", "fact_checker"):
        assert a.chat(MSG, agent=agent) == b.chat(MSG, agent=agent)


def test_unknown_agent_without_script_raises():
    with pytest.raises(MockScriptExhausted):
        MockLLM().chat(MSG, agent="publisher")


# ------------------------------------------------------- default content per post type

@pytest.mark.parametrize("profile", all_profiles(), ids=lambda p: p.id)
def test_default_responses_fit_each_profile(profile):
    llm = MockLLM(post_type=profile.id, topic="segment tree with lazy propagation")
    queries = json.loads(llm.chat(MSG, agent="researcher", step="queries")[0])["queries"]
    assert len(queries) == profile.research.n_queries
    notes = json.loads(llm.chat(MSG, agent="researcher", step="notes")[0])
    assert 6 <= len(notes["key_points"]) <= 15
    checks = json.loads(llm.chat(MSG, agent="fact_checker")[0])["checks"]
    lo, hi = profile.fact_check.claims
    assert lo <= len(checks) <= hi and all(c["status"] == "supported" for c in checks)

    draft = json.loads(llm.chat(MSG, agent="writer")[0])
    md = draft["markdown"]
    assert draft["title"]
    w_lo, w_hi = profile.words
    assert w_lo <= count_words(md) <= w_hi

    has_code = "```" in md
    if profile.code == "required":
        assert has_code
    if profile.code == "none":
        assert not has_code

    headings = [h.strip().lower() for h in re.findall(r"^##\s+(.+)$", md, flags=re.M)]
    assert headings == [s.lower() for s in profile.sections]
    if profile.id not in ("linkedin", "thread"):
        assert re.search(r"\[S\d+", md)

    if profile.id == "thread":
        posts = [p for p in md.strip().split("\n\n") if p.strip()]
        assert profile.limits["posts_min"] <= len(posts) <= profile.limits["posts_max"]
        n = len(posts)
        for k, post in enumerate(posts, start=1):
            assert post.startswith(f"{k}/{n} ")
            assert len(post) <= profile.limits["max_chars_per_post"]
