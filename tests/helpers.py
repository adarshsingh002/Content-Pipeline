"""Shared builders for agent tests."""

from __future__ import annotations

from pipeline import Config
from pipeline.agents.base import AgentDeps
from pipeline.events import Emitter, ListSink
from pipeline.llm.mock import MockLLM
from pipeline.post_types import get_profile
from pipeline.state import PipelineState
from pipeline.tools.search import MockSearch

CONTEXT = "Assume readers know prefix sums. ZEBRA-BRIEF-7731 mention the Codeforces round."


def make_state(post_type: str = "tutorial", **kw) -> PipelineState:
    p = get_profile(post_type)
    base = dict(run_id="t", post_type=post_type, topic="segment tree", context=CONTEXT,
                audience=p.default_audience)
    return PipelineState(**{**base, **kw})


def make_deps(llm: MockLLM | None = None, *, post_type: str = "tutorial", cxx: str | None = None,
              **kw) -> tuple[AgentDeps, ListSink]:
    sink = ListSink()
    llm = llm or MockLLM(post_type=post_type, topic="segment tree")
    deps = AgentDeps(llm=llm, config=Config(), emitter=Emitter([sink]), search=kw.pop("search", MockSearch()),
                     cxx=cxx, sleep=lambda _: None, **kw)
    return deps, sink


def apply(state: PipelineState, updates: dict) -> PipelineState:
    return PipelineState.model_validate({**state.model_dump(), **{k: v for k, v in updates.items()}})
