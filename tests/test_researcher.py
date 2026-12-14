from __future__ import annotations

import pytest
from helpers import CONTEXT, apply, make_deps, make_state

from pipeline.agents.base import AgentError
from pipeline.agents.researcher import Researcher
from pipeline.llm.mock import MockLLM
from pipeline.post_types import all_profiles, get_profile
from pipeline.tools.search import (
    CONTENT_MAX, SNIPPET_MAX, MockSearch, RawResult, TavilySearch, WikiDDGSearch, default_backend, html_to_text,
    normalise_url, search_sources,
)


class FakeBackend:
    name = "fake"

    def __init__(self, results: dict[str, list[RawResult]], fetched: str | None = None):
        self.results, self.fetched, self.fetch_calls = results, fetched, []

    def search(self, query, k):
        if query == "boom":
            raise RuntimeError("search down")
        return self.results.get(query, [])[:k]

    def fetch(self, url):
        self.fetch_calls.append(url)
        if self.fetched is None:
            raise RuntimeError("fetch failed")
        return self.fetched


# --------------------------------------------------------------------------- search

def test_dedupe_by_url_and_title_and_round_robin():
    b = FakeBackend({
        "a": [RawResult(title="A1", url="https://www.x.com/p/"), RawResult(title="A2", url="https://x.com/q")],
        "b": [RawResult(title="B1", url="http://x.com/p"),        # same URL as A1 after normalising
              RawResult(title="a1", url="https://y.com/z"),       # same title as A1
              RawResult(title="B3", url="https://y.com/3")],
    })
    srcs = search_sources(["a", "b"], 10, b)
    assert [s.title for s in srcs] == ["A1", "A2", "B3"]
    assert [s.id for s in srcs] == ["S1", "S2", "S3"]


def test_round_robin_lets_every_query_contribute():
    b = FakeBackend({q: [RawResult(title=f"{q}{i}", url=f"https://{q}.com/{i}") for i in range(5)] for q in "abc"})
    assert [s.title for s in search_sources(["a", "b", "c"], 4, b)] == ["a0", "b0", "c0", "a1"]


def test_truncation_and_content_fallbacks():
    long = "word " * 2000
    b = FakeBackend({"q": [RawResult(title="T", url="https://t.com", snippet=long, content=long),
                           RawResult(title="U", url="https://u.com", snippet="short snip"),
                           RawResult(title="V", url=None, snippet="no url")]})
    s1, s2, s3 = search_sources(["q"], 3, b)
    assert len(s1.snippet) <= SNIPPET_MAX and len(s1.content) <= CONTENT_MAX
    assert s2.content == "short snip"                       # fetch failed -> snippet
    assert s3.content == "no url" and b.fetch_calls == ["https://u.com"]
    b2 = FakeBackend({"q": [RawResult(title="U", url="https://u.com", snippet="s")]}, fetched="<b>page</b> text")
    assert search_sources(["q"], 1, b2)[0].content == "<b>page</b> text"


def test_failing_query_does_not_sink_search():
    b = FakeBackend({"ok": [RawResult(title="T", url="https://t.com")]})
    assert len(search_sources(["boom", "ok"], 5, b)) == 1


def test_backend_selection(monkeypatch):
    assert isinstance(default_backend(mock=True), MockSearch)
    assert isinstance(default_backend(), WikiDDGSearch)
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-x")
    assert isinstance(default_backend(), TavilySearch)


def test_helpers():
    assert normalise_url("https://www.A.com/x/?q=1") == "a.com/x?q=1"
    assert html_to_text("<html><script>x()</script><p>Hi &amp; bye</p></html>") == "Hi & bye"


# --------------------------------------------------------------------------- researcher

@pytest.mark.parametrize("profile", all_profiles(), ids=lambda p: p.id)
def test_researcher_counts_from_profile(profile):
    deps, sink = make_deps(post_type=profile.id)
    state = make_state(profile.id)
    upd = Researcher(deps)(state)
    notes = upd["research"]
    assert len(notes.queries) == profile.research.n_queries
    assert 1 <= len(notes.sources) <= profile.research.max_sources
    assert all(len(s.snippet) <= SNIPPET_MAX and len(s.content) <= CONTENT_MAX for s in notes.sources)
    assert 6 <= len(notes.key_points) <= 15
    assert [n for n in sink.names() if n != "research_activity"] == [
        "node_started", "call", "call", "research", "node_finished"
    ]
    assert "research_activity" in sink.names()
    research_ev = next(e.data for e in sink.events if e.event == "research")
    assert all("content" not in s for s in research_ev["sources"])
    apply(state, upd)                                           # updates are valid state


def test_researcher_prompts_see_only_its_context():
    deps, _ = make_deps()
    Researcher(deps)(make_state())
    q, n = deps.llm.calls
    assert f"exactly {get_profile('tutorial').research.n_queries}" in q.prompt
    assert "FULL TEXT" not in n.prompt                          # notes see snippets, not content
    assert "[S1]" in n.prompt and CONTEXT in n.prompt


def test_extra_queries_trimmed_and_key_points_capped():
    llm = MockLLM(script={"researcher.queries": [{"queries": [f"q{i}" for i in range(20)]}],
                          "researcher.notes": [{"key_points": [f"k{i} [S1]" for i in range(30)],
                                                "examples": ["e1", "e2"], "complexity_facts": ["c"],
                                                "pitfalls": ["p"]}]})
    upd = Researcher(make_deps(llm)[0])(make_state())
    assert len(upd["research"].queries) == 6 and len(upd["research"].key_points) == 15


def test_technical_notes_requirements_enforced_by_retry():
    thin = {"key_points": ["k [S1]"] * 6, "examples": ["only one"], "complexity_facts": [], "pitfalls": []}
    good = {**thin, "examples": ["e1", "e2"], "complexity_facts": ["O(log n) [S1]"], "pitfalls": ["p"]}
    llm = MockLLM(script={"researcher.notes": [thin, good]})
    upd = Researcher(make_deps(llm)[0])(make_state())
    assert upd["research"].examples == ["e1", "e2"]
    feedback = llm.calls_for("researcher", "notes")[1].messages[-1]["content"]
    assert "complexity_facts" in feedback and "pitfalls" in feedback and "examples" in feedback


def test_light_types_need_no_complexity():
    notes = {"key_points": ["k"] * 6}
    llm = MockLLM(post_type="thread", script={"researcher.notes": [notes]})
    upd = Researcher(make_deps(llm, post_type="thread")[0])(make_state("thread"))
    assert upd["research"].complexity_facts == []


def test_researcher_gives_up_cleanly():
    llm = MockLLM(script={"researcher.queries": ["x", "y", "z"]})
    with pytest.raises(AgentError) as ei:
        Researcher(make_deps(llm)[0])(make_state())
    assert ei.value.agent == "researcher" and len(ei.value.calls) == 3


def test_score_source_tiers_and_edge_cases():
    from pipeline.tools.search import score_source
    # Highly relevant authoritative source -> high (50 + 30 + 20 = 100)
    s, t, bd = score_source('Segment Trees and Lazy Propagation', 'https://cp-algorithms.com/data_structures/segment_tree.html', 'Segment tree lazy propagation', 'Full page content ' * 20, 'Segment Trees and Lazy Propagation')
    assert s >= 75 and t == 'high' and bd['content_richness'] == 20
    # Irrelevant authoritative source -> not high (0 + 30 + 20 = 50 -> medium)
    s2, t2, _ = score_source('Tax Filing', 'https://www.irs.gov/taxes', 'Income tax forms', 'Long content ' * 20, 'Segment Trees')
    assert s2 == 50 and t2 == 'medium'
    # Missing URL and snippet -> low
    s3, t3, _ = score_source('Unrelated', None, '', '', 'Segment Trees')
    assert s3 < 45 and t3 == 'low'

