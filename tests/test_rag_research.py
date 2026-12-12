"""RAGResearch (scrape -> chunk -> index -> retrieve -> Sources) and its place in the Researcher."""

from __future__ import annotations

import httpx
import pytest
from helpers import make_deps, make_state
from pydantic import ValidationError

from pipeline import Config, RagConfig, load_config
from pipeline.agents.base import AgentDeps
from pipeline.agents.researcher import Researcher
from pipeline.events import Emitter, ListSink
from pipeline.graph import run_pipeline
from pipeline.llm.mock import MockLLM
from pipeline.rag import MockEmbedder, PageFetcher, RAGResearch, RobotsCache, ScoredChunk
from pipeline.rag.chunking import Chunk
from pipeline.rag.embedders import EmbeddingError
from pipeline.state import Source
from pipeline.tools.search import CONTENT_MAX, SNIPPET_MAX, MockSearch, RawResult

PAGES = {
    "modi-wiki": ("Narendra Modi — Wikipedia", "https://en.wikipedia.org/wiki/Narendra_Modi",
                  ("Narendra Modi served as Prime Minister of India from 2014. " * 3
                   + "The goods and services tax was introduced in 2017 as a national indirect tax reform. " * 3
                   + "Demonetisation in November 2016 withdrew high value notes; economists disagree about its effect. " * 3
                   + "Supporters credit infrastructure and welfare schemes while critics cite press freedom concerns. " * 3) * 3),
    "economy": ("India economy report", "https://example.org/economy",
                "GDP growth averaged about six percent over the decade according to official statistics. " * 20),
    "pasta": ("Pasta recipes", "https://example.org/pasta", "Boil water, add salt, cook the pasta for ten minutes. " * 30),
}


class FakeBackend:
    name = "fake"

    def __init__(self, pages=PAGES, fail_queries=()):
        self.pages, self.fail, self.searched, self.fetched = pages, set(fail_queries), [], []

    def search(self, query, k):
        self.searched.append(query)
        if query in self.fail:
            raise RuntimeError("search down")
        return [RawResult(title=t, url=u, snippet=text[:100], content=text) for t, u, text in self.pages.values()][:k]

    def fetch(self, url):
        self.fetched.append(url)
        return None


def research(backend=None, *, embedder=None, **cfg):
    rc = RagConfig(enabled=True, chunk_size=400, chunk_overlap=40, **cfg)
    return RAGResearch(backend or FakeBackend(), rc, embedder=embedder,
                       fetcher=PageFetcher(lambda u: None, rc.max_pages, RobotsCache(get=lambda u: httpx.Response(404))))


QUERIES = ["Narendra Modi tenure timeline", "goods and services tax 2017", "demonetisation criticism"]


@pytest.mark.parametrize("embedder", [None, MockEmbedder()], ids=["bm25", "mock-embedder"])
def test_sources_are_ordinary_sources_with_sequential_ids(embedder):
    r = research(embedder=embedder)
    src = r.sources(QUERIES, ["Policies and actions"], 6, "Narendra Modi")
    assert 1 <= len(src) <= 6 and all(isinstance(s, Source) for s in src)
    assert [s.id for s in src] == [f"S{i}" for i in range(1, len(src) + 1)]
    assert all(0 < len(s.snippet) <= SNIPPET_MAX and 0 < len(s.content) <= CONTENT_MAX for s in src)
    assert all(s.url and s.title for s in src)
    assert r.retriever_name == ("bm25" if embedder is None else "mock")


def test_retrieval_is_relevant_and_ignores_off_topic_pages():
    src = research().sources(QUERIES, [], 6, "Narendra Modi")
    assert "pasta" not in " ".join(s.content for s in src).lower()
    assert any("goods and services tax" in s.content for s in src)
    assert any("Demonetisation" in s.content for s in src)


def test_content_is_the_chunk_with_its_neighbours_for_the_fact_checker():
    src = research().sources(["goods and services tax 2017"], [], 1, "")
    assert len(src[0].content) > len(src[0].snippet)


def test_one_chunk_per_url_by_default_and_no_duplicate_chunks():
    src = research(top_k=6).sources(QUERIES, ["a", "b"], 12, "Narendra Modi")
    urls = [s.url for s in src]
    assert len(urls) == len(set(urls))
    assert len({(s.url, s.snippet) for s in src}) == len(src)


def test_max_chunks_per_url_is_configurable():
    src = research(top_k=6, max_chunks_per_url=2).sources(QUERIES, ["a", "b"], 12, "Narendra Modi")
    urls = [s.url for s in src]
    assert all(urls.count(u) <= 2 for u in set(urls))
    assert any(urls.count(u) == 2 for u in set(urls))


def test_authority_tiers():
    from pipeline.rag.authority import tier
    assert tier("https://en.wikipedia.org/wiki/X") == 0
    assert tier("https://www.hrw.org/report") == 0
    assert tier("https://data.example.gov.in/x") == 0
    assert tier("https://cs.mit.edu/a") == 0
    assert tier("https://www.linkedin.com/posts/x") == 2
    assert tier("https://someone.medium.com/post") == 2
    assert tier("https://smestreet.in/x") == 1
    assert tier(None) == 1
    assert tier("not a url") == 1


def _ranked_backend():
    text = "Narendra Modi policy details and tenure facts. " * 30
    pages = {k: (k, u, text) for k, u in [
        ("blog", "https://linkedin.com/posts/a"), ("news", "https://smestreet.in/b"),
        ("wiki", "https://en.wikipedia.org/wiki/N"), ("ngo", "https://www.hrw.org/c")]}
    return FakeBackend(pages)


def test_authoritative_pages_win_the_page_cap():
    r = research(_ranked_backend(), max_pages=2)
    urls = {s.url for s in r.sources(["Narendra Modi tenure"], [], 6, "Modi")}
    assert urls == {"https://en.wikipedia.org/wiki/N", "https://www.hrw.org/c"}


def test_authority_preference_can_be_turned_off():
    r = research(_ranked_backend(), max_pages=2, prefer_authoritative=False)
    urls = {s.url for s in r.sources(["Narendra Modi tenure"], [], 6, "Modi")}
    assert urls == {"https://linkedin.com/posts/a", "https://smestreet.in/b"}


def test_low_authority_is_kept_when_nothing_better_exists():
    b = FakeBackend({"x": ("x", "https://linkedin.com/posts/a", "Narendra Modi tenure facts. " * 30)})
    assert research(b).sources(["Narendra Modi tenure"], [], 4, "Modi")


def test_per_section_retrieval_adds_queries():
    b = FakeBackend()
    r = research(b)
    seen = []
    orig = r._retrieve
    r._retrieve = lambda index, q: (seen.append(q), orig(index, q))[1]
    r.sources(["q1"], ["Timeline", "Outcomes"], 4, "Modi")
    assert seen == ["q1", "Modi Timeline", "Modi Outcomes"]


def test_max_pages_caps_what_is_indexed():
    b = FakeBackend()
    r = research(b, max_pages=1)
    src = r.sources(QUERIES, [], 6, "x")
    assert len({s.url for s in src}) == 1


def test_failing_query_and_no_pages_do_not_sink_the_run():
    assert research(FakeBackend(fail_queries=QUERIES[:1])).sources(QUERIES, [], 4, "x")
    assert research(FakeBackend(pages={})).sources(QUERIES, [], 4, "x") == []


def test_embedding_failure_falls_back_to_bm25():
    class Down:
        name = "down"

        def embed(self, texts):
            raise EmbeddingError("503")

    r = research(embedder=Down())
    assert r.sources(QUERIES, [], 4, "Modi") and r.retriever_name == "bm25"


def test_extra_retriever_is_merged_behind_the_interface():
    class Persistent:
        def retrieve(self, query, k):
            return [ScoredChunk(chunk=Chunk(id="p:0", url="https://index.local/doc1", title="Indexed doc",
                                            text="From a persistent index about the tenure.", position=0), score=1.0)]

    src = research().__class__(FakeBackend(), RagConfig(enabled=True, chunk_size=400, chunk_overlap=40),
                               extra=Persistent(),
                               fetcher=PageFetcher(lambda u: None, 12, RobotsCache(get=lambda u: httpx.Response(404)))
                               ).sources(QUERIES, [], 8, "x")
    assert "https://index.local/doc1" in [s.url for s in src]


# --------------------------------------------------------------------------- config

def test_rag_config_defaults_off_and_validates(tmp_path):
    c = Config()
    assert c.rag.enabled is False and (c.rag.top_k, c.rag.chunk_size, c.rag.chunk_overlap, c.rag.max_pages,
                                       c.rag.embedder) == (4, 1200, 150, 12, "auto")
    assert load_config().rag.enabled is False                            # the shipped config.yaml keeps it off
    for bad in ({"chunk_overlap": 900, "chunk_size": 1200}, {"embedder": "gpt"}, {"top_k": 0}, {"max_pages": 0}):
        with pytest.raises(ValidationError):
            RagConfig(**bad)


# --------------------------------------------------------------------------- inside the Researcher

def researcher_deps(rag_enabled, **kw):
    llm = MockLLM(post_type="biography", topic="Narendra Modi")
    deps, sink = make_deps(llm, post_type="biography", search=kw.pop("search", MockSearch()), **kw)
    deps.config = Config(rag=RagConfig(enabled=rag_enabled, embedder="mock", top_k=3, chunk_size=300,
                                       chunk_overlap=30))
    return deps, sink


def test_rag_disabled_never_touches_the_rag_path(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("RAG must not run when rag.enabled is false")

    monkeypatch.setattr("pipeline.rag.RAGResearch", boom)
    deps, _ = researcher_deps(False)
    upd = Researcher(deps)(make_state("biography", topic="Narendra Modi", context=""))
    assert upd["research"].sources


def test_rag_disabled_equals_plain_search():
    from pipeline.tools.search import search_sources

    deps, _ = researcher_deps(False)
    upd = Researcher(deps)(make_state("biography", topic="Narendra Modi", context=""))
    plain = search_sources(upd["research"].queries, get_p("biography").research.max_sources, MockSearch())
    assert [s.model_dump() for s in upd["research"].sources] == [s.model_dump() for s in plain]


def get_p(pid):
    from pipeline.post_types import get_profile
    return get_profile(pid)


def test_rag_enabled_feeds_retrieved_chunks_as_sources():
    deps, sink = researcher_deps(True)
    upd = Researcher(deps)(make_state("biography", topic="Narendra Modi", context=""))
    src = upd["research"].sources
    assert src and [s.id for s in src] == [f"S{i}" for i in range(1, len(src) + 1)]
    assert len(src) <= get_p("biography").research.max_sources
    assert all(len(s.snippet) <= SNIPPET_MAX and len(s.content) <= CONTENT_MAX for s in src)
    assert sink.names() == ["node_started", "call", "call", "research", "node_finished"]   # same events as before
    pub = sink.events[3].data["sources"]
    assert set(pub[0]) == {"id", "title", "url", "snippet"}                                # content stays private


def test_rag_falls_back_to_plain_search_when_nothing_is_retrieved():
    class Empty:
        name = "empty"

        def search(self, q, k):
            return []

        def fetch(self, url):
            return None

    deps, _ = researcher_deps(True, search=Empty())
    upd = Researcher(deps)(make_state("biography", topic="Narendra Modi", context=""))
    assert upd["research"].sources == []                                                    # honest: nothing found


def test_full_graph_with_rag_enabled_publishes_offline(tmp_path):
    llm = MockLLM(post_type="biography", topic="Narendra Modi")
    sink = ListSink()
    deps = AgentDeps(llm=llm, config=Config(rag=RagConfig(enabled=True, embedder="mock", chunk_size=300,
                                                          chunk_overlap=30)),
                     emitter=Emitter([sink]), search=MockSearch(), cxx=None, sleep=lambda _: None)
    final = run_pipeline(make_state("biography", topic="Narendra Modi", context=""), deps, runs_dir=tmp_path,
                         sinks=[sink])
    assert final.status == "published" and final.research.sources
    assert [e.event for e in sink.events].count("node_started") == 4                        # no extra graph node
