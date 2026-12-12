"""RAG building blocks, all offline: chunking, BM25, dense + MockEmbedder, embedders, robots, fetching."""

from __future__ import annotations

import httpx
import pytest

from pipeline.rag import (BM25Retriever, Chunk, DenseRetriever, EmbeddingError, MockEmbedder, PageFetcher,
                          ProviderEmbedder, RobotsCache, chunk_text, make_embedder)
from pipeline.rag.chunking import chunk_page
from pipeline.tools.search import RawResult

DOCS = {
    "lazy": "A segment tree with lazy propagation defers range updates. The lazy tag is pushed down to children "
            "only when a query needs them, which keeps updates logarithmic.",
    "modi": "Narendra Modi became Prime Minister of India in 2014. His government introduced the goods and services "
            "tax in 2017 and demonetisation in 2016. Critics dispute the economic impact of demonetisation.",
    "bake": "Sourdough bread needs a starter, flour, water and salt. Fermentation overnight develops flavour and "
            "the crust browns in a hot oven.",
}


def chunks_of(docs=DOCS) -> list[Chunk]:
    out = []
    for i, (k, t) in enumerate(docs.items()):
        out += chunk_page(i, k, f"https://example.org/{k}", t, 400, 50)
    return out


# --------------------------------------------------------------------------- chunking

def test_chunks_respect_size_overlap_and_cover_the_text():
    text = " ".join(f"Sentence number {i} says something useful about the topic." for i in range(120))
    chunks = chunk_text(text, size=300, overlap=60)
    assert len(chunks) > 5 and all(0 < len(c) <= 300 for c in chunks)
    words = set(text.split())
    assert words <= set(" ".join(chunks).split())                       # nothing lost
    assert any(chunks[i][-20:].strip().split()[-1] in chunks[i + 1] for i in range(len(chunks) - 1))  # overlap
    assert chunks == chunk_text(text, size=300, overlap=60)             # deterministic


def test_short_empty_and_bad_arguments():
    assert chunk_text("  ") == [] and chunk_text("hello   world") == ["hello world"]
    for kw in ({"size": 10}, {"size": 300, "overlap": 200}, {"size": 300, "overlap": -1}):
        with pytest.raises(ValueError):
            chunk_text("x" * 1000, **kw)


def test_chunks_prefer_sentence_boundaries():
    text = ("Alpha beta gamma delta. " * 30).strip()
    assert all(c.endswith(".") for c in chunk_text(text, size=200, overlap=20)[:-1])


def test_chunk_page_ids_and_positions():
    cs = chunk_page(3, "T", "https://a/b", "word " * 400, 300, 40)
    assert [c.id for c in cs][:2] == ["3:0", "3:1"] and [c.position for c in cs] == list(range(len(cs)))


# --------------------------------------------------------------------------- retrieval

@pytest.mark.parametrize("make", [lambda: BM25Retriever(), lambda: DenseRetriever(MockEmbedder())],
                         ids=["bm25", "mock-dense"])
def test_retrieval_ranks_the_relevant_page_first(make):
    r = make()
    r.add(chunks_of())
    top = r.retrieve("goods and services tax under Prime Minister Modi", 2)
    assert top[0].chunk.title == "modi" and top[0].score >= top[-1].score
    assert r.retrieve("lazy propagation range update tag", 1)[0].chunk.title == "lazy"
    assert r.retrieve("sourdough starter fermentation", 1)[0].chunk.title == "bake"
    assert len(r.retrieve("tax", 1)) == 1


def test_bm25_edge_cases():
    r = BM25Retriever()
    assert r.retrieve("anything", 3) == []                              # empty index
    r.add(chunks_of())
    assert r.retrieve("the of and", 3) == [] and r.retrieve("zzzqqq", 3) == []   # stopwords / no match


def test_mock_embedder_is_deterministic_and_similarity_follows_shared_words():
    e = MockEmbedder()
    a, b = e.embed(["lazy segment tree", "lazy segment tree"])
    assert a == b and len(a) == 256
    d = DenseRetriever(e)
    d.add(chunks_of())
    assert d.retrieve("zzz qqq", 3) == []                               # no shared words, no hit


def test_dense_rejects_a_misbehaving_embedder():
    class Bad:
        name = "bad"

        def embed(self, texts):
            return [[1.0]]

    with pytest.raises(ValueError):
        DenseRetriever(Bad()).add(chunks_of())


# --------------------------------------------------------------------------- embedders

def client_for(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openai_embeddings_request_and_parse():
    seen = {}

    def handler(req: httpx.Request):
        seen.update(url=str(req.url), auth=req.headers["authorization"], body=req.read())
        return httpx.Response(200, json={"data": [{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}]})

    e = ProviderEmbedder("openai", "sk-test", client=client_for(handler))
    assert e.embed(["a", "b"]) == [[1, 0], [0, 1]]                      # re-ordered by index
    assert seen["url"] == "https://api.openai.com/v1/embeddings" and seen["auth"] == "Bearer sk-test"


def test_gemini_embeddings_request_and_parse():
    seen = {}

    def handler(req: httpx.Request):
        seen.update(url=str(req.url), key=req.headers["x-goog-api-key"])
        return httpx.Response(200, json={"embeddings": [{"values": [0.5, 0.5]}]})

    e = ProviderEmbedder("gemini", "g-test", client=client_for(handler))
    assert e.embed(["a"]) == [[0.5, 0.5]]
    assert "batchEmbedContents" in seen["url"] and seen["key"] == "g-test" and "g-test" not in seen["url"]


@pytest.mark.parametrize("resp", [httpx.Response(500, text="boom"), httpx.Response(200, json={"nope": 1})])
def test_provider_errors_become_embedding_error(resp):
    with pytest.raises(EmbeddingError):
        ProviderEmbedder("openai", "k", client=client_for(lambda r: resp)).embed(["a"])


def test_no_embeddings_endpoint_for_groq():
    with pytest.raises(ValueError, match="groq"):
        ProviderEmbedder("groq", "k")


def test_make_embedder_choices(monkeypatch):
    assert make_embedder("bm25") is None and isinstance(make_embedder("mock"), MockEmbedder)
    assert make_embedder("auto") is None                                # no keys (conftest clears them) -> BM25
    assert isinstance(make_embedder("auto", mock=True), MockEmbedder)   # mock LLM run never uses the network
    with pytest.raises(EmbeddingError):
        make_embedder("provider")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    assert make_embedder("auto").name == "openai-embeddings"
    monkeypatch.setenv("GEMINI_API_KEY", "g-x")
    assert make_embedder("auto", preferred="gemini").name == "gemini-embeddings"
    assert make_embedder("auto", preferred="groq").name == "gemini-embeddings"
    with pytest.raises(ValueError):
        make_embedder("nope")


# --------------------------------------------------------------------------- robots + fetching

def robots_get(table):
    def get(url):
        v = table[url]
        if isinstance(v, Exception):
            raise v
        return httpx.Response(v[0], text=v[1])
    return get


def test_robots_rules():
    rc = RobotsCache(get=robots_get({
        "https://a.com/robots.txt": (200, "User-agent: *\nDisallow: /private\n"),
        "https://b.com/robots.txt": (404, ""),
        "https://c.com/robots.txt": (503, ""),
        "https://d.com/robots.txt": httpx.ConnectError("down"),
    }))
    assert rc.allowed("https://a.com/public") and not rc.allowed("https://a.com/private/x")
    assert rc.allowed("https://b.com/anything")                         # 4xx: no rules
    assert not rc.allowed("https://c.com/x") and not rc.allowed("https://d.com/x")   # 5xx / unreachable
    assert not rc.allowed("ftp://a.com/x") and not rc.allowed("not a url")


def test_robots_fetched_once_per_host():
    calls = []

    def get(url):
        calls.append(url)
        return httpx.Response(200, text="User-agent: *\nAllow: /\n")

    rc = RobotsCache(get=get)
    for p in ("a", "b", "c"):
        assert rc.allowed(f"https://h.com/{p}")
    assert calls == ["https://h.com/robots.txt"]


def make_fetcher(fetch, robots=None, max_pages=5):
    return PageFetcher(fetch, max_pages, robots or RobotsCache(get=lambda u: httpx.Response(404)))


def test_fetcher_uses_backend_text_without_scraping_and_skips_failures():
    fetched = []

    def fetch(url):
        fetched.append(url)
        if "boom" in url:
            raise TimeoutError("slow")
        return "scraped text of the page" if "ok" in url else None

    f = make_fetcher(fetch)
    pages = f.pages([
        RawResult(title="has content", url="https://x.com/1", snippet="s", content="backend text"),
        RawResult(title="scraped", url="https://x.com/ok", snippet="s"),
        RawResult(title="times out", url="https://x.com/boom", snippet="only a snippet"),
        RawResult(title="empty", url="https://x.com/none", snippet=""),
        RawResult(title="dup", url="https://www.x.com/ok/", snippet="s"),
    ])
    assert [p.title for p in pages] == ["has content", "scraped", "times out"]
    assert pages[0].text == "backend text" and pages[1].text == "scraped text of the page"
    assert pages[2].text == "only a snippet"                              # failure -> snippet, run continues
    assert "https://x.com/1" not in fetched                             # backend content is not re-scraped
    assert ("https://x.com/boom", "TimeoutError") in f.skipped


def test_fetcher_honours_robots_and_page_cap():
    rc = RobotsCache(get=lambda u: httpx.Response(200, text="User-agent: *\nDisallow: /no\n"))
    fetched = []
    f = make_fetcher(lambda u: fetched.append(u) or "text", rc, max_pages=2)
    pages = f.pages([RawResult(title=f"p{i}", url=f"https://s.com/{p}", snippet="") for i, p in
                     enumerate(["no", "a", "b", "c"])])
    assert [p.title for p in pages] == ["p1", "p2"] and fetched == ["https://s.com/a", "https://s.com/b"]
    assert ("https://s.com/no", "robots.txt") in f.skipped
