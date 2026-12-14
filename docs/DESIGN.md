# Design: any topic, and RAG research

This records the decisions behind the general-topic post types and the retrieval-augmented (RAG)
research step. The existing code and tests are the reference for current behaviour. The six
original competitive-programming types must behave exactly as before, which `tests/test_golden.py`
enforces (see "Safety net").

## Goals and non-goals

- Write about **any** topic the user types ("Narendra Modi's tenure as PM"), not only competitive programming.
- Scrape the live web, retrieve the most relevant passages and hand them to the Writer as ordinary sources.
- No model training, no dataset ingestion, no dataset index, no frontend change.

## 1. General post types

Four new profiles in `post_types.yaml`, served by the same `GET /api/post-types` in the same JSON shape
(`FRONTEND_FIELDS` is unchanged, the new profile fields are not exposed):

| id | words | notes |
|---|---|---|
| `explainer` | 800–1200 | concept or event for a general reader; threshold 0.85 |
| `biography` | 900–1400 | a person or a term in office; 7 sections; threshold **0.90** |
| `news_brief` | 300–500 | inverted pyramid, attributed reactions; threshold 0.90 |
| `report` | 1200–2000 | summary, findings with figures, limitations; threshold 0.85 |

All four set `code: none`, `general: true` (topic-neutral prompt wording) and `neutrality: true`.

### Per-profile switches instead of hardcoded ids

`PostTypeProfile` gained optional fields. **Their defaults reproduce the original behaviour**, so the six
original profiles in the YAML are untouched:

| Field | Default (original six) | Used by |
|---|---|---|
| `research.requires` (`complexity_facts`, `min_examples`, `pitfalls`, plus wording) | derived: `code == "required"` ⇒ complexity + 2 examples + pitfall; otherwise nothing | Researcher notes check and prompt |
| `research.angles` | none (no planning step) | Researcher first call |
| `research.wording` | the original technical wording | Researcher prompts |
| `code_note` | ICPC-style C++17 text when `code == "required"` | Writer spec |
| `neutrality` | false | all four agents' system prompts |
| `kind`, `reader`, `judge_*` | "technical posts", "competitive programmers", the CP rubric | prompts, baseline, eval judge |

The original wording lives in `prompts/shared.md` (`legacy_*` blocks), the general wording next to it
(`general_*` blocks). `PostTypeProfile.prompt_values(agent)` fills the placeholders; with no override a
legacy profile renders **byte-identical** prompts. The trade-off: the three code-required types keep their
CP behaviour as an implicit default instead of explicit YAML fields. Making them explicit later is a
mechanical change (add the fields with the same values) and was left out because the six profiles were to stay as they are.

### Removed assumptions

- Researcher: `TECHNICAL_TYPES` is gone; the checks use `profile.research_requires`. Notes keep the same
  JSON shape; `complexity_facts`/`pitfalls`/`examples` may be empty for general types.
- Writer: the "ICPC-style C++17" text comes from `profile.code_instruction`, not from a set of ids.
- Fact-Checker: C++ blocks are compiled only when `profile.compiles_code` (`code != "none"`) **and** the draft has
  a `cpp` block. Claims are always checked against source text.
- Editor and judge: CP wording moved into per-profile rubric/wording; the editor prompt says `{kind}`.

## 2. Neutrality

For `neutrality: true` profiles a block from `prompts/shared.md` (`neutrality_researcher|writer|editor|fact_checker`)
is appended to each agent's system prompt: attribute contested claims to sources, cite every date and figure,
represent the main viewpoints, no loaded language; the Editor flags unattributed claims and one-sided coverage; the
Fact-Checker marks an opinion stated as fact "unsupported". `PostTypeProfile` validation requires
`fact_check.threshold >= 0.85` (the tutorial's) for such profiles.

## 3. Topic-aware planning (inside the Researcher)

Profiles with `research.angles` ask, in the Researcher's **first** LLM call, for `{"angles": [...], "queries": [...]}`.
The prompt names example angle sets (a person's tenure: timeline, policies, key events, criticism and support,
outcomes) plus the profile's own. `angles` is optional in `QueriesOut`, so old scripted replies still validate.
No extra LLM call, so the call count and token budget estimates are unchanged. The angles also drive per-section retrieval.

## 4. RAG research: where it lives

**Decision: inside the Researcher's search step, not a new graph node.** `graph.py` is untouched.

- The frontend draws the pipeline from event names and `node_started.node` ids (`researcher`, `writer`, `editor`,
  `fact_checker`) and shows `step / max_steps` with `max_steps = 2 * revisions + 6`. A new node would add an id
  the page does not know and shift the step arithmetic and the guard's `step_limit`.
- Retrieval needs the Researcher's queries and sections anyway, and its output *is* `research.sources`.
- Nothing else changes: same events (`research` carries `PublicSource`s without `content`), same `ResearchNotes`.

`Researcher.find_sources()` calls `search_sources()` (unchanged behaviour) when `rag.enabled` is false, and
`RAGResearch` otherwise. If RAG retrieves nothing it falls back to `search_sources()`.

### Pipeline (`src/pipeline/rag/`)

1. **Search**: the existing backends (Tavily, else Wikipedia + DuckDuckGo) via `pick_results()`, the function
   extracted from `search_sources` (same de-duplication and round-robin), capped at `rag.max_pages`. With `rag.prefer_authoritative` the search looks at twice as many pages, then keeps the best
   `rag.max_pages` by authority tier (`rag/authority.py`: 0 encyclopaedias, .gov/.edu, NGOs, wires; 1 unknown; 2 social posts,
   self-publishing, forums), stable within a tier. A low-tier page is still used when nothing better was found.
2. **Fetch** (`scrape.py`): text already returned by the backend (Tavily `raw_content`, Wikipedia) is used as is. Other URLs
   go through robots.txt (`RobotsCache`: one fetch per host; 4xx = allowed, 5xx or unreachable = not fetched, per RFC 9309),
   then `fetch_page_text` with a User-Agent and timeout. A failing page is skipped and recorded; the snippet is used if present.
3. **Chunk** (`chunking.py`): `rag.chunk_size` characters (capped at a third of 4000 so neighbours fit), `rag.chunk_overlap`,
   sentence-boundary preferred.
4. **Index**: in memory, for this run only. Dense (`DenseRetriever` + an `Embedder`) or BM25.
5. **Retrieve**: top-`rag.top_k` per search query and per profile section/angle (`"<topic> <section>"`).
6. **Merge into `Source`s**: round-robin across the ranked lists, at most `rag.max_chunks_per_url` chunks per URL (default 1), up to `research.max_sources`.
   `id` = `S1…`, `snippet` = the chunk (≤ 800), `content` = the chunk plus its previous and next chunk (≤ 4000), so the
   Fact-Checker checks claims against real page text and is not limited to the retrieved window.

### Embeddings

`Embedder.embed(list[str]) -> list[list[float]]`. Implementations: `ProviderEmbedder` (OpenAI `text-embedding-3-small`,
Gemini `gemini-embedding-001`, over httpx with the already-configured key; Gemini's key goes in a header), `MockEmbedder`
(deterministic hashed bag of words, tests and `--mock`), and BM25 (a `Retriever`, no key, own implementation, no dependency).
`rag.embedder`: `auto` (a provider key if set, preferring the configured provider; otherwise BM25. Groq has no embeddings
endpoint), `provider` (error if no key), `bm25`, `mock`. Any `EmbeddingError` at indexing or query time degrades to BM25.

### `Retriever` interface (the extension point)

```python
class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]: ...
```

`AgentDeps.retriever` is merged into every retrieval, so a persistent dataset index can be plugged in later without
touching the graph, the agents or the state. Ingestion and a persistent index are not built.

## 5. Config

```yaml
rag: {enabled: false, top_k: 4, chunk_size: 1200, chunk_overlap: 150, max_pages: 12, embedder: auto, timeout_s: 10}
```

`enabled: false` by default, so existing runs are unchanged. It is **global config only**: `RunRequest` forbids extra
fields and the frontend must not change, so there is no per-run switch.

## 6. Known limits

- Embedding calls are not part of the token/cost telemetry or `AgentCall` (that would change existing events and
  `metrics.jsonl`); chunk text sent to the embedder counts against the embedding provider's quota only.
- `fetch_page_text` (unchanged) sends `User-Agent: content-pipeline/0.1 (research bot)`; robots.txt is evaluated for that
  product token.
- Search results returned with full text by Tavily/Wikipedia are not re-scraped, so robots.txt is not consulted for them
  (the provider fetched them).
- Sources from an unreachable or robots-blocked site are simply absent; there is no retry across other URLs.
- Retrieval quality for fresh news depends on the search backend; BM25 is lexical and misses paraphrases.
- A fact-fix rewrite skips the Editor, so its length and format are not checked again.
- Fallback model (`fallback_model` in `config.yaml`): used after the main model fails all its transport retries, on the
  same provider only, so a provider-wide outage still stops the run. No wait between attempts exceeds 5 s.

## 7. Safety net

`tests/test_golden.py` compares, for each of the six original types, the full normalised event stream and every rendered
prompt of a mock run, plus `/api/post-types` and the eval judge/baseline prompts, with snapshots recorded before any change
(`tests/golden/`). Regenerate only for an intended change: `cd tests && python golden_support.py`.


## Emotion control for LinkedIn posts

An optional `emotion` (anger, fear, joy, love, sadness, surprise; fixed) for the `linkedin` post type only. It is a profile
flag (`emotions: true` in `post_types.yaml`), so no other type is affected, and a request that sends it for another type is
rejected with 422.

- **Who sees it.** Only the Writer (initial and revision drafts) and the Editor. The Researcher and Fact-Checker never see it.
  The Writer prompt gets an "emotional register" block after the user's brief; the Editor is asked to judge whether the post
  carries the emotion in proportion. Both blocks live in `prompts/shared.md`. With no emotion they render as empty strings,
  so prompts are byte-identical to before (golden tests).
- **Dataset (optional).** `emotions.dataset_path` points at a GoEmotions download (folder with `train.tsv` ..., or one `.tsv`).
  Both the raw release (`goemotions_1..3.csv`, one row per annotator) and the processed `train/dev/test.tsv` are read. The
  labels are folded into the six (`emotions.py: FOLD`); approval, disapproval, confusion, curiosity, desire, disgust,
  embarrassment and neutral are skipped, as are masked names, links, profanity, and comments under 40 or over 200 characters.
  From the raw CSVs a comment counts for an emotion only if at least two annotators chose it and more chose it than any other
  emotion or neutral (about 16,000 comments), and "very unclear" ones are dropped. Nothing is trained; the files are read once
  (about 1.5 s) and cached.
- **Picking examples.** `emotions.examples` (default 4) comments for the chosen emotion, taken from the 300 with the strongest
  annotator agreement and chosen by a hash of the topic and brief: the same request gets the same examples, different posts get
  different ones. Topic words are not matched (it mostly finds filler words like "went"). They appear in a `<tone_examples>` block marked as
  feel-only: never copied, never used as facts, never cited. They are not `Source`s, so the Fact-Checker cannot treat them as
  evidence. `<` and `>` are stripped from them.
- **Limits.** The comments are Reddit, not LinkedIn, so they guide the feeling but not the format. Without a dataset the
  emotion instruction still works. If the path is wrong the run continues without examples and a warning is logged. It adds
  roughly 300 to 500 tokens to each Writer call and about 80 to each Editor call when an emotion is set.
- **Interfaces.** `POST /api/runs` accepts an optional `emotion`; `GET /api/post-types` adds an `emotions` list to the
  profiles that offer it (additive); the CLI has `--emotion/-e`; the UI shows an Emotion control when the selected type offers it.
