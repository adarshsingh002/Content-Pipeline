# Multi-agent content pipeline

Turns a request (post type, topic, context, audience) into a dense technical post using
four LangGraph agents: Researcher → Writer → Editor → Fact-Checker. See [SPEC.md](SPEC.md),
which is the source of truth.

> **Status:** build steps 1–9 of 13 (scaffold, config, state models, post-type profiles,
> LLM client, scriptable MockLLM, telemetry, events, format checks, the four agents, graph, CLI `run`, API + live web UI, baselines, eval harness). Setup, architecture diagram, usage and results are
> added in step 10.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # or: pip install -r requirements.txt
cp .env.example .env               # add the keys for the providers you use
pytest -q                          # offline; needs no API keys
```

## Source Quality Scoring & Live Research UI

- **Deterministic scoring (`score_source()`):** Each retrieved source is scored 0–100 without extra LLM calls using keyword relevance (0–50), domain authority via `rag.authority.tier()` (0–30), and content richness beyond the snippet (0–20), then assigned a tier (`high`: 75–100, `medium`: 45–74, `low`: 0–44). This is a retrieval quality signal, not a guarantee of factual accuracy.
- **Data models:** `Source` (`src/pipeline/state.py`) and `PublicSource` (`src/pipeline/events.py`) include optional `quality_score`, `quality_tier`, and `quality_breakdown` fields for backward compatibility.
- **Live Research & SSE:** `research_activity` events (`queries_generated`, `query_started`, `query_completed`, `query_failed`, `source_found`, `source_fetching`, `source_completed`, `source_failed`, `source_skipped`, `source_scored`, `notes_extracting`) stream to the **Research** tab's vertical timeline, where each source also displays its quality badge and expandable breakdown.

## Any topic: general post types and RAG research

Besides the six competitive-programming types, four **general** post types write about anything:

| id | use it for | words |
|---|---|---|
| `explainer` | a concept, event or process for a general reader | 800–1200 |
| `biography` | a person or a term in office ("Narendra Modi's tenure as PM") | 900–1400 |
| `news_brief` | a concise, neutral brief on a development | 300–500 |
| `report` | a structured report with figures and limitations | 1200–2000 |

They appear in the web UI's post-type list automatically (live mode reads `/api/post-types`) and work from the CLI and API
like any other type:

```bash
pipeline run "Narendra Modi's tenure as PM" --type biography
pipeline run "how mRNA vaccines work" -t explainer --mock       # offline
```

They never compile code, plan their research angles first (timeline, policies, key events, criticism and support,
outcomes for a person), and apply neutrality rules: contested claims are attributed to sources, dates and figures are
cited, several viewpoints are represented. Their fact-check thresholds are 0.85 to 0.90.

### Emotion for LinkedIn posts (optional)

Pick one of six emotions (anger, fear, joy, love, sadness, surprise) in the UI (Audience & tone, LinkedIn only), with
`pipeline run -t linkedin -e joy ...`, or with `"emotion": "joy"` in the API request. The Writer and Editor are told to carry it.

To also show the Writer a few real comments in that emotion as a tone reference, download GoEmotions (Google, Apache-2.0
as far as I know; check the license yourself) into `data/` and point the config at it. Nothing is trained, and `data/` is not committed:

```yaml
emotions:
  dataset_path: data   # folder with goemotions_1.csv ... (raw release) or train.tsv (processed), or one file
  examples: 4
```

See `docs/DESIGN.md` for how the labels are folded into six and what the Writer is and is not allowed to do with the examples.

### RAG research (optional)

With `rag.enabled: true` in `config.yaml` the Researcher scrapes the live web (Tavily, or Wikipedia + DuckDuckGo), respects
robots.txt, chunks the pages, indexes them in memory for that run, and retrieves the top passages per query and per section.
The passages become the usual sources `S1…`, so the Writer, Editor and Fact-Checker are unchanged.

```yaml
rag:
  enabled: true        # default false: the original search path
  top_k: 4             # chunks per query and per section
  chunk_size: 1200
  chunk_overlap: 150
  max_pages: 12        # pages scraped per run
  embedder: auto       # auto | provider | bm25 | mock
  max_chunks_per_url: 1       # one passage per page, so sources are distinct
  prefer_authoritative: true  # when more pages are found than max_pages, keep wikis/.gov/.edu/NGOs/wires over blogs and social posts
```

`embedder: auto` uses OpenAI or Gemini embeddings if that key is in `.env` (Groq has no embeddings endpoint), and falls back to
BM25 (no key, no extra dependency) otherwise. It is global config: the web UI has no per-run switch. See
[docs/DESIGN.md](docs/DESIGN.md) for the design decisions and limits.

Tip: Groq's free tier (about 7–8k input tokens per minute) is too small for the Writer's prompt. Use Gemini or OpenAI for real runs.

## Fallback model and retries

A model call that fails with a transport error (network failure, 408, 409, 429 or 5xx) is retried twice, waiting 1 s and
then 2 s. No wait is longer than 5 seconds, even if the provider asks for more. If all three attempts fail and
`fallback_model` is set in `config.yaml` (default here: `gemini-2.5-flash-lite`), the same request is made on that model,
again with up to three attempts. It applies only to the configured provider's default model. Remove the line to turn it off.

The fallback is covered by offline tests. Both Gemini models can be overloaded at the same time.

**Known limitation:** a fact-fix rewrite goes straight back to the Fact-Checker, not the Editor, so its length and format
are not checked again.

## Feedback memory

After a post is published in Live mode, the web page asks "How was this post?" (Satisfactory, Needs improvement,
Unsatisfactory) and, optionally, what should change. This is stored through `POST /api/runs/{id}/feedback` in
`runs/feedback.jsonl`, which stays on your machine. Up to three of the latest picks for that post type are added to the
Writer's prompt as style preferences; a newer opposite pick (too short after too long) replaces the older one. A rating
with no picks is recorded but changes nothing. No model is trained, and the notes are never used as facts. The command
line reads the same file from its runs folder. SPEC.md does not describe this feature. To forget all feedback, delete the
file.

## Spec decisions

Things SPEC.md leaves open, and how they were resolved.

| # | Topic | Decision |
|---|---|---|
| 1 | `research.n_queries` is typed `int` (§4.1) but §4.2 gives ranges (e.g. 4–6) | Use the **upper end** of each range: tutorial 6, editorial 4, cheatsheet 4, blog 5, linkedin 2, thread 3. |
| 2 | `sections` for linkedin/thread | `[]`, per §4.1/§4.2. The prototype's `DEFAULT_POST_TYPES` lists `["Hook","Insight","Takeaway"]` / `["Hook post","Body posts","Closing post"]`. Only blurb/tag/audiences/context/examples are copied from it, so in live mode the UI's brief line shows no sections for these two types. |
| 3 | `context.min_chars` for optional-context types | `0`. Required types (editorial, linkedin) use 20. `context.label` is also copied from the prototype. |
| 4 | `ResolvedCount` is referenced in §5 but not defined | `ResolvedCount(resolved: int, total: int)`, per the inline comment. |
| 5 | Where config loading lives | §3 lists no config module, so `Config` / `load_config()` are in `src/pipeline/__init__.py`. Lookup order: explicit path, `$PIPELINE_CONFIG`, `./config.yaml`, repo root, then built-in defaults equal to §12. |
| 6 | `word_count` definition | `state.count_words()` uses the same regex as the frontend's `words()` (ASCII `\w`/`\b`, like JS) over the whole markdown, code blocks included. |
| 7 | `best_draft` before any review | Returns `None`; fact-fix drafts are never returned (they have no review). Publish (step 5) handles the fallback. |
| 8 | Provider selection | Explicit `--provider` > `$PIPELINE_PROVIDER` > `config.yaml provider`. A provider is "enabled" when its key is in the environment / `.env`. If the selected provider differs from `config.provider`, its default model is used: groq `llama-3.3-70b-versatile`, gemini `gemini-2.0-flash`, openai `gpt-4o-mini`. |
| 9 | HTTP transport | `httpx` with no vendor SDKs. Groq and OpenAI use the OpenAI chat-completions API (`response_format: json_object` for JSON mode). Gemini uses its native `generateContent` API (`responseMimeType: application/json`), with the key sent in a header rather than the URL. |
| 10 | Retries | `chat()` makes one request and raises `LLMTransportError` (retryable: network, 408/409/429, 5xx) or `LLMResponseError`. Retries are layered on top (see 13) so each attempt becomes an `AgentCall`. |
| 11 | Token-usage fallback | When a provider reports no usage, tokens are estimated (tiktoken `cl100k_base`, else chars/4) and `Usage.estimated = True`. `AgentCall` (§5) has no `estimated` field and is left exactly as written, so the §9 flag is recorded on the `runs/metrics.jsonl` line only (not in `state.calls` or `call` events). |
| 12 | MockLLM agent routing | `chat(..., agent=, step=)`. Real clients ignore these keyword arguments. Scripts are keyed by `"agent"` or `"agent.step"` (e.g. `researcher.queries`). Default JSON shapes match the agents' LLM output models (`QueriesOut`, `NotesOut`, `WriterOut`, `EditorOut`, `FactOut`). |
| 13 | Transport retries | Live in `Telemetry.chat()` (2 retries, backoff 1 s then 2 s, no wait over 5 s, then the same on `fallback_model` if set; each attempt recorded with an increasing `attempt`). JSON-parse retries (step 4) call it again with `attempt = previous + 1`. |
| 14 | Failed attempts | Recorded as an `AgentCall` with 0 tokens and 0 cost (the provider reported nothing), with the real latency. The metrics line carries the error text. |
| 15 | Unpriced models | `cost_usd = 0.0` when the model has no entry in `prices_per_million` (e.g. Gemini/OpenAI defaults and `mock-1`). |
| 16 | `runs/metrics.jsonl` line | `AgentCall` fields plus `ts`, `run_id`, `post_type`, `step`, `estimated`, `error`. Written under `metrics.jsonl.lock` (`filelock`). |
| 17 | Event wire format | Envelope `{id, event, ts, data}`; `data` is validated against the model for that event and unknown fields are rejected. Optional `round`/`mode` (node_started) and `node` (error) are omitted when unset; other nullable fields are sent as `null`. |
| 18 | `run_started` | The prototype handles a `run_started` event that §10.3 does not define. It is not emitted; live mode gets `run_id` from `POST /api/runs`. |
| 19 | Format check details | Headings: exactly `##`, case-insensitive, ignoring a leading `3.` and a trailing `:`, and ignoring headings inside fenced code. Thread posts are blank-line-separated chunks; post length is the Python character count including the `k/n ` prefix; numbering must be `k/n` with sequential `k` and `n` = actual post count. Thread rules apply to any profile with thread `limits`; citation exemption is by id (linkedin, thread). |
| 20 | Who emits `node_finished` | §6.4 puts this in `guarded()`. Here the agent's node runner (`BaseAgent.__call__`) emits `node_started` and `node_finished` itself, so agents can be tested alone. Step 5's `guarded()` only increments `step_count` and handles halts. Same events, same order. |
| 21 | Agent interface | `updates = agent(state)` returns a dict of field updates and never mutates `state`. `calls` is always included. On failure, `AgentError(agent, message, calls)` carries every attempt so the graph can still count them toward the budget. |
| 22 | Prompt files | `prompts/<agent>.md` is split into `@@ <block>` sections (`system` plus one per call or mode). `{name}` placeholders are filled in one pass. Every system prompt ends with the §7 user-context rule, including the Fact-Checker's, which receives no context. |
| 23 | Researcher | Queries are de-duplicated and cut to `n_queries`. The notes call sees source snippets, not `content`. Fewer than 6 key points, or (tutorial/editorial/cheatsheet) no complexity fact, fewer than 2 examples or no pitfall, is fed back as a retry. More than 15 key points are truncated. Search: per-query `k = ceil(max_sources / n_queries) + 1`, round-robin pick, dedupe by normalised URL and lower-cased title; a failing query is logged and skipped. |
| 24 | Writer, fact-fix mode | Per the §7 table it gets the fact-checked draft (the version named in the last report, not necessarily the latest), the non-supported claims with notes, source snippets and the profile. It gets no topic, audience, context, research notes or reviews. |
| 25 | Editor | `overall` is the mean rounded to 2 decimals. On round ≥ 2 a missing `resolved_previous` is fed back as a retry; `total` is set in code to the previous issue count and `resolved` is clamped to `0..total`. On round 1 it is always `null`. An override is logged at WARNING and shown in the `node_finished` summary. |
| 26 | Fact-Checker | Checks the latest fact-fix draft, else `best_draft`, else the latest draft. Fewer than `claims[0]` claims → retry; more than `claims[1]` → truncated. Unknown source ids are dropped; a "supported" claim left with no valid id becomes "unsupported". Each ```cpp block is compiled separately with `-I <shim>`, where the shim's `bits/stdc++.h` includes the standard headers (macOS `g++` is clang/libc++, which lacks that header). A compile timeout counts as `compile = None`. The "code compiles" claim counts in `support_rate`. |
| 27 | Agent-error halts | `guarded()` turns an `AgentError` into `halt = "agent_error:<agent>"` (the node still counts as a step and keeps its calls) and emits a `guard` event, not `error`, because the run continues to publish. |
| 28 | Publish `stop_reason` | First match: the halt reason, then a stop reason the editor set (`revision_budget_exhausted`), then `fact_check_passed` / `fact_check_failed`, then `no_draft`. `published` also requires that the last fact-check covered the published draft. |
| 29 | Run files | `article.md` (not written for failed/cancelled runs; warnings runs get a "Fact-check warnings" appendix), `state.json`, `trace.json` (node visits with timings and summaries, guards, calls), `events.jsonl`. Metrics go to `<runs_dir>/metrics.jsonl`. `recursion_limit` = step cap + 5. |
| 30 | CLI `run` | Validates type, topic length and required context like the API will. `--mock` uses MockLLM + MockSearch. Exit code 0 for published or published_with_warnings, 1 for failed or cancelled, 2 for usage/config errors. `baseline`, `eval` and `serve` exit 2 until their build steps. |
| 31 | Providers in the API | `"mock"` is always allowed (no key). Under `pipeline serve --mock` every run uses MockLLM + MockSearch whatever `provider` says, because the UI's provider select defaults to `groq`, and `/api/health` reports `providers: ["mock"]`. Without `--mock`, a provider without a key → 422. The mock adds 0.15 s per call so the live graph animates. |
| 32 | Run lifecycle | `run_pipeline` runs in `asyncio.to_thread`. A `LiveSink` appends events under a lock and wakes streamers via `call_soon_threadsafe`. A crash that is not an `AgentError` emits one `error` event (ids continue), marks the run `failed` / `internal_error`, and writes `state.json`. Concurrency (429) counts runs still in progress. |
| 33 | SSE | Start position: `Last-Event-ID` header, else `?last_event_id=`. The stream closes after `run_finished` or `error`. Runs no longer in memory (server restart) are replayed from `events.jsonl`, and `GET /api/runs*` falls back to `state.json`. Heartbeat: sse-starlette `ping=15`. |
| 34 | Frontend | `web/index.html` is unchanged: its live-mode event handling already matched the API. It emits `run_started` itself from the POST response. Known cosmetic gap: the brief line shows an empty "sections:" for linkedin/thread (see 2). |
| 35 | Baseline B output | Plain text (PLAN / DRAFT / REVIEW / `===FINAL===` + post), not JSON, because a truncated capped completion would leave JSON unparseable. `max_tokens` = target − prompt estimate, clamped to 1,024–32,000 (one completion can't exceed the provider ceiling). Without the marker, the DRAFT section is used and `final_found = false` is reported. Both baselines get no research. |
| 36 | Eval fact-checking | The pipeline's own `FactChecker` code and the generator model check every article, all three systems alike, against the topic's independent evidence pool (10 sources from fixed queries, cached in `eval/evidence/`). |
| 37 | Judge selection | First provider with a key whose model family differs from the generator: Gemini (`judge_model`), then OpenAI, then Groq. Otherwise the generator judges itself and the report says "Same-family judge" at the top. Temperature 0. The prompt was written separately from the Editor's (a test checks no Editor line is reused). |
| 38 | Judge scores | An article's score is the mean of its 5 criteria averaged over both orders. The pipeline's per-article score averages its two comparisons (vs A, vs B). The Wilcoxon test for each baseline uses the scores from that comparison only. |
| 39 | Checklist coverage | Case-insensitive substring match against each concept's `match` phrases in `topics.yaml`, deterministic and in code. |
| 40 | Mock eval | `pipeline eval --mock` writes to `eval/mock/`. Baselines get thinner mock articles; the mock judge scores structure, citations and code the same way whatever the order; the mock editor rejects once so the v1-vs-final path runs. The numbers are synthetic and the report says so. |
