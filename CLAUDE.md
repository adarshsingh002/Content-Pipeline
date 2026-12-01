# CLAUDE.md

## Project
A state-driven multi-agent content pipeline. It turns a request (post type, topic,
free-text context, audience) into a dense technical post. Four agents run in a
LangGraph `StateGraph`: Researcher → Writer → Editor → Fact-Checker. The Editor can
send drafts back for at most `max_revisions` rounds, and the Fact-Checker can trigger
one fact-fix rewrite. Six post types (tutorial, editorial, cheatsheet, blog, linkedin,
thread) are defined in `src/pipeline/post_types.yaml`. The pipeline tracks tokens,
latency and cost per agent and per run. It is exposed through a typer CLI and a FastAPI
backend that streams events over SSE to a static web frontend. An eval harness
compares the pipeline with single-prompt baselines on the tutorial type.

## Source of truth
- **SPEC.md is the source of truth.** If the code and SPEC.md disagree, stop and tell
  me before changing either one. Don't quietly "fix" one side to match the other.
- Follow the build order in SPEC.md §13. Record anything the spec leaves open in README.md.

## Commands
```bash
pip install -e ".[dev]"            # install (falls back to: pip install -r requirements.txt)
pytest -q                          # test
pipeline run --mock "x"            # run end-to-end offline (must finish in < 5 s)
pipeline serve --mock              # serve API + web UI on http://127.0.0.1:8000 (drop --mock for real providers)
```

## Conventions
- Python 3.11+, Pydantic v2 for all state, schemas and events, and type hints everywhere.
- No network in tests. Every test uses `MockLLM` (`src/pipeline/llm/mock.py`) with
  per-agent scripts, and `pytest` must pass with no API keys set.
- Code computes `word_count`, `overall`, `support_rate` and `max_steps`. Never take
  them from the LLM.
- Routers are pure functions of state. All state changes happen inside nodes (SPEC §6.2–6.3).
- Each agent sees only the context listed in SPEC §7. User context always goes inside
  `<user_context>…</user_context>`.
- Prompts live in `src/pipeline/prompts/*.md`. Per-type thresholds live in
  `post_types.yaml`, not `config.yaml`.
- Never accept API keys through the API. Keys come from `.env` only.
- `runs/` is gitignored.

## Frontend
- `web/index.html` is a provided prototype. Don't restyle it; only wire it to the API.
- Keep its layout, its event contract (SPEC §10.3) and its in-browser Demo mode.
