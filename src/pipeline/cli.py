"""Command-line interface: run | baseline | eval | serve (SPEC §10.1).

    pipeline run "segment tree with lazy propagation" [--type tutorial] [--context "..."]
                 [--provider groq] [--mock] [--max-revisions 3]
"""

from __future__ import annotations

import logging
import secrets
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import typer

from pipeline import load_config
from pipeline.agents.base import AgentDeps
from pipeline.events import ConsoleSink
from pipeline.llm.client import LLMConfigError, get_llm, resolve_provider
from pipeline.post_types import get_profile, load_post_types
from pipeline.state import PipelineState
from pipeline.telemetry import summarize

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Multi-agent content pipeline.")


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)


def fail(msg: str) -> None:
    typer.echo(f"error: {msg}", err=True)
    raise typer.Exit(2)


@app.callback()
def main() -> None:
    """Multi-agent content pipeline: Researcher → Writer → Editor → Fact-Checker."""


@app.command()
def run(
    topic: str = typer.Argument(..., help="What the post is about."),
    type_: str = typer.Option("tutorial", "--type", "-t", help="Post type id (see post_types.yaml)."),
    context: str = typer.Option("", "--context", "-c", help="Free-text brief: angle, problem statement, ..."),
    audience: Optional[str] = typer.Option(None, "--audience", "-a", help="Defaults to the type's first audience."),
    provider: Optional[str] = typer.Option(None, "--provider", "-p", help="groq | gemini | openai (default: config)."),
    emotion: Optional[str] = typer.Option(None, "--emotion", "-e",
                                          help="anger | fear | joy | love | sadness | surprise (linkedin only)."),
    mock: bool = typer.Option(False, "--mock", help="Offline: MockLLM + mock search."),
    max_revisions: Optional[int] = typer.Option(None, "--max-revisions", min=0, max=3),
    token_budget: Optional[int] = typer.Option(None, "--token-budget", min=10_000, max=200_000),
    runs_dir: Path = typer.Option(Path("runs"), "--runs-dir", help="Where run folders are written."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Hide per-call lines in the event stream."),
) -> None:
    """Generate one post and print the event stream and a cost summary."""
    from pipeline.graph import max_steps, run_pipeline   # heavy import (langgraph) only when running

    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    profiles = load_post_types()
    if type_ not in profiles:
        fail(f"unknown post type {type_!r}; choose one of: {', '.join(profiles)}")
    profile = get_profile(type_)
    if profile.context.required and len(context.strip()) < profile.context.min_chars:
        fail(f"--context is required for {type_} ({profile.context.label}, at least "
             f"{profile.context.min_chars} characters)")
    if emotion is not None:
        from pipeline.emotions import EMOTIONS

        if emotion not in EMOTIONS:
            fail(f"--emotion must be one of: {', '.join(EMOTIONS)}")
        if not profile.emotions:
            fail(f"{type_} does not support --emotion")
    if not 3 <= len(topic) <= 200:
        fail("topic must be 3–200 characters")
    if len(context) > 4000:
        fail("--context must be at most 4000 characters")

    try:
        if mock:
            from pipeline.tools.search import MockSearch

            llm = get_llm("mock", post_type=type_, topic=topic)
            search = MockSearch()
        else:
            llm = get_llm(provider, config=cfg)
            search = None
    except LLMConfigError as e:
        fail(str(e))

    state = PipelineState(
        run_id=new_run_id(), post_type=type_, topic=topic, context=context,
        audience=audience or profile.default_audience, emotion=emotion,
        max_revisions=cfg.max_revisions if max_revisions is None else max_revisions,
        token_budget=cfg.token_budget if token_budget is None else token_budget,
    )
    from pipeline.emotions import EmotionExamples

    from pipeline.feedback import FeedbackStore

    deps = AgentDeps(llm=llm, config=cfg, search=search, emotions=EmotionExamples.from_config(cfg.emotions),
                     feedback=FeedbackStore(Path(runs_dir) / "feedback.jsonl"))
    typer.echo(f"run {state.run_id} · {profile.label} · provider {llm.provider} ({llm.model}) · "
               f"step cap {max_steps(state, deps)} · budget {state.token_budget:,} tokens\n")

    t0 = time.perf_counter()
    try:
        final = run_pipeline(state, deps, runs_dir=runs_dir, sinks=[ConsoleSink(show_calls=not quiet)])
    except KeyboardInterrupt:
        fail("interrupted")
    elapsed = time.perf_counter() - t0

    typer.echo("\n" + summary_table(final, elapsed, runs_dir / final.run_id))
    raise typer.Exit(0 if final.status in ("published", "published_with_warnings") else 1)


def summary_table(state: PipelineState, elapsed_s: float, out_dir: Path) -> str:
    """§9 summary: per agent → calls, tokens in/out, latency, cost; totals; revisions; stop reason."""
    s = summarize(state)
    head = f"{'agent':<14}{'calls':>6}{'tokens in':>12}{'tokens out':>12}{'latency s':>11}{'cost $':>11}"
    rule = "─" * len(head)
    rows = [head, rule]
    order = ["researcher", "writer", "editor", "fact_checker"]
    for name in order + [a for a in s["agents"] if a not in order]:
        a = s["agents"].get(name)
        if a:
            rows.append(f"{name:<14}{a['calls']:>6}{a['prompt_tokens']:>12,}{a['completion_tokens']:>12,}"
                        f"{a['latency_ms'] / 1000:>11.2f}{a['cost_usd']:>11.5f}")
    t = s["totals"]
    rows += [rule, f"{'total':<14}{t['calls']:>6}{t['prompt_tokens']:>12,}{t['completion_tokens']:>12,}"
                   f"{t['latency_ms'] / 1000:>11.2f}{t['cost_usd']:>11.5f}", rule]
    rows += [
        f"status:       {state.status}",
        f"stop reason:  {state.stop_reason}",
        f"revisions:    {state.revision_round} / {state.max_revisions}"
        f"   fact fix: {'used' if state.fact_fix_used else 'not used'}",
        f"steps:        {state.step_count}   total tokens: {t['total_tokens']:,} / {state.token_budget:,}",
        f"published:    v{state.published_version}" if state.published_version else "published:    —",
        f"wall time:    {elapsed_s:.2f} s",
        f"output:       {out_dir}",
    ]
    return "\n".join(rows)


def _import_eval():
    from pipeline import REPO_ROOT

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from eval import analyze, run_eval  # noqa: PLC0415

    return run_eval, analyze


def _median_pipeline_tokens(topic: str, runs_dir: Path) -> int | None:
    from statistics import median

    totals = []
    for p in runs_dir.glob("*/state.json"):
        try:
            s = PipelineState.model_validate_json(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if s.topic.strip().lower() == topic.strip().lower() and s.calls:
            totals.append(sum(c.prompt_tokens + c.completion_tokens for c in s.calls))
    return int(median(totals)) if totals else None


@app.command()
def baseline(
    topic: str = typer.Argument(...),
    token_matched: bool = typer.Option(False, "--token-matched", help="Baseline B instead of A."),
    target_tokens: Optional[int] = typer.Option(None, "--target-tokens",
                                                help="B's token target (default: median of past pipeline runs on this topic)."),
    type_: str = typer.Option("tutorial", "--type", "-t"),
    provider: Optional[str] = typer.Option(None, "--provider", "-p"),
    mock: bool = typer.Option(False, "--mock"),
    runs_dir: Path = typer.Option(Path("runs"), "--runs-dir"),
) -> None:
    """Single-prompt baseline: A (one call) or B (--token-matched)."""
    from pipeline.baseline import run_baseline

    cfg = load_config()
    try:
        llm = get_llm("mock", post_type=type_, topic=topic) if mock else get_llm(provider, config=cfg)
    except LLMConfigError as e:
        fail(str(e))
    target = None
    if token_matched:
        target = target_tokens or _median_pipeline_tokens(topic, runs_dir)
        if not target:
            fail("no pipeline runs for this topic in --runs-dir; run `pipeline run` first or pass --target-tokens")
    res = run_baseline(llm, topic, post_type=type_, target_tokens=target, config=cfg,
                       metrics_path=runs_dir / "metrics.jsonl")
    out = runs_dir / f"{new_run_id()}-{res.system}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "article.md").write_text(res.markdown, encoding="utf-8")
    (out / "raw.txt").write_text(res.raw, encoding="utf-8")
    ratio = f" · target {target:,} · ratio {res.token_ratio:.2f}" if target else ""
    marker = "" if res.final_found else " · WARNING: no ===FINAL=== marker, used the DRAFT section"
    typer.echo(f"{res.system}: {res.word_count} words · {res.total_tokens:,} tokens{ratio} · "
               f"${res.cost_usd:.5f} · {res.latency_s:.1f} s{marker}\n{out / 'article.md'}")


@app.command("eval")
def eval_(topics: Path = typer.Option(Path("eval/topics.yaml"), "--topics"),
          limit: int = typer.Option(12, "--limit", min=1), repeats: int = typer.Option(1, "--repeats", min=1),
          mock: bool = typer.Option(False, "--mock", help="Offline harness check (MockLLM, mock search)."),
          provider: Optional[str] = typer.Option(None, "--provider", "-p"),
          out: Optional[Path] = typer.Option(None, "--out", help="Default: eval/ (eval/mock/ with --mock)."),
          analyze_only: bool = typer.Option(False, "--analyze-only", help="Re-run analysis on existing results.")) -> None:
    """Pipeline vs baselines on the tutorial type; writes results.csv, report.md and figures."""
    from pipeline import REPO_ROOT

    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(name)s: %(message)s")
    run_eval, analyze = _import_eval()
    out_dir = out or (REPO_ROOT / "eval" / ("mock" if mock else ""))
    if not analyze_only:
        try:
            run_eval.run_eval(run_eval.EvalSettings(topics=topics, limit=limit, repeats=repeats, mock=mock,
                                                    provider=provider, out=out_dir))
        except LLMConfigError as e:
            fail(str(e))
    report = analyze.analyze(out_dir)
    typer.echo(f"report: {report}")


@app.command()
def serve(host: Optional[str] = typer.Option(None, "--host", help="Default: config api.host (127.0.0.1)."),
          port: Optional[int] = typer.Option(None, "--port", help="Default: config api.port (8000)."),
          mock: bool = typer.Option(False, "--mock", help="Every run uses MockLLM + mock search."),
          runs_dir: Path = typer.Option(Path("runs"), "--runs-dir")) -> None:
    """Serve the API and the web UI."""
    import uvicorn

    from pipeline.api import create_app

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    host, port = host or cfg.api.host, port or cfg.api.port
    typer.echo(f"serving on http://{host}:{port}  ({'mock' if mock else 'live providers'})")
    uvicorn.run(create_app(mock=mock, config=cfg, runs_dir=runs_dir), host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
