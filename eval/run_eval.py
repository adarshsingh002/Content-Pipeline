"""Eval runner: pipeline vs Baseline A vs Baseline B on the tutorial type (SPEC §11).

For each topic (first `limit`), with `repeats` k:
  1. run the pipeline k times; Baseline B's target = median pipeline total tokens for the topic;
  2. run Baseline A and Baseline B k times;
  3. fact-check all articles against the topic's independent evidence pool (cached);
  4. judge pipeline vs A and pipeline vs B (blind, both orders), pairing repeat i with i;
  5. for pipeline runs with >= 1 revision, judge v1 vs the published draft.

Writes <out>/results.csv (one row per article), pairs.csv (one row per judged pair),
meta.json, and the runs under <out>/runs/.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from pipeline import REPO_ROOT, Config, load_config
from pipeline.agents.base import AgentDeps, AgentError
from pipeline.agents.fact_checker import FactChecker
from pipeline.baseline import BaselineResult, run_baseline
from pipeline.graph import run_pipeline
from pipeline.llm.client import LLM, get_llm
from pipeline.llm.mock import MockLLM
from pipeline.post_types import get_profile
from pipeline.state import Draft, FactCheckReport, PipelineState, ResearchNotes, Source, count_words
from pipeline.telemetry import total_cost, total_tokens
from pipeline.tools.search import MockSearch, SearchBackend, default_backend, search_sources

from eval.judge import PairJudge, pick_judge

POST_TYPE = "tutorial"
EVIDENCE_SOURCES = 10
RESULT_FIELDS = [
    "topic", "slug", "repeat", "system", "status", "words", "judge_score", "support_rate", "fact_check_passed",
    "compile", "concepts_covered", "checklist_size", "missing_concepts", "info_density", "total_tokens",
    "latency_s", "cost_usd", "quality_per_1k", "revisions", "target_tokens", "token_ratio", "final_found",
    "v1_vs_final", "editor_overall_by_round", "run_dir",
]
PAIR_FIELDS = ["topic", "slug", "repeat", "kind", "a", "b", "a_score", "b_score", "winner", "consistent",
               "order_winners", "reasons"]


# --------------------------------------------------------------------------- inputs

def load_topics(path: str | Path) -> list[dict[str, Any]]:
    topics = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for t in topics:
        if not 6 <= len(t["checklist"]) <= 10:
            raise ValueError(f"{t['slug']}: checklist needs 6–10 concepts")
    return topics


def evidence_pool(topic: dict[str, Any], evidence_dir: Path, backend: SearchBackend) -> list[Source]:
    """Independent evidence for a topic: fixed queries, fetched once, cached as JSON."""
    path = evidence_dir / f"{topic['slug']}.json"
    if path.is_file():
        return [Source.model_validate(s) for s in json.loads(path.read_text(encoding="utf-8"))["sources"]]
    sources = search_sources(topic["evidence_queries"], EVIDENCE_SOURCES, backend)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"topic": topic["topic"], "queries": topic["evidence_queries"],
                                "backend": backend.name, "fetched": datetime.now(timezone.utc).isoformat(),
                                "sources": [s.model_dump() for s in sources]}, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    return sources


def coverage(markdown: str, checklist: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    text = markdown.lower()
    covered = [c["name"] for c in checklist if any(m.lower() in text for m in c["match"])]
    missing = [c["name"] for c in checklist if c["name"] not in covered]
    return covered, missing


def fact_check(markdown: str, topic: str, sources: list[Source], deps: AgentDeps) -> FactCheckReport | None:
    profile = get_profile(POST_TYPE)
    draft = Draft(version=1, mode="initial", title=topic, markdown=markdown, word_count=count_words(markdown))
    state = PipelineState(run_id="evidence-check", post_type=POST_TYPE, topic=topic, audience=profile.default_audience,
                          research=ResearchNotes(queries=[], key_points=[], subtopics=[], examples=[],
                                                 complexity_facts=[], pitfalls=[], sources=sources),
                          drafts=[draft])
    try:
        return FactChecker(deps)(state)["fact_checks"][0]
    except AgentError as e:
        print(f"    fact-check failed: {e}", file=sys.stderr)
        return None


# --------------------------------------------------------------------------- runner

@dataclass
class EvalSettings:
    topics: Path = REPO_ROOT / "eval" / "topics.yaml"
    limit: int = 12
    repeats: int = 1
    mock: bool = False
    provider: str | None = None
    out: Path = REPO_ROOT / "eval"
    evidence_dir: Path | None = None
    cxx: str | None = "auto"


def make_llm(s: EvalSettings, cfg: Config, topic: str) -> LLM:
    if s.mock:
        # One editor rejection per run so the revision-loop analysis has data on mock runs too.
        revise = {"scores": {"accuracy": 9, "depth": 5, "clarity": 9, "structure": 9, "density": 9},
                  "verdict": "revise", "issues": ["Section Worked example lacks a traced input."],
                  "resolved_previous": None}
        return MockLLM(post_type=POST_TYPE, topic=topic, script={"editor": [revise]})
    return get_llm(s.provider, config=cfg)


def article_row(**kw: Any) -> dict[str, Any]:
    row = {k: "" for k in RESULT_FIELDS}
    row.update({k: v for k, v in kw.items() if v is not None})
    return row


def run_eval(s: EvalSettings) -> Path:
    cfg = load_config()
    topics = load_topics(s.topics)[: s.limit]
    out = Path(s.out)
    out.mkdir(parents=True, exist_ok=True)
    runs_dir = out / "runs"
    evidence_dir = s.evidence_dir or (out / "evidence" if s.mock else REPO_ROOT / "eval" / "evidence")
    backend = MockSearch() if s.mock else default_backend()
    metrics = runs_dir / "metrics.jsonl"

    probe = make_llm(s, cfg, topics[0]["topic"])
    judge_setup = pick_judge(probe, cfg, mock=s.mock)
    meta = {"started": datetime.now(timezone.utc).isoformat(), "mock": s.mock, "generator_provider": probe.provider,
            "generator_model": probe.model, "judge_model": judge_setup.model, "same_family_judge": judge_setup.same_family,
            "judge_note": judge_setup.note, "topics": [t["slug"] for t in topics], "repeats": s.repeats,
            "evidence_backend": backend.name, "post_type": POST_TYPE}
    print(f"eval: {len(topics)} topics × {s.repeats} repeats · generator {probe.provider}:{probe.model} · "
          f"judge {judge_setup.model}{' (SAME FAMILY)' if judge_setup.same_family else ''}")

    rows: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    for ti, topic in enumerate(topics, start=1):
        name, slug = topic["topic"], topic["slug"]
        print(f"[{ti}/{len(topics)}] {name}")
        llm = make_llm(s, cfg, name)
        judge = PairJudge(judge_setup if not s.mock else pick_judge(llm, cfg, mock=True), cfg,
                          run_id=f"judge-{slug}", metrics_path=metrics)
        fc_deps = AgentDeps(llm=llm, config=cfg, cxx=s.cxx, metrics_path=metrics)
        pool = evidence_pool(topic, evidence_dir, backend)
        profile = get_profile(POST_TYPE)

        # 1. pipeline runs
        pipe: list[tuple[PipelineState, float]] = []
        for r in range(s.repeats):
            llm_r = make_llm(s, cfg, name)
            deps = AgentDeps(llm=llm_r, config=cfg, cxx=s.cxx, search=MockSearch() if s.mock else None,
                             metrics_path=metrics)
            st = PipelineState(run_id=f"{slug}-r{r + 1}-{datetime.now().strftime('%H%M%S')}", post_type=POST_TYPE,
                               topic=name, audience=profile.default_audience, max_revisions=cfg.max_revisions,
                               token_budget=cfg.token_budget)
            t0 = time.perf_counter()
            final = run_pipeline(st, deps, runs_dir=runs_dir)
            pipe.append((final, time.perf_counter() - t0))
            print(f"    pipeline r{r + 1}: {final.status} · {total_tokens(final):,} tok · "
                  f"{final.revision_round} revisions")
        ok_runs = [f for f, _ in pipe if f.status in ("published", "published_with_warnings")]
        target = int(statistics.median(total_tokens(f) for f in ok_runs)) if ok_runs else None
        if target is None:
            print("    no pipeline run published; Baseline B (token-matched) is skipped for this topic")

        # 2.–5. baselines, fact-checks, judging
        for r, (final, wall) in enumerate(pipe):
            a = _safe("baseline A", lambda: run_baseline(make_llm(s, cfg, name), name, post_type=POST_TYPE,
                                                          config=cfg, metrics_path=metrics))
            b = _safe("baseline B", lambda: run_baseline(make_llm(s, cfg, name), name, post_type=POST_TYPE,
                                                          target_tokens=target, config=cfg, metrics_path=metrics)
                      ) if target else None
            for res in (x for x in (a, b) if x):
                bdir = runs_dir / f"{slug}-r{r + 1}-{res.system}"
                bdir.mkdir(parents=True, exist_ok=True)
                (bdir / "article.md").write_text(res.markdown, encoding="utf-8")
                (bdir / "raw.txt").write_text(res.raw, encoding="utf-8")
            print(f"    baselines r{r + 1}: A {a.total_tokens:,} tok" if a else f"    baselines r{r + 1}: A failed", end="")
            print(f" · B {b.total_tokens:,} tok (target {target:,}, ratio {b.token_ratio:.2f}"
                  f"{'' if b.final_found else ', NO FINAL MARKER'})" if b else " · B not run")

            pub = next((d for d in final.drafts if d.version == final.published_version), None)
            p_md = pub.markdown if pub else ""
            articles = {"pipeline": p_md, "baseline_a": a.markdown if a else "", "baseline_b": b.markdown if b else ""}

            pa = _safe("judge vs A", lambda: judge.compare(name, "pipeline", p_md, "baseline_a", a.markdown)) \
                if p_md and a else None
            pb = _safe("judge vs B", lambda: judge.compare(name, "pipeline", p_md, "baseline_b", b.markdown)) \
                if p_md and b else None
            v1v = None
            if pub and final.revision_round >= 1 and final.drafts and pub.version != 1:
                v1v = _safe("judge v1 vs final",
                            lambda: judge.compare(name, "final", pub.markdown, "v1", final.drafts[0].markdown))
            for kind, pr in (("vs_baseline_a", pa), ("vs_baseline_b", pb), ("v1_vs_final", v1v)):
                if pr:
                    pairs.append({"topic": name, "slug": slug, "repeat": r + 1, "kind": kind, "a": pr.a, "b": pr.b,
                                  "a_score": round(pr.a_score, 3), "b_score": round(pr.b_score, 3),
                                  "winner": pr.a if pr.winner == "a" else pr.b if pr.winner == "b" else "tie",
                                  "consistent": pr.consistent, "order_winners": "/".join(pr.order_winners),
                                  "reasons": " | ".join(pr.reasons)})

            scores = {"pipeline": [x.a_score for x in (pa, pb) if x], "baseline_a": [pa.b_score] if pa else [],
                      "baseline_b": [pb.b_score] if pb else []}
            info = {"pipeline": (final.status, total_tokens(final), wall, total_cost(final)),
                    "baseline_a": ("ok", a.total_tokens, a.latency_s, a.cost_usd) if a else ("error", 0, 0.0, 0.0),
                    "baseline_b": (("ok" if b.final_found else "no_final_marker"), b.total_tokens, b.latency_s,
                                   b.cost_usd) if b else ("error" if target else "skipped", 0, 0.0, 0.0)}
            for system, md in articles.items():
                rep = _safe(f"fact-check {system}", lambda: fact_check(md, name, pool, fc_deps)) if md else None
                covered, missing = coverage(md, topic["checklist"])
                words = count_words(md)
                status, tokens, latency, cost = info[system]
                score = statistics.fmean(scores[system]) if scores[system] else None
                row = article_row(
                    topic=name, slug=slug, repeat=r + 1, system=system, status=status, words=words,
                    judge_score=round(score, 3) if score is not None else None,
                    support_rate=round(rep.support_rate, 3) if rep else None,
                    fact_check_passed=rep.passed if rep else None,
                    compile="" if rep is None or rep.compile is None else rep.compile,
                    concepts_covered=len(covered), checklist_size=len(topic["checklist"]),
                    missing_concepts="; ".join(missing),
                    info_density=round(len(covered) / (words / 100), 3) if words else None,
                    total_tokens=tokens, latency_s=round(latency, 2), cost_usd=round(cost, 5),
                    quality_per_1k=round(score / (tokens / 1000), 4) if score is not None and tokens else None)
                if system == "pipeline":
                    row.update(revisions=final.revision_round, run_dir=str(runs_dir / final.run_id),
                               v1_vs_final=("final" if v1v.winner == "a" else "v1" if v1v.winner == "b" else "tie")
                               if v1v else "n/a",
                               editor_overall_by_round=json.dumps([rv.overall for rv in final.reviews]))
                if system == "baseline_b" and b:
                    row.update(target_tokens=target, token_ratio=round(b.token_ratio, 3), final_found=b.final_found)
                rows.append(row)

    _write_csv(out / "results.csv", RESULT_FIELDS, rows)
    _write_csv(out / "pairs.csv", PAIR_FIELDS, pairs)
    meta["finished"] = datetime.now(timezone.utc).isoformat()
    meta["wall_s"] = round(time.perf_counter() - t_start, 1)
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {out / 'results.csv'} ({len(rows)} rows) and {out / 'pairs.csv'} ({len(pairs)} pairs)")
    return out


def _safe(what: str, fn):
    """Run one eval step; on failure log it and return None so the rest of the eval continues."""
    try:
        return fn()
    except Exception as e:  # provider errors, rate limits, agent errors
        print(f"    {what} failed: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
        return None


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
