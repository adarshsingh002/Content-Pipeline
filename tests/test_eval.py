"""Baselines, judge and statistics (SPEC §11). All offline."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from pipeline import REPO_ROOT, Config
from pipeline.baseline import FINAL_MARKER, extract_final, run_baseline
from pipeline.llm.mock import MockLLM

sys.path.insert(0, str(REPO_ROOT))
from eval.analyze import bootstrap_ci, rank_biserial, wilcoxon_exact, wilson  # noqa: E402
from eval.judge import PairJudge, family, pick_judge  # noqa: E402
from eval.run_eval import coverage, load_topics  # noqa: E402


# --------------------------------------------------------------------------- statistics

def test_wilson_known_values():
    lo, hi = wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert all(np.isnan(x) for x in wilson(0, 0))  # undefined for n = 0


def test_wilcoxon_exact_all_positive():
    w = wilcoxon_exact(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert w["p"] == pytest.approx(0.0625) and w["r"] == 1.0 and w["method"] == "exact"


def test_wilcoxon_zeros_dropped_and_all_zero():
    w = wilcoxon_exact(np.array([0.0, 1.0, -2.0, 3.0, 4.0, 5.0, 6.0]))
    assert w["n_nonzero"] == 6 and -1 < w["r"] < 1
    assert wilcoxon_exact(np.zeros(4))["p"] == 1.0


def test_rank_biserial_sign():
    assert rank_biserial(np.array([-1.0, -2.0, -3.0])) == -1.0
    assert rank_biserial(np.array([1.0, -1.0])) == 0.0


def test_bootstrap_ci_deterministic_and_brackets_mean():
    d = np.array([0.5, 1.0, 1.5, 2.0, -0.5, 1.2])
    lo, hi = bootstrap_ci(d)
    assert (lo, hi) == bootstrap_ci(d) and lo < d.mean() < hi


# --------------------------------------------------------------------------- judge

def judge_out(s1, s2, winner):
    crit = ("accuracy", "depth", "clarity", "structure", "density")
    return {"article_1": {c: s1 for c in crit}, "article_2": {c: s2 for c in crit}, "winner": winner}


def make_judge(*responses):
    llm = MockLLM(script={"judge": list(responses)})
    from eval.judge import JudgeSetup
    return PairJudge(JudgeSetup(llm, "mock-1", True, "test"), Config()), llm


def test_win_needs_both_orders():
    j, llm = make_judge(judge_out(8, 6, "1"), judge_out(6, 8, "2"))      # a wins in both orders
    r = j.compare("t", "pipeline", "AAA", "baseline_a", "BBB")
    assert r.winner == "a" and r.consistent and r.a_score == 8 and r.b_score == 6
    first, second = (c.prompt for c in llm.calls)
    assert first.index("AAA") < first.index("BBB") and second.index("BBB") < second.index("AAA")   # swapped
    assert "pipeline" not in first and "baseline" not in first                                      # blind


def test_order_disagreement_is_tie():
    j, _ = make_judge(judge_out(8, 6, "1"), judge_out(8, 6, "1"))      # always prefers position 1
    r = j.compare("t", "pipeline", "AAA", "baseline_a", "BBB")
    assert r.winner == "tie" and not r.consistent and r.a_score == r.b_score == 7


def test_judge_prompt_contains_articles():
    j, llm = make_judge(judge_out(5, 5, "tie"), judge_out(5, 5, "tie"))
    j.compare("topic", "x", "UNIQUE-ARTICLE-ONE", "y", "UNIQUE-ARTICLE-TWO")
    assert "UNIQUE-ARTICLE-ONE" in llm.calls[0].prompt and "{article_1}" not in llm.calls[0].prompt


def test_judge_prompt_does_not_reuse_editor_text():
    from pipeline.agents.base import load_prompt
    judge = " ".join(load_prompt("judge").values())
    editor = load_prompt("editor")
    for line in (l.strip() for block in editor.values() for l in block.splitlines()):
        if len(line) > 40 and "{" not in line:
            assert line not in judge, line


def test_family_and_same_family_flag():
    assert family("llama-3.3-70b-versatile") == "meta" and family("gemini-2.5-flash") == "google"
    assert family("gpt-4o-mini") == "openai"
    gen = MockLLM(model="llama-3.3-70b-versatile")
    setup = pick_judge(gen, Config())                                   # no keys in tests
    assert setup.same_family and setup.llm is gen


def test_pick_judge_prefers_other_family(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    setup = pick_judge(MockLLM(model="llama-3.3-70b-versatile"), Config())
    assert not setup.same_family and setup.model == "gemini-2.5-flash"


# --------------------------------------------------------------------------- baselines

def test_baseline_a_single_call():
    llm = MockLLM()
    r = run_baseline(llm, "segment tree", config=Config())
    assert r.system == "baseline_a" and len(r.calls) == 1 and r.token_ratio is None
    assert llm.calls[0].max_tokens is None and r.markdown.startswith("# ")


def test_baseline_b_token_matched():
    llm = MockLLM()
    r = run_baseline(llm, "segment tree", target_tokens=20_000, config=Config())
    assert r.system == "baseline_b" and r.final_found and "## PLAN" not in r.markdown
    assert 1_024 <= llm.calls[0].max_tokens < 20_000                    # target minus prompt estimate
    assert r.token_ratio == pytest.approx(r.total_tokens / 20_000)
    assert "plan" in llm.calls[0].prompt.lower() and FINAL_MARKER in llm.calls[0].prompt


def test_extract_final_falls_back_to_draft():
    assert extract_final(f"## PLAN\nx\n{FINAL_MARKER}\n# Final\nbody") == ("# Final\nbody", True)
    text, found = extract_final("## PLAN\np\n## DRAFT\n# Draft body\n## REVIEW\nr")
    assert (text, found) == ("# Draft body", False)


def test_max_tokens_reaches_provider_body():
    import httpx
    import json as _json
    from pipeline.llm.client import ProviderClient
    seen = {}

    def handler(req):
        seen.update(_json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    ProviderClient("groq", "k", "m", http=httpx.Client(transport=httpx.MockTransport(handler))).chat(
        [{"role": "user", "content": "hi"}], max_tokens=1234)
    assert seen["max_tokens"] == 1234


# --------------------------------------------------------------------------- topics

def test_topics_file_meets_spec():
    topics = load_topics(REPO_ROOT / "eval" / "topics.yaml")
    assert len(topics) == 12
    assert all(6 <= len(t["checklist"]) <= 10 and len(t["evidence_queries"]) >= 3 for t in topics)
    assert len({t["slug"] for t in topics}) == 12


def test_coverage_is_case_insensitive_substring():
    checklist = [{"name": "deque", "match": ["deque"]}, {"name": "o(v+e)", "match": ["O(V + E)", "linear time"]}]
    assert coverage("Use a DEQUE; runs in linear time.", checklist) == (["deque", "o(v+e)"], [])
    assert coverage("nothing here", checklist)[1] == ["deque", "o(v+e)"]


def test_pick_judge_uses_config_judge_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    setup = pick_judge(MockLLM(model="gemini-2.5-flash"), Config(judge_model="gpt-4o-mini"))
    assert not setup.same_family and setup.model == "gpt-4o-mini"
