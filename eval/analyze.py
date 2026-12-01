"""Statistics, figures and report.md for an eval run (SPEC §11).

- Repeats are averaged per topic before pairing.
- Pipeline vs each baseline: exact Wilcoxon signed-rank on per-topic judge scores (zero
  differences dropped, "wilcox"), matched-pairs rank-biserial r, and a bootstrap 95% CI
  (10,000 resamples, seed 0) of the mean score difference.
- Win rate with a 95% Wilson interval (ties count as non-wins; wins/ties/losses are reported).
- Revision-loop value: the judge compares v1 vs the published draft for runs with >= 1
  revision. Editor scores by round are a secondary, clearly labelled chart.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

SYSTEMS = ["pipeline", "baseline_a", "baseline_b"]
LABEL = {"pipeline": "Pipeline", "baseline_a": "Baseline A (single prompt)",
         "baseline_b": "Baseline B (token-matched)"}
SHORT = {"pipeline": "Pipeline", "baseline_a": "Baseline A", "baseline_b": "Baseline B"}
# Validated categorical slots 1–3 (dataviz reference palette, light mode).
COLOR = {"pipeline": "#257de0", "baseline_a": "#f47230", "baseline_b": "#00b894"}
INK, INK_2, GRID, NEUTRAL = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#b5b5b5"


# --------------------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def rank_biserial(diffs: np.ndarray) -> float:
    d = diffs[diffs != 0]
    if len(d) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    r_plus, r_minus = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((r_plus - r_minus) / (r_plus + r_minus))


def wilcoxon_exact(diffs: np.ndarray) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=float)
    nz = d[d != 0]
    out = {"n": len(d), "n_nonzero": len(nz), "W": math.nan, "p": 1.0, "method": "exact",
           "r": rank_biserial(d)}
    if len(nz) == 0:
        out["method"] = "all differences zero"
        return out
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = stats.wilcoxon(nz, zero_method="wilcox", method="exact", alternative="two-sided")
    out["W"], out["p"] = float(res.statistic), float(res.pvalue)
    if any("tie" in str(w.message).lower() or "exact" in str(w.message).lower() for w in caught):
        out["method"] = "exact (ties present: p is approximate)"
    return out


def bootstrap_ci(diffs: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    d = np.asarray(diffs, dtype=float)
    if len(d) == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def compare(pairs: pd.DataFrame, baseline: str) -> dict[str, Any]:
    p = pairs[pairs["kind"] == f"vs_{baseline}"]
    if p.empty:
        return {"baseline": baseline, "n_topics": 0}
    per_topic = p.groupby("slug")[["a_score", "b_score"]].mean()          # repeats averaged first
    diffs = (per_topic["a_score"] - per_topic["b_score"]).to_numpy()
    w = wilcoxon_exact(diffs)
    wins, ties = int((p["winner"] == "pipeline").sum()), int((p["winner"] == "tie").sum())
    losses = len(p) - wins - ties
    return {"baseline": baseline, "n_topics": len(per_topic), "n_comparisons": len(p),
            "mean_pipeline": float(per_topic["a_score"].mean()), "mean_baseline": float(per_topic["b_score"].mean()),
            "mean_diff": float(diffs.mean()), "ci": bootstrap_ci(diffs), **{f"wx_{k}": v for k, v in w.items()},
            "wins": wins, "ties": ties, "losses": losses, "win_rate": wins / len(p), "win_ci": wilson(wins, len(p)),
            "consistency": float(p["consistent"].mean())}


# --------------------------------------------------------------------------- figures

def _style(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.tick_params(colors=INK_2, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(NEUTRAL)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_scores(per_topic: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    xs = np.arange(len(SYSTEMS))
    for x, s in zip(xs, SYSTEMS):
        vals = per_topic[per_topic["system"] == s]["judge_score"].dropna().to_numpy()
        if len(vals) == 0:
            continue
        m = vals.mean()
        lo, hi = bootstrap_ci(vals) if len(vals) > 1 else (m, m)
        ax.bar(x, m, width=0.5, color=COLOR[s], edgecolor="white", linewidth=2)
        ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], color=INK, capsize=4, linewidth=1.2)
        ax.text(x, hi + 0.15, f"{m:.2f}", ha="center", va="bottom", color=INK, fontsize=10)
    ax.set_xticks(xs, [SHORT[s] for s in SYSTEMS], color=INK)
    ax.set_ylim(0, 10.8)
    _style(ax, "Mean judge score per system (per-topic means, 95% bootstrap CI)", ylabel="judge score (1–10)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_tokens_quality(per_topic: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    for s in SYSTEMS:
        d = per_topic[(per_topic["system"] == s) & per_topic["judge_score"].notna()]
        if d.empty:
            continue
        ax.scatter(d["total_tokens"], d["judge_score"], s=64, color=COLOR[s], edgecolor="white", linewidth=2,
                   label=SHORT[s], zorder=3)
        ax.annotate(SHORT[s], (d["total_tokens"].median(), d["judge_score"].max()), textcoords="offset points",
                    xytext=(0, 9), ha="center", color=INK, fontsize=9)
    ax.set_xscale("log")
    ax.set_ylim(0, 10.8)
    _style(ax, "Tokens spent vs judge score (one point per topic)", "total tokens (log scale)", "judge score (1–10)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_v1_final(pairs: pd.DataFrame, path: Path) -> None:
    p = pairs[pairs["kind"] == "v1_vs_final"]
    fig, ax = plt.subplots(figsize=(6.4, 2.6), dpi=150)
    if p.empty:
        ax.text(0.5, 0.5, "No pipeline run needed a revision, so there is nothing to compare.",
                ha="center", va="center", color=INK_2, transform=ax.transAxes)
        ax.set_axis_off()
    else:
        counts = [("Final better", int((p["winner"] == "final").sum()), COLOR["pipeline"]),
                  ("Tie", int((p["winner"] == "tie").sum()), NEUTRAL),
                  ("v1 better", int((p["winner"] == "v1").sum()), COLOR["baseline_a"])]
        ys = np.arange(len(counts))[::-1]
        for y, (label, n, c) in zip(ys, counts):
            ax.barh(y, n, height=0.5, color=c, edgecolor="white", linewidth=2)
            ax.text(n + 0.05, y, f"{n}", va="center", color=INK, fontsize=10)
        ax.set_yticks(ys, [c[0] for c in counts], color=INK)
        lo, hi = wilson(counts[0][1], len(p))
        _style(ax, f"Judge: published draft vs v1 (n={len(p)} runs with ≥1 revision)\n"
                   f"final better {counts[0][1] / len(p):.0%}, 95% Wilson CI {lo:.0%}–{hi:.0%}", "runs")
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_editor_rounds(results: pd.DataFrame, path: Path) -> None:
    pipe = results[(results["system"] == "pipeline") & results["editor_overall_by_round"].notna()]
    series = [json.loads(x) for x in pipe["editor_overall_by_round"] if isinstance(x, str) and x.startswith("[")]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    for sc in series:
        ax.plot(range(1, len(sc) + 1), sc, color=NEUTRAL, linewidth=1, marker="o", markersize=4, zorder=2)
    longest = max((len(s) for s in series), default=0)
    if longest:
        means = [np.mean([s[i] for s in series if len(s) > i]) for i in range(longest)]
        ax.plot(range(1, longest + 1), means, color=COLOR["pipeline"], linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2, zorder=3, label="mean")
        ax.annotate("mean", (longest, means[-1]), textcoords="offset points", xytext=(8, 0), va="center",
                    color=INK, fontsize=9)
        ax.set_xticks(range(1, longest + 1))
    ax.set_ylim(0, 10.5)
    _style(ax, "SECONDARY: Editor's own overall score by round\n"
               "(biased: it grades fixes to its own feedback)",
           "review round", "editor overall (1–10)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- report

def _fmt(x: Any, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def analyze(out_dir: str | Path) -> Path:
    out = Path(out_dir)
    results = pd.read_csv(out / "results.csv")
    pairs = pd.read_csv(out / "pairs.csv") if (out / "pairs.csv").stat().st_size > 0 else pd.DataFrame()
    if pairs.empty:
        pairs = pd.DataFrame(columns=["kind", "slug", "a_score", "b_score", "winner", "consistent"])
    meta = json.loads((out / "meta.json").read_text())
    figs = out / "figures"
    figs.mkdir(exist_ok=True)

    num = ["judge_score", "support_rate", "info_density", "total_tokens", "latency_s", "cost_usd",
           "quality_per_1k", "concepts_covered", "words"]
    results["compile_num"] = results["compile"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    per_topic = results.groupby(["slug", "system"], as_index=False)[num + ["compile_num"]].mean()

    fig_scores(per_topic, figs / "score_comparison.png")
    fig_tokens_quality(per_topic, figs / "tokens_vs_quality.png")
    fig_v1_final(pairs, figs / "v1_vs_final.png")
    fig_editor_rounds(results, figs / "editor_score_by_round.png")

    comps = [compare(pairs, b) for b in ("baseline_a", "baseline_b")]
    n_topics = results["slug"].nunique()
    L: list[str] = ["# Evaluation report: pipeline vs single-prompt baselines", ""]
    if meta.get("mock"):
        L += ["> **MOCK RUN.** Every number below comes from MockLLM and mock search. The run tests the harness only; "
              "it says nothing about quality.", ""]
    if meta.get("same_family_judge"):
        L += [f"> **⚠ Same-family judge.** {meta.get('judge_note', '')}. Judge scores may favour the generator's "
              "own style; treat the comparisons with extra caution.", ""]
    L += [f"**n = {n_topics} topic{'s' if n_topics != 1 else ''}**, {meta['repeats']} repeat(s) each. With this few "
          "topics the tests can detect only **large** effects; a non-significant result is not evidence of no "
          "difference." + (" The spec's full run uses n = 12, which still detects only large effects." if n_topics < 12 else ""),
          "",
          "## Setup", "",
          f"- Post type: `{meta['post_type']}`, empty context. Generator: `{meta['generator_provider']}:{meta['generator_model']}`.",
          f"- Judge: `{meta['judge_model']}`. {meta.get('judge_note', '')}. Pairwise and blind; each pair is judged in both "
          "orders and a win counts only if both orders agree.",
          f"- Fact-checking uses an independent evidence pool per topic (fixed queries in `topics.yaml`, backend "
          f"`{meta['evidence_backend']}`), the same for all three systems.",
          "- Baseline A: one call, same profile instructions. Baseline B: one plan/draft/self-review/final call with "
          "`max_tokens` set so its total ≈ the pipeline's median tokens for the topic.",
          f"- Topics: {', '.join(meta['topics'])}.", ""]

    L += ["## Results per system", "",
          "Means over topics (repeats averaged per topic first).", "",
          "| System | Judge score | Support rate | Compiles | Concepts covered | Info density | Words | Tokens | Latency s | Cost $ | Quality / 1k tok |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in SYSTEMS:
        d = per_topic[per_topic["system"] == s]
        if d.empty:
            continue
        L.append(f"| {LABEL[s]} | {_fmt(d['judge_score'].mean())} | {_fmt(d['support_rate'].mean())} | "
                 f"{_fmt(d['compile_num'].mean())} | {_fmt(d['concepts_covered'].mean(), 1)} | "
                 f"{_fmt(d['info_density'].mean(), 3)} | {d['words'].mean():.0f} | {d['total_tokens'].mean():,.0f} | "
                 f"{_fmt(d['latency_s'].mean(), 1)} | {_fmt(d['cost_usd'].mean(), 4)} | {_fmt(d['quality_per_1k'].mean(), 3)} |")
    L += ["", "Info density = checklist concepts covered ÷ (words / 100). Quality per 1k tokens = judge score ÷ "
          "(tokens / 1000). Compiles = share of articles whose C++ passed `g++ -std=c++17 -fsyntax-only`.", "",
          "![Judge score by system](figures/score_comparison.png)", "",
          "## Pipeline vs baselines", "",
          "| Comparison | Topics | Mean diff (pipeline − baseline) | 95% bootstrap CI | Wilcoxon W | p | Method | Rank-biserial r | Wins / ties / losses | Win rate (95% Wilson CI) | Order-consistent |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in comps:
        if not c.get("n_topics"):
            L.append(f"| vs {LABEL[c['baseline']]} | 0 | — | — | — | — | — | — | — | — | — |")
            continue
        L.append(f"| vs {LABEL[c['baseline']]} | {c['n_topics']} | {c['mean_diff']:+.2f} | "
                 f"[{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}] | {_fmt(c['wx_W'], 1)} | {_fmt(c['wx_p'], 3)} | "
                 f"{c['wx_method']} | {c['wx_r']:+.2f} | {c['wins']} / {c['ties']} / {c['losses']} | "
                 f"{c['win_rate']:.0%} ({c['win_ci'][0]:.0%}–{c['win_ci'][1]:.0%}) | {c['consistency']:.0%} |")
    L += ["", "Exact two-sided Wilcoxon signed-rank on per-topic mean judge scores; zero differences are dropped. "
          "r = matched-pairs rank-biserial correlation (+1: pipeline better on every topic). Ties count as non-wins.", ""]

    b = results[results["system"] == "baseline_b"]
    if not b.empty:
        L += ["## Baseline B token matching", "",
              "| Topic | Target tokens (pipeline median) | Actual | Ratio | Final marker found |", "|---|---|---|---|---|"]
        for _, r in b[b["target_tokens"].notna() & (b["target_tokens"] != "")].iterrows():
            L.append(f"| {r['slug']} r{r['repeat']} | {int(r['target_tokens']):,} | {int(r['total_tokens']):,} | "
                     f"{r['token_ratio']:.2f} | {'yes' if str(r['final_found']) == 'True' else '**no**'} |")
        L += ["", f"Median ratio: {b['token_ratio'].median():.2f}. Below 1 means B used fewer tokens than allowed "
              "(single completions are capped at 32k output tokens and models often stop early).", "",
              "![Tokens vs quality](figures/tokens_vs_quality.png)", ""]

    v = pairs[pairs["kind"] == "v1_vs_final"]
    L += ["## Does the revision loop help?", ""]
    if v.empty:
        L += ["No pipeline run needed a revision, so v1 and the published draft were never compared.", ""]
    else:
        k = int((v["winner"] == "final").sum())
        lo, hi = wilson(k, len(v))
        L += [f"For the {len(v)} pipeline run(s) with ≥ 1 revision, the **judge** compared v1 with the published "
              f"draft: final better {k}, tie {int((v['winner'] == 'tie').sum())}, v1 better "
              f"{int((v['winner'] == 'v1').sum())}. Final-better rate {k / len(v):.0%} "
              f"(95% Wilson CI {lo:.0%}–{hi:.0%}).", ""]
    L += ["![v1 vs final](figures/v1_vs_final.png)", "",
          "Secondary, and biased by design (the Editor grades fixes to its own feedback):", "",
          "![Editor score by round](figures/editor_score_by_round.png)", "",
          "## Per-topic judge scores", "",
          "| Topic | " + " | ".join(SHORT[s] for s in SYSTEMS) + " | Pipeline concepts missing |",
          "|---|" + "---|" * (len(SYSTEMS) + 1)]
    for slug, g in per_topic.groupby("slug"):
        cells = [_fmt(g[g["system"] == s]["judge_score"].mean()) for s in SYSTEMS]
        miss = results[(results["slug"] == slug) & (results["system"] == "pipeline")]["missing_concepts"].fillna("")
        L.append(f"| {slug} | " + " | ".join(cells) + f" | {miss.iloc[0] if len(miss) else ''} |")
    L += ["", f"Raw data: `results.csv` (one row per article), `pairs.csv` (one row per judged pair), `meta.json`.", ""]

    report = out / "report.md"
    report.write_text("\n".join(L), encoding="utf-8")
    return report
