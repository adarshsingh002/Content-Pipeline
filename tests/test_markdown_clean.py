"""LaTeX the model writes anyway becomes plain Markdown; code and dollar amounts are left alone."""

from __future__ import annotations

import pytest
from helpers import make_deps, make_state

from pipeline.agents.writer import Writer
from pipeline.llm.mock import MockLLM
from pipeline.markdown_clean import clean_markdown, indent_nested_bullets, strip_latex


@pytest.mark.parametrize("src,want", [
    ("source $S$", "source S"),
    ("a weight of $4$ and $-3$", "a weight of 4 and -3"),
    ("runs in $O((V + E) \\log V)$ time", "runs in `O((V + E) log V)` time"),
    ("$dist[A] = \\infty$", "`dist[A] = ∞`"),
    ("$$a \\le b \\times 2$$", "`a ≤ b × 2`"),
    ("\\(x \\to y\\)", "`x → y`"),
    ("$V_{1}$ and $x^{2}$ and $\\frac{a}{b}$", "V_1 and `x^2` and `(a)/(b)`"),
    ("$\\text{cost} \\geq 5$", "`cost ≥ 5`"),
    ("take \\min over edges", "take min over edges"),
    ("`dist = \\min(∞, 0)`", "`dist = min(∞, 0)`"),
])
def test_latex_becomes_markdown(src, want):
    assert strip_latex(src) == want


@pytest.mark.parametrize("keep", [
    "It costs $5 and $10 in total.", "Between $5/$10 and $20.", "A $100 fee, then $200.", "Pay $5.",
    "```cpp\nprintf(\"$x$ \\infty\");\n```", "`$x$ stays in code`", "no math at all", "price in US$ is fine",
])
def test_non_math_is_untouched(keep):
    assert strip_latex(keep) == keep


def test_idempotent():
    once = clean_markdown("Time $O(V^2)$ with $S$ and \\infty, 1. a\n- b")
    assert clean_markdown(once) == once


def test_no_dollar_pairs_survive_in_a_realistic_draft():
    draft = ("It runs at $O((V + E) \\log V)$ [S3]. Node $S$ has an edge to $A$ with weight $4$. "
             "The new distance is $1 + (-3) = -2$. Costs $5 and $10 stay.")
    out = strip_latex(draft)
    assert "$S$" not in out and "\\log" not in out and "$O(" not in out and "$4$" not in out
    assert "Costs $5 and $10 stay." in out and "[S3]" in out


def test_bullets_under_a_numbered_step_are_indented_four_spaces():
    src = "1. First step:\n- a\n  - deeper\n2. Second step\n   - three spaces\n\nParagraph\n- top level"
    assert indent_nested_bullets(src).split("\n") == [
        "1. First step:", "    - a", "    - deeper", "2. Second step", "    - three spaces", "",
        "Paragraph", "- top level"]


def test_top_level_bullets_after_a_blank_line_stay_top_level():
    src = "1. One\n2. Two\n\n- separate list\n- another"
    assert indent_nested_bullets(src) == src


def test_bullets_inside_code_fences_are_untouched():
    src = "1. Step\n```\n- not a bullet\n```\n"
    assert indent_nested_bullets(src) == src


def test_writer_output_is_cleaned_before_it_is_stored():
    import json

    from test_writer import researched

    body = ("word " * 250).strip() + " The cost is $O(V^2)$ with node $S$ and weight $-4$. It costs $5 and $10."
    llm = MockLLM({"writer": [json.dumps({"title": "T", "markdown": body})]}, post_type="explainer", topic="dijkstra")
    deps, _ = make_deps(llm, post_type="explainer")
    [d] = Writer(deps)(researched("explainer"))["drafts"]
    assert "$S$" not in d.markdown and "$O(" not in d.markdown
    assert "`O(V^2)`" in d.markdown and "weight -4" in d.markdown and "costs $5 and $10" in d.markdown
