r"""Turn LaTeX that a model wrote anyway into plain Markdown. The page renders Markdown only, so `$S$` shows as `$S$`.

Applied by code to every Writer draft (the prompt asks nicely; this makes it true). Code blocks and inline code are
never touched, and dollar amounts ("$5 and $10") are left alone: a `$...$` pair only counts as math when it follows the
usual rule, an opening `$` followed by a non-space, a closing `$` preceded by a non-space and not followed by a digit.

    `$S$`, `$4$`            -> S, 4                       (a single variable or number: plain text)
    `$O(V^2)$`, `$$a \le b$$` -> `O(V^2)`, `a ≤ b`          (anything else: inline code, with Unicode operators)
    `\log V` outside math   -> log V
"""

from __future__ import annotations

import re

_FENCED = re.compile(r"^[ \t]*(```|~~~)[^\n]*\n.*?^[ \t]*\1[^\n]*$", re.M | re.S)
_INLINE = re.compile(r"`[^`\n]*`")
_DISPLAY = re.compile(r"\$\$(.+?)\$\$", re.S)
_PAREN = re.compile(r"\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)
_INLINE_MATH = re.compile(r"(?<![\\$\w])\$(?=\S)([^$\n]{1,200}?)(?<=\S)\$(?!\d)")
_SIMPLE = re.compile(r"^-?[\w.]+$")                                   # S, A1, 4, -3, 0.5
_LEFTOVER = re.compile(r"\\([A-Za-z]{2,})\b")

SYMBOLS = {"infty": "∞", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠", "times": "×",
           "cdot": "·", "to": "→", "rightarrow": "→", "Rightarrow": "⇒", "approx": "≈", "pm": "±", "in": "∈",
           "leftarrow": "←", "sum": "Σ", "Theta": "Θ", "Omega": "Ω", "alpha": "α", "beta": "β", "delta": "δ",
           "lambda": "λ", "mu": "μ", "pi": "π", "sigma": "σ", "epsilon": "ε", "ldots": "…", "dots": "…"}
FUNCTIONS = {"log", "ln", "min", "max", "sin", "cos", "tan", "exp", "gcd", "lg", "sqrt", "mod", "deg", "det", "sup", "inf"}


def _symbols(text: str) -> str:
    def sub(m: re.Match) -> str:
        name = m.group(1)
        return SYMBOLS.get(name) or (name if name in FUNCTIONS else m.group(0))

    return _LEFTOVER.sub(sub, text)


def _math(expr: str) -> str:
    expr = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\{([^}]*)\}", r"\1", expr)
    expr = re.sub(r"\\(?:left|right)\b\s?", "", expr)
    expr = re.sub(r"\\[,;:! ]", " ", expr)
    expr = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", expr)
    expr = re.sub(r"[_^]\{([^{}]*)\}", lambda m: ("_" if m.group(0)[0] == "_" else "^") + (m.group(1) if len(m.group(1)) == 1 else f"({m.group(1)})"), expr)
    expr = _symbols(expr).replace("\\{", "{").replace("\\}", "}")
    expr = re.sub(r"\s+", " ", expr).strip()
    return expr if _SIMPLE.match(expr) else f"`{expr.replace('`', '')}`"


def _prose(text: str) -> str:
    text = _DISPLAY.sub(lambda m: _math(m.group(1)), text)
    text = _PAREN.sub(lambda m: _math(m.group(1) or m.group(2)), text)
    text = _INLINE_MATH.sub(lambda m: _math(m.group(1)), text)
    return _symbols(text)


def _split(md: str, pattern: re.Pattern) -> list[tuple[bool, str]]:
    """[(is_code, text)] alternating pieces."""
    out, pos = [], 0
    for m in pattern.finditer(md):
        out.append((False, md[pos:m.start()]))
        out.append((True, m.group(0)))
        pos = m.end()
    out.append((False, md[pos:]))
    return out


def strip_latex(md: str) -> str:
    out = []
    for is_fence, block in _split(md, _FENCED):
        if is_fence:
            out.append(block)
            continue
        for is_code, piece in _split(block, _INLINE):
            out.append(_symbols(piece) if is_code else _prose(piece))     # `\min` in backticks still shows a backslash
    return "".join(out)


_NUMBERED = re.compile(r"^(\d+[.)])[ \t]+\S")
_BULLET = re.compile(r"^([ \t]*)([-*+])[ \t]+\S")


def indent_nested_bullets(md: str) -> str:
    """Bullets written directly under a numbered step (no blank line) are indented 4 spaces so the numbering continues."""
    lines, out, in_step, in_fence = md.split("\n"), [], False, False
    for line in lines:
        if re.match(r"^[ \t]*(```|~~~)", line):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        if _NUMBERED.match(line):
            in_step = True
        elif in_step:
            m = _BULLET.match(line)
            if m and len(m.group(1).replace("\t", "    ")) < 4:
                line = "    " + line.lstrip(" \t")
            elif not (m or (line.startswith("    ") and line.strip())):   # a blank line, a paragraph or a heading ends the step
                in_step = False
        out.append(line)
    return "\n".join(out)


def clean_markdown(md: str) -> str:
    return indent_nested_bullets(strip_latex(md))
