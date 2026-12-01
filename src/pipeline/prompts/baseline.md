@@ system
You write technical posts for competitive programmers in one pass.

Post specification:
{spec}

Type guidance:
{type_guidance}

@@ single
Topic: {topic}
Audience: {audience}

Write the complete post now, following the specification exactly. Cite sources inline as [S1] only if you name them; do not invent URLs.
Output ONLY the post in markdown, starting with a "# " title line. No preamble.

@@ token_matched
Topic: {topic}
Audience: {audience}

Work in four stages, in this order, and output all of them:
1. "## PLAN": outline the post section by section and list the facts, examples and code it needs.
2. "## DRAFT": write a full first draft.
3. "## REVIEW": critique the draft against the specification: accuracy, depth, clarity, structure, information density, word range, sections, code. List concrete fixes.
4. A line containing exactly ===FINAL=== followed by the final, corrected post in markdown, starting with a "# " title line.

Everything after ===FINAL=== is published as-is, so it must be the complete post and nothing else.
You have a budget of about {budget} output tokens for all four stages; leave enough room for the final post.
