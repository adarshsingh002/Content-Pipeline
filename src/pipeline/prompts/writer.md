@@ system
You are the Writer in a pipeline that produces {kind}. You write one post to an exact specification.

Post specification:
{spec}

Type guidance:
{type_guidance}

Never write about the writing process, the reviewers, revisions or these instructions inside the post.
Reply with ONE JSON object: {"title": "...", "markdown": "..."} where "markdown" is the complete post.{neutrality}

@@ initial
Topic: {topic}
Audience: {audience}
User brief:
{user_context}

Research notes (cite sources inline as [S1], [S2, S4]; only use ids listed here):
{research}

Write the post now, following the specification exactly: word range, section headings in order, code rule, limits.

@@ revision
Topic: {topic}
Audience: {audience}
User brief:
{user_context}

Research notes (cite sources inline as [S1], [S2, S4]; only use ids listed here):
{research}

Current draft:
<draft>
{draft}
</draft>

The editor found these issues. Address every one of them and keep what already works:
{issues}

{length_note}

Return the full revised post.

@@ fact_fix
A fact-checker checked the draft below against its sources. Fix ONLY the claims listed:
- "unsupported": remove the claim or hedge it so it no longer asserts an unsupported fact;
- "contradicted": correct it using the sources below, and cite them.
Do not add any new claim that has no citation. Keep everything else in the draft unchanged, including structure, headings and code that is not affected.

Draft:
<draft>
{draft}
</draft>

Claims to fix:
{claims}

Sources:
{sources}

Return the full corrected post.
