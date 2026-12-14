"""Writer (SPEC §8), modes initial / revision / fact_fix.

Inputs per mode (§7):
- initial:  topic, audience, context, profile, research minus Source.content
- revision: the above + latest draft + latest review's issues (no scores, no older drafts/reviews)
- fact_fix: the fact-checked draft, its unsupported/contradicted claims + notes,
            research.sources (snippets), profile; no reviews, no context

Node duties (§6.2): increments `revision_round` first in revision mode; appends a Draft with
`version = len(drafts) + 1`, `mode = writer_mode` and `word_count` computed in code;
resets `writer_mode` to "initial" on exit.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from pipeline.markdown_clean import clean_markdown
from pipeline.emotions import prompt_values as emotion_values
from pipeline.feedback import prompt_values as feedback_values
from pipeline.agents.base import AgentError, BaseAgent, bullets, user_context_block
from pipeline.events import DraftEvent
from pipeline.post_types import PostTypeProfile
from pipeline.state import Draft, PipelineState, ResearchNotes, Source, count_words
from pipeline.telemetry import Telemetry

CITATIONS_OPTIONAL = {"linkedin", "thread"}


class WriterOut(BaseModel):
    title: str = Field(min_length=1)
    markdown: str = Field(min_length=1)


def render_spec(p: PostTypeProfile) -> str:
    code = {"required": "REQUIRED. Include at least one fenced code block" + p.code_instruction + ".",
            "optional": "optional; include a short fenced code block only if it helps.",
            "none": "NONE. Do not include any fenced code blocks."}[p.code]
    sections = ("use exactly these `## ` headings, in this order: " + " → ".join(p.sections)
                if p.sections else "free form, no `## ` headings.")
    cites = ("optional." if p.id in CITATIONS_OPTIONAL
             else "required: put [S#] source ids inline after factual claims.")
    lo, hi = p.words
    mid = (lo + hi) // 2
    length = (f"{lo}–{hi} words in total, INCLUDING code blocks; aim for about {mid}. This is a hard limit: "
              "drafts outside it are rejected.")
    if p.sections:
        length += f" That is roughly {mid // len(p.sections)} words per section."
    lines = [f"- Post type: {p.label}", f"- Length: {length}", f"- Code: {code}",
             f"- Sections: {sections}", f"- Citations: {cites}"]
    if p.limits:
        lines.append("- Limits: " + ", ".join(f"{k} = {v}" for k, v in p.limits.items()))
    return "\n".join(lines)


def render_sources(sources: list[Source], snippet_chars: int | None = None) -> str:
    """Sources as the Writer/Editor may see them: never Source.content. Snippets are cut to `snippet_chars`."""
    def snip(s: Source) -> str:
        return s.snippet if snippet_chars is None or len(s.snippet) <= snippet_chars \
            else s.snippet[:snippet_chars].rsplit(" ", 1)[0] + "…"
    return "\n".join(f"[{s.id}] {s.title}{f' — {s.url}' if s.url else ''}\n    {snip(s)}"
                     for s in sources) or "(none)"


def render_research(notes: ResearchNotes | None, snippet_chars: int | None = None) -> str:
    if notes is None:
        return "(no research available)"
    return "\n\n".join([
        "Key points:\n" + bullets(notes.key_points),
        "Subtopics:\n" + bullets(notes.subtopics),
        "Examples:\n" + bullets(notes.examples),
        "Complexity facts:\n" + bullets(notes.complexity_facts),
        "Pitfalls:\n" + bullets(notes.pitfalls),
        "Sources:\n" + render_sources(notes.sources, snippet_chars),
    ])


def length_note(p: PostTypeProfile, words: int) -> str:
    lo, hi = p.words
    if words > hi:
        return (f"Length: the current draft is {words} words; the revised post MUST be {lo}–{hi} words including "
                f"code. Cut about {words - (lo + hi) // 2} words. Resolve the issues by rewriting and cutting, "
                "never by appending.")
    if words < lo:
        return (f"Length: the current draft is {words} words; the revised post MUST be {lo}–{hi} words including "
                f"code. Add about {(lo + hi) // 2 - words} words where the issues ask for more.")
    return (f"Length: the current draft is {words} words and must stay within {lo}–{hi} words including code. "
            "If you add something, cut something of similar length.")


class Writer(BaseAgent):
    name = "writer"

    def start_fields(self, state: PipelineState) -> dict[str, Any]:
        rnd = state.revision_round + (1 if state.writer_mode == "revision" else 0)
        return {"round": rnd, "mode": state.writer_mode}

    def run(self, state: PipelineState, tel: Telemetry) -> tuple[dict[str, Any], str]:
        profile = self.profile(state)
        mode = state.writer_mode
        revision_round = state.revision_round + (1 if mode == "revision" else 0)
        system_values = dict(spec=render_spec(profile), type_guidance=profile.writer_guidance.strip(),
                             **profile.prompt_values(self.name))

        if mode == "initial":
            messages = self.prompt("initial", **system_values, **self._brief(state))
        elif mode == "revision":
            if not state.drafts or not state.reviews:
                raise AgentError(self.name, "revision requested with no draft or review")
            messages = self.prompt("revision", **system_values, **self._brief(state),
                                   draft=state.drafts[-1].markdown, issues=bullets(state.reviews[-1].issues),
                                   length_note=length_note(profile, state.drafts[-1].word_count))
        else:  # fact_fix
            if not state.fact_checks:
                raise AgentError(self.name, "fact fix requested with no fact-check report")
            report = state.fact_checks[-1]
            checked = next((d for d in state.drafts if d.version == report.draft_version), None)
            if checked is None:
                raise AgentError(self.name, f"fact-checked draft v{report.draft_version} not found")
            bad = [c for c in report.checks if c.status != "supported"]
            claims = "\n".join(f"- [{c.status}] {c.claim}" + (f" — note: {c.note}" if c.note else "")
                               + (f" (sources: {', '.join(c.source_ids)})" if c.source_ids else "")
                               for c in bad) or "(none)"
            sources = render_sources(state.research.sources if state.research else [],
                                     self.config.limits.snippet_chars)
            messages = self.prompt("fact_fix", **system_values, draft=checked.markdown, claims=claims,
                                   sources=sources)

        out = self.ask(tel, messages, WriterOut, round=revision_round, step=mode)
        markdown = clean_markdown(out.markdown.strip()) + "\n"     # LaTeX the model wrote anyway -> Markdown
        draft = Draft(version=len(state.drafts) + 1, mode=mode, title=out.title.strip(),
                      markdown=markdown, word_count=count_words(markdown))
        self.emit("draft", DraftEvent.from_draft(draft, revision_round))

        summary = {"initial": f"draft v{draft.version} · {draft.word_count} words",
                   "revision": f"draft v{draft.version} addresses {len(state.reviews[-1].issues) if state.reviews else 0} issues",
                   "fact_fix": f"fact-fix draft v{draft.version} · {draft.word_count} words"}[mode]
        return {"drafts": [*state.drafts, draft], "revision_round": revision_round,
                "writer_mode": "initial"}, summary

    def _brief(self, state: PipelineState) -> dict[str, str]:
        return dict(topic=state.topic, audience=state.audience, user_context=user_context_block(state.context),
                    research=render_research(state.research, self.config.limits.snippet_chars),
                    **self._emotion(state), **self._feedback(state))

    def _feedback(self, state: PipelineState) -> dict[str, str]:
        store = self.deps.feedback
        return feedback_values(store.notes(state.post_type) if store else [])

    def _emotion(self, state: PipelineState) -> dict[str, str]:
        """The emotion guidance (and tone examples, if a dataset is configured). Empty unless the type offers it."""
        emotion = state.emotion if self.profile(state).emotions else None
        examples = None
        if emotion and self.deps.emotions is not None:
            examples = self.deps.emotions.pick(emotion, f"{state.topic} {state.context[:300]}")
        return emotion_values(self.name, emotion, examples)
