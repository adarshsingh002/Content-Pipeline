"""Feedback memory: the reader's rating and picks on a finished post, reused as style notes.

No model is trained. Entries go to a local JSONL file; the most recent picks for a post type are added
to the Writer's prompt. A rating without picks is recorded but says nothing about what to change.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Literal

from filelock import FileLock
from pydantic import BaseModel

log = logging.getLogger(__name__)

Rating = Literal["satisfactory", "needs_improvement", "unsatisfactory"]
Change = Literal["too_long", "too_short", "too_formal", "too_casual", "too_technical", "too_simple",
                 "missed_details", "no_hashtags_emojis"]

CHANGES: dict[str, str] = {
    "too_long": "Earlier posts were too long: aim for the lower half of the length range.",
    "too_short": "Earlier posts were too short: aim for the upper half of the length range.",
    "too_formal": "Earlier posts were too formal: write in a more relaxed voice.",
    "too_casual": "Earlier posts were too casual: write in a more formal voice.",
    "too_technical": "Earlier posts were too technical: explain terms and use plainer language.",
    "too_simple": "Earlier posts were too simple: go into more technical depth.",
    "missed_details": "Earlier posts left out details from the brief: include every detail the brief gives.",
    "no_hashtags_emojis": "Do not use hashtags or emojis.",
}
OPPOSITES = {"too_long": "too_short", "too_short": "too_long", "too_formal": "too_casual",
             "too_casual": "too_formal", "too_technical": "too_simple", "too_simple": "too_technical"}


class Feedback(BaseModel):
    ts: float
    run_id: str
    post_type: str
    rating: Rating
    changes: list[Change] = []


class FeedbackStore:
    def __init__(self, path: str | Path, max_notes: int = 3) -> None:
        self.path, self.max_notes = Path(path), max_notes

    def save(self, run_id: str, post_type: str, rating: str, changes: list[str]) -> None:
        entry = Feedback(ts=time.time(), run_id=run_id, post_type=post_type, rating=rating,
                         changes=list(dict.fromkeys(changes)))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(f"{self.path}.lock"), self.path.open("a", encoding="utf-8") as f:
            f.write(entry.model_dump_json() + "\n")

    def _entries(self) -> list[Feedback]:
        """Oldest first, one per run (the last submission wins)."""
        if not self.path.is_file():
            return []
        latest: dict[str, Feedback] = {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                e = Feedback.model_validate_json(line)
            except ValueError:
                log.warning("skipping a damaged line in %s", self.path)
                continue
            latest.pop(e.run_id, None)
            latest[e.run_id] = e
        return list(latest.values())

    def notes(self, post_type: str) -> list[str]:
        """Up to `max_notes` distinct notes for this post type, newest first; a newer opposite pick wins."""
        picked: list[str] = []
        for e in reversed(self._entries()):
            if e.post_type != post_type:
                continue
            for c in e.changes:
                if len(picked) < self.max_notes and c not in picked and OPPOSITES.get(c) not in picked:
                    picked.append(c)
        return [CHANGES[c] for c in picked]


def prompt_values(notes: list[str]) -> dict[str, str]:
    """The Writer's {feedback_block}. No notes renders as nothing, leaving the prompt unchanged."""
    from pipeline.agents.base import load_prompt, render   # lazy: base imports the config package

    if not notes:
        return {"feedback_block": ""}
    lines = "\n".join(f"- {n}" for n in notes)
    return {"feedback_block": "\n\n" + render(load_prompt("shared")["feedback_writer"], lines=lines)}
