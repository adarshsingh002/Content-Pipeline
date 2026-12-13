"""Emotion control for social posts: six fixed emotions, plus tone examples from the GoEmotions dataset.

The Writer is told which emotion the post should carry. If `emotions.dataset_path` points at a GoEmotions download,
it also sees a few real comments that express that emotion, as a *feel* reference only: they are never sources,
are never cited, and the Researcher and Fact-Checker never see them. Nothing is trained; the dataset is read into
memory once.

GoEmotions has 27 emotions plus neutral. They are folded into the six below; labels with no clean home
(approval, confusion, curiosity, desire, disgust, embarrassment, neutral) and rows with mixed emotions are skipped.
"""

from __future__ import annotations

import csv
import logging
import re
import zlib
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Literal

log = logging.getLogger(__name__)

EMOTIONS: tuple[str, ...] = ("anger", "fear", "joy", "love", "sadness", "surprise")
Emotion = Literal["anger", "fear", "joy", "love", "sadness", "surprise"]

# GoEmotions label -> one of the six
FOLD: dict[str, str] = {
    "anger": "anger", "annoyance": "anger",
    "fear": "fear", "nervousness": "fear",
    "joy": "joy", "amusement": "joy", "excitement": "joy", "optimism": "joy", "pride": "joy", "relief": "joy",
    "love": "love", "admiration": "love", "caring": "love", "gratitude": "love",
    "sadness": "sadness", "disappointment": "sadness", "grief": "sadness", "remorse": "sadness",
    "surprise": "surprise", "realization": "surprise",
}

# the order of data/emotions.txt in the GoEmotions release (label ids in the TSVs index into it)
DEFAULT_LABELS = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity",
                  "desire", "disappointment", "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
                  "joy", "love", "nervousness", "optimism", "pride", "realization", "relief", "remorse", "sadness",
                  "surprise", "neutral"]

MIN_CHARS, MAX_CHARS = 40, 200
POOL = 300                                    # candidates per emotion that examples are drawn from
_BLOCKED = re.compile(r"\b(fuck\w*|shit\w*|bitch\w*|cunt|dick\w*|nigg\w*|fag\w*|retard\w*|whore|slut|rape\w*)\b", re.I)
_MASKED = re.compile(r"\[(NAME|RELIGION)\]|https?://|www\.|/r/|\bu/\w", re.I)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("<", "").replace(">", "")).strip()


def _label_names(root: Path) -> list[str]:
    f = root / "emotions.txt" if root.is_dir() else root.with_name("emotions.txt")
    if f.is_file():
        names = [x.strip() for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        if names:
            return names
    return DEFAULT_LABELS


def _files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    tsv = [root / n for n in ("train.tsv", "dev.tsv", "test.tsv") if (root / n).is_file()]
    return tsv or sorted(root.glob("*.tsv")) or sorted(root.glob("*.csv"))


def _usable(text: str, raw: str) -> bool:
    return MIN_CHARS <= len(text) <= MAX_CHARS and not _BLOCKED.search(text) and not _MASKED.search(raw)


def _from_tsv(files: list[Path], names: list[str]) -> dict[str, list[str]]:
    """The processed release: text <tab> comma-separated label ids <tab> id (one row per comment)."""
    out: dict[str, list[str]] = {e: [] for e in EMOTIONS}
    seen: set[str] = set()
    for f in files:
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            cols = line.split("\t")
            if len(cols) < 2:
                continue
            text = _clean(cols[0])
            if not _usable(text, cols[0]):
                continue
            try:
                labels = {names[int(i)] for i in cols[1].split(",") if i.strip()}
            except (ValueError, IndexError):
                continue
            folded = {FOLD.get(label) for label in labels}
            if len(folded) != 1 or None in folded or text.lower() in seen:
                continue                                   # mixed emotions, or one we do not use, or a repeat
            seen.add(text.lower())
            out[folded.pop()].append(text)
    return out


def _from_csv(files: list[Path]) -> dict[str, list[str]]:
    """The raw release (goemotions_1..3.csv): one row per annotator, one 0/1 column per label.

    A comment is kept for an emotion only when at least two annotators chose it and more of them chose it than any other
    of the six, or neutral. Comments marked "very unclear" are skipped.
    """
    votes: dict[str, Counter] = {}
    raters: Counter = Counter()
    texts: dict[str, str] = {}
    for f in files:
        with f.open(encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                cid = row.get("id") or row.get("text", "")
                if row.get("example_very_unclear", "").strip().lower() == "true":
                    continue
                texts.setdefault(cid, row.get("text", ""))
                raters[cid] += 1
                mine = {FOLD[k] for k, v in row.items() if k in FOLD and v == "1"}
                if row.get("neutral") == "1":
                    mine.add("neutral")
                votes.setdefault(cid, Counter()).update(mine)
    out: dict[str, list[tuple[float, int, str]]] = {e: [] for e in EMOTIONS}
    seen: set[str] = set()
    for cid, c in votes.items():
        if not c:
            continue
        (top, n), *rest = c.most_common(2) + [(None, 0)]
        if top is None or top == "neutral" or n < 2 or rest[0][1] >= n:
            continue
        text = _clean(texts[cid])
        if _usable(text, texts[cid]) and text.lower() not in seen:
            seen.add(text.lower())
            out[top].append((n / raters[cid], n, text))
    # strongest agreement first: the examples should be clear cases of the emotion, not borderline ones
    return {e: [t for _, _, t in sorted(v, key=lambda x: (-x[0], -x[1]))] for e, v in out.items()}


@lru_cache(maxsize=4)
def load_goemotions(path: str) -> dict[str, tuple[str, ...]]:
    """{emotion: usable comments}. Reads the processed .tsv files or the raw goemotions_*.csv files, in a folder or alone."""
    root = Path(path).expanduser()
    files = _files(root) if root.exists() else []
    if not files:
        raise FileNotFoundError(f"no GoEmotions .tsv or .csv files at {path}")
    out = _from_csv(files) if files[0].suffix == ".csv" else _from_tsv(files, _label_names(root))
    return {e: tuple(v) for e, v in out.items()}


class EmotionExamples:
    """Picks a few comments that express an emotion, preferring ones that share words with the topic and brief."""

    def __init__(self, data: dict[str, tuple[str, ...]], n: int = 4) -> None:
        self.data, self.n = data, n

    @classmethod
    def from_config(cls, cfg) -> "EmotionExamples | None":
        """None when no dataset is configured or it cannot be read: the emotion instruction still works without it."""
        if not cfg.dataset_path:
            return None
        try:
            return cls(load_goemotions(str(cfg.dataset_path)), cfg.examples)
        except (OSError, ValueError) as e:
            log.warning("emotion examples disabled: %s", e)
            return None

    def pick(self, emotion: str, query: str = "", n: int | None = None) -> list[str]:
        """`n` comments from the strongest-agreement `POOL` for the emotion.

        The choice is seeded by `query` (topic and brief): the same request gets the same examples, a different one gets
        different examples, so posts do not all borrow the same few comments. Topic words are deliberately not matched:
        the examples are about how the feeling sounds, and word overlap mostly finds filler words.
        """
        n = self.n if n is None else n
        pool = self.data.get(emotion, ())[:POOL]
        if not pool or n <= 0:
            return []
        n = min(n, len(pool))
        start = zlib.crc32(query.encode("utf-8")) % len(pool)
        step = max(1, len(pool) // n)
        return [pool[(start + k * step) % len(pool)] for k in range(n)]


def prompt_values(agent: str, emotion: str | None, examples: list[str] | None = None) -> dict[str, str]:
    """Placeholder values for the emotion blocks of the Writer and Editor prompts.

    No emotion renders as empty strings, so prompts are byte-identical to what they were before this feature.
    """
    from pipeline.agents.base import load_prompt, render   # lazy: base imports the config package

    key = {"writer": "emotion_block", "editor": "emotion_note"}[agent]
    if not emotion:
        return {key: ""}
    sh = load_prompt("shared")
    values = dict(emotion=emotion, description=sh[f"emotion_{emotion}"])
    if agent == "editor":
        return {key: "\n\n" + render(sh["emotion_editor"], **values)}
    shown = render(sh["emotion_examples"], lines="\n".join(f"- {t}" for t in examples)) if examples else ""
    return {key: "\n\n" + render(sh["emotion_writer"], **values, examples=("\n\n" + shown) if shown else "")}
