"""Split page text into overlapping chunks, preferring sentence and word boundaries."""

from __future__ import annotations

import re

from pydantic import BaseModel

_SPACE = re.compile(r"\s+")
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*\s")


class Chunk(BaseModel):
    id: str                      # "<page index>:<chunk index>", unique within one index
    url: str | None
    title: str
    text: str
    position: int                # chunk index within its page (neighbours = position ± 1)


def chunk_text(text: str, size: int = 1200, overlap: int = 150) -> list[str]:
    """Greedy windows of at most `size` characters; each starts `overlap` characters before the last ended."""
    if size < 50:
        raise ValueError("chunk size must be >= 50")
    if not 0 <= overlap < size // 2:
        raise ValueError("overlap must satisfy 0 <= overlap < size / 2")
    text = _SPACE.sub(" ", text or "").strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            window = text[start:end]
            ends = [m.end() for m in _SENTENCE_END.finditer(window) if m.end() >= size * 0.6]
            if ends:
                end = start + ends[-1]
            else:
                space = window.rfind(" ")
                if space >= size * 0.6:
                    end = start + space
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        nxt = max(end - overlap, start + 1)
        space = text.find(" ", nxt)                 # begin on a word boundary
        start = (space + 1) if 0 <= space < end else nxt
    return chunks


def chunk_page(page_index: int, title: str, url: str | None, text: str, size: int, overlap: int) -> list[Chunk]:
    return [Chunk(id=f"{page_index}:{i}", url=url, title=title, text=t, position=i)
            for i, t in enumerate(chunk_text(text, size, overlap))]
