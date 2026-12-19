"""Split documents so that no passage can overflow the model's input limit.

Param 2 Embedding accepts 2,048 tokens. Its model card does not say what happens beyond that,
and a tokenizer is not always at hand (for example when the model runs behind HTTP). A
tokenizer that falls back to bytes cannot emit more tokens than the text has UTF-8 bytes, so
limiting *bytes* gives a safe bound without loading one.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

DEFAULT_MAX_BYTES = 1800  # leaves room for the instruction and special tokens
_SENTENCE_END = re.compile(r"(?:[।॥۔؟᱾᱿꯫?!]+[\s\"'”’)]*)|(?:\.(?=\s)\s*)|\n+")
_VIRAMA = {chr(b + 0x4D) for b in range(0x0900, 0x0D80, 0x80)}


@dataclass(frozen=True)
class Span:
    start: int
    end: int


def _size(text: str) -> int:
    return len(text.encode("utf-8", "surrogatepass"))


def _safe_cut(text: str, start: int, limit: int) -> int:
    """Largest cut <= limit that does not separate a letter from its signs or conjunct."""
    floor = start + max(1, (limit - start) // 2)
    for i in range(limit, floor, -1):  # prefer a space
        if text[i - 1].isspace():
            return i
    for i in range(limit, start + 1, -1):
        if i >= len(text):
            return i
        joins = unicodedata.category(text[i])[0] == "M" or text[i] in "\u200c\u200d"
        if not joins and text[i - 1] not in _VIRAMA and text[i - 1] != "\u200d":
            return i
    return limit


def _pieces(text: str, max_bytes: int) -> list[Span]:
    cuts = [m.end() for m in _SENTENCE_END.finditer(text)] + [len(text)]
    out: list[Span] = []
    start = 0
    for end in cuts:
        while end > start and _size(text[start:end]) > max_bytes:
            # Walk forward to the byte limit, then back to a safe boundary.
            used, limit = 0, start
            while limit < end and used + _size(text[limit]) <= max_bytes:
                used += _size(text[limit])
                limit += 1
            cut = _safe_cut(text, start, limit)
            out.append(Span(start, cut))
            start = cut
        if end > start:
            out.append(Span(start, end))
            start = end
    return out


def chunk(text: str, max_bytes: int = DEFAULT_MAX_BYTES, overlap: bool = True) -> list[Span]:
    """Pack sentences into passages. Offsets index into ``text``, so citations are exact."""
    if max_bytes < 64:
        raise ValueError("max_bytes must be at least 64")
    pieces = [p for p in _pieces(text, max_bytes) if text[p.start : p.end].strip()]
    spans: list[Span] = []
    i = 0
    while i < len(pieces):
        j, size = i, 0
        while j < len(pieces):
            step = _size(text[pieces[j].start : pieces[j].end])
            if j > i and (size + step > max_bytes or pieces[j].start != pieces[j - 1].end):
                break
            size += step
            j += 1
        s, e = pieces[i].start, pieces[j - 1].end
        while e > s and text[e - 1].isspace():
            e -= 1
        while s < e and text[s].isspace():
            s += 1
        spans.append(Span(s, e))
        if j >= len(pieces):
            break
        # Repeat the last short sentence so that a fact spanning the boundary stays whole.
        last = pieces[j - 1]
        small = _size(text[last.start : last.end]) <= max_bytes // 4
        i = j - 1 if overlap and small and j - 1 > i else j
    return spans
