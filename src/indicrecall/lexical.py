"""In-memory BM25 index over two fields: words as written, and their sound keys."""

from __future__ import annotations

import math
from array import array
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import text as tx

K1 = 1.2
B = 0.75
SUBWORD_WEIGHT = 0.5  # a word's n-grams together count for this share of the whole word
PHONETIC_WEIGHT = 0.7  # a sound match is weaker evidence than a spelling match


@dataclass
class _Field:
    postings: dict[str, tuple[array[int], array[int]]] = field(default_factory=dict)
    lengths: list[int] = field(default_factory=list)
    _arrays: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    _norm: np.ndarray | None = None

    def add(self, row: int, terms: Counter[str]) -> None:
        self._arrays.clear()
        self._norm = None
        self.lengths.append(sum(terms.values()))
        for term, tf in terms.items():
            rows, tfs = self.postings.setdefault(term, (array("I"), array("I")))
            rows.append(row)
            tfs.append(tf)

    def arrays(self, term: str) -> tuple[np.ndarray, np.ndarray] | None:
        if term not in self.postings:
            return None
        if term not in self._arrays:
            rows, tfs = self.postings[term]
            self._arrays[term] = (np.array(rows, dtype=np.int64), np.array(tfs, dtype=np.float32))
        return self._arrays[term]

    def length_norm(self) -> np.ndarray:
        if self._norm is None:
            lengths = np.asarray(self.lengths, dtype=np.float32)
            self._norm = K1 * (1 - B + B * lengths / max(float(lengths.mean()), 1.0))
        return self._norm


@dataclass
class LexicalResult:
    scores: np.ndarray  # 0..1: share of the query's information found in each row
    exact: np.ndarray  # 0..1: share of the query's reference numbers found in each row
    sound_share: float = 0.0  # share of query words that were only found by sound


class LexicalIndex:
    """Rows are append-only. Deleting marks a row dead; the owner rebuilds when many are dead."""

    def __init__(self) -> None:
        self._words = _Field()
        self._subs = _Field()
        self._sound = _Field()
        self._alive: list[bool] = []
        self._alive_array: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._alive)

    @property
    def alive(self) -> np.ndarray:
        if self._alive_array is None:
            self._alive_array = np.asarray(self._alive, dtype=bool)
        return self._alive_array

    @property
    def dead(self) -> int:
        return len(self._alive) - sum(self._alive)

    def add(self, text: str) -> int:
        row = len(self._alive)
        norm = tx.normalize(text)
        tokens = tx.words(norm, normalized=True)
        self._words.add(row, Counter(tokens) + Counter(tx.identifiers(norm)))
        self._subs.add(row, Counter(g for w in tokens for g in tx.subwords(w)))
        self._sound.add(row, Counter(k for w in tokens if (k := tx.phonetic(w))))
        self._alive.append(True)
        self._alive_array = None
        return row

    def remove(self, row: int) -> None:
        self._alive[row] = False
        self._alive_array = None

    def _accumulate(self, fld: _Field, term: str, weight: float, out: np.ndarray) -> float:
        """Add one term's contribution and return the most it could have contributed."""
        entry = fld.arrays(term)
        df = len(entry[0]) if entry else 0
        idf = math.log(1 + (len(self._alive) - df + 0.5) / (df + 0.5))
        if entry:
            rows, tf = entry
            # BM25's term-frequency part, capped so that each term contributes 0..1.
            gain = tf * (K1 + 1) / (tf + fld.length_norm()[rows]) / 1.6
            out[rows] += weight * idf * np.minimum(1.0, gain)
        return weight * idf

    def _sound_key(self, token: str) -> str:
        """Key to search by sound, or "" if the word exists as written or has no match."""
        if token in self._words.postings:
            return ""
        return next((k for k in tx.phonetic_keys(token) if k in self._sound.postings), "")

    def search(self, query: str) -> LexicalResult:
        scores = np.zeros(len(self._alive), dtype=np.float32)
        if not len(scores):
            return LexicalResult(scores, scores)
        norm = tx.normalize(query)
        plain = tx.words(norm, normalized=True)
        possible, by_sound = 0.0, 0
        for tok in dict.fromkeys(plain + tx.identifiers(norm)):
            key = self._sound_key(tok)
            if key:
                by_sound += 1
                possible += self._accumulate(self._sound, key, PHONETIC_WEIGHT, scores)
                continue
            grams = tx.subwords(tok)
            whole = 1.0 - SUBWORD_WEIGHT if grams else 1.0
            possible += self._accumulate(self._words, tok, whole, scores)
            for g in grams:
                possible += self._accumulate(self._subs, g, SUBWORD_WEIGHT / len(grams), scores)
        if possible > 0:
            scores /= possible
        scores[~self.alive] = 0.0
        exact = np.zeros_like(scores)
        wanted = [r for r in dict.fromkeys(tx.references(norm)) if r in self._words.postings]
        for ref in wanted:
            rows = self._words.postings[ref][0]
            # "2.5" or a helpline number on every page is not a reference to one document.
            if len(rows) <= max(5, len(scores) // 100):
                exact[rows] += 1 / len(wanted)
        exact[~self.alive] = 0.0
        return LexicalResult(scores, exact, by_sound / max(1, len(set(plain))))

    def explain(self, query: str, rows: list[int]) -> dict[int, list[str]]:
        """Which query words were found in each row, by spelling or by sound."""
        found: dict[int, list[str]] = {r: [] for r in rows}
        norm = tx.normalize(query)
        for tok in dict.fromkeys(tx.words(norm, normalized=True) + tx.identifiers(norm)):
            entry = self._words.arrays(tok)
            if entry is None:
                entry = self._sound.arrays(self._sound_key(tok))
            if entry is not None:
                for r in rows:
                    i = int(np.searchsorted(entry[0], r))
                    if i < len(entry[0]) and entry[0][i] == r:
                        found[r].append(tok)
        return found
