"""Storage and hybrid search."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .chunk import DEFAULT_MAX_BYTES, chunk
from .embed import Embedder, EmbeddingError, EmbeddingUnavailable
from .lexical import LexicalIndex, LexicalResult

log = logging.getLogger("indicrecall")

# Chosen on Hindi and Telugu, then checked on the other languages (docs/BENCHMARK.md).
LEXICAL_WEIGHT = 8.0
SOUND_BOOST = 8.0
# Large enough to outvote any similarity: whoever types a circular number wants that circular.
REFERENCE_BONUS = 20.0
MIN_COVERAGE = 0.2  # with a similarity floor set, weaker word matches count as noise

MAX_TITLE = 200
Mode = Literal["auto", "dense", "lexical"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS docs (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, text TEXT NOT NULL,
  metadata TEXT NOT NULL, hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY, doc_id TEXT NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
  start INTEGER NOT NULL, end INTEGER NOT NULL, vector BLOB
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
"""


class IndexMismatch(RuntimeError):
    """Stored vectors came from a different model or size and must not be mixed."""


@dataclass
class Document:
    id: str
    text: str
    title: str = ""
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class Hit:
    doc_id: str
    title: str
    text: str
    start: int
    end: int
    score: float
    similarity: float | None  # cosine from the embedding model
    coverage: float  # share of the query's information found as words or sounds
    matched: list[str]
    metadata: dict[str, str]


@dataclass
class SearchResult:
    hits: list[Hit]
    mode: str
    degraded: bool
    reason: str | None
    took_ms: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AddResult:
    added: int = 0
    unchanged: int = 0
    chunks: int = 0
    without_vectors: int = 0


def fuse(
    similarity: np.ndarray | None,
    lexical: LexicalResult,
    lexical_weight: float = LEXICAL_WEIGHT,
    sound_boost: float = SOUND_BOOST,
) -> np.ndarray:
    """Combine both signals.

    Coverage (``lexical.scores``) is absolute, 0 to 1, not a rank. When a Hindi question meets
    English documents almost nothing overlaps, coverage stays near zero, and the embedding decides
    alone. Rank fusion lacks this: it rewards the best keyword match even when it is a bad one.

    When most words matched by sound only, the query is probably romanised, which embedding
    models handle poorly, so the words count for more.
    """
    coverage = lexical.scores
    if similarity is None:
        keyword: np.ndarray = coverage + lexical.exact
        return keyword
    valid = np.isfinite(similarity)
    z = np.zeros_like(similarity)
    if valid.sum() > 1:
        s = similarity[valid]
        z[valid] = (s - s.mean()) / max(float(s.std()), 0.005)
    best = float(coverage.max()) if coverage.size else 0.0
    weight = lexical_weight * (1 + sound_boost * lexical.sound_share * best)
    out: np.ndarray = z + weight * coverage + REFERENCE_BONUS * lexical.exact
    return out


class Engine:
    """One corpus. Safe to share between threads; use a single process per database file."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        embedder: Embedder | None = None,
        *,
        max_bytes: int = DEFAULT_MAX_BYTES,
        lexical_weight: float = LEXICAL_WEIGHT,
        sound_boost: float = SOUND_BOOST,
    ) -> None:
        if max_bytes < 100:
            raise ValueError("max_bytes must be at least 100")
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._embedder = embedder
        self._max_bytes = max_bytes
        self._weights = (lexical_weight, sound_boost)
        self._lock = threading.RLock()
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        try:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript(_SCHEMA)
            self._check_fingerprint()
            self._load()
        except BaseException:
            self._db.close()
            raise

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # --- storage --------------------------------------------------------------------

    def _meta(self, key: str) -> str | None:
        row = self._db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def _check_fingerprint(self) -> None:
        stored = self._meta("fingerprint")
        if self._embedder and stored and stored != self._embedder.fingerprint:
            raise IndexMismatch(
                f"this index was built with {stored!r}, not {self._embedder.fingerprint!r}. "
                "Run: indicrecall reindex"
            )

    def _load(self) -> None:
        """(Re)build the in-memory index from the database."""
        self._lex = LexicalIndex()
        self._rows: list[tuple[int, str, int, int]] = []  # chunk id, doc id, start, end
        self._doc_rows: dict[str, list[int]] = {}
        self._docs: dict[str, Document] = {}
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        self._has_vector = np.zeros(0, dtype=bool)
        for id_, title, text, meta in self._db.execute("SELECT id,title,text,metadata FROM docs"):
            self._docs[id_] = Document(id_, text, title, json.loads(meta))
        for cid, doc_id, start, end, blob in self._db.execute(
            "SELECT id,doc_id,start,end,vector FROM chunks ORDER BY id"
        ):
            vec = np.frombuffer(blob, dtype=np.float32) if blob else None
            self._append(cid, self._docs[doc_id], start, end, vec)

    def _append(self, cid: int, doc: Document, start: int, end: int, vec: np.ndarray | None) -> None:
        row = self._lex.add(self._passage(doc, start, end))
        self._rows.append((cid, doc.id, start, end))
        self._doc_rows.setdefault(doc.id, []).append(row)
        if row >= len(self._has_vector):
            size = max(64, 2 * len(self._has_vector))
            self._has_vector = np.resize(self._has_vector, size) if row else np.zeros(size, bool)
            self._has_vector[row:] = False
            grown = np.zeros((size, self._vectors.shape[1]), dtype=np.float32)
            grown[: len(self._vectors)] = self._vectors
            self._vectors = grown
        if vec is not None:
            self._set_vector(row, vec)

    def _set_vector(self, row: int, vec: np.ndarray) -> None:
        if not self._vectors.shape[1]:
            self._vectors = np.zeros((len(self._has_vector), len(vec)), dtype=np.float32)
        if len(vec) != self._vectors.shape[1]:
            raise IndexMismatch(
                f"vector has {len(vec)} dimensions, the index has {self._vectors.shape[1]}. "
                "Run: indicrecall reindex"
            )
        self._vectors[row] = vec
        self._has_vector[row] = True

    def _heading(self, doc: Document) -> str:
        """The title, cut so that it never takes more than a third of a passage."""
        raw = doc.title.encode()[: self._max_bytes // 3]
        return raw.decode("utf-8", "ignore") + "\n" if raw else ""

    def _passage(self, doc: Document, start: int, end: int) -> str:
        return self._heading(doc) + doc.text[start:end]

    def _forget_rows(self, doc_id: str) -> None:
        for row in self._doc_rows.pop(doc_id, []):
            self._lex.remove(row)
            self._has_vector[row] = False
        self._docs.pop(doc_id, None)

    # --- writing --------------------------------------------------------------------

    def add(self, documents: Iterable[Document]) -> AddResult:
        """Insert or replace documents. Unchanged ones are skipped, so re-running is cheap."""
        result = AddResult()
        todo: OrderedDict[str, tuple[Document, str]] = OrderedDict()
        for doc in documents:
            doc = Document(doc.id.strip(), doc.text.encode("utf-8", "replace").decode(),
                           " ".join(doc.title.split())[:MAX_TITLE], dict(doc.metadata))  # fmt: skip
            if not doc.id:
                raise ValueError("document id is empty")
            if not doc.text.strip():
                raise ValueError(f"document {doc.id!r} has no text")
            payload = json.dumps([doc.title, doc.text, doc.metadata], sort_keys=True)
            todo[doc.id] = (doc, hashlib.sha256(payload.encode()).hexdigest())
            todo.move_to_end(doc.id)
        with self._lock:
            known = {
                i: h for i in todo for (h,) in self._db.execute("SELECT hash FROM docs WHERE id=?", (i,))
            }
        work = []
        for doc, digest in todo.values():
            if known.get(doc.id) == digest:
                result.unchanged += 1
                continue
            room = self._max_bytes - len(self._heading(doc).encode())
            work.append((doc, digest, chunk(doc.text, room)))
        passages = [self._passage(d, s.start, s.end) for d, _, spans in work for s in spans]
        vectors = self._embed_documents(passages)  # slow, so done without holding the lock
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                if vectors is not None and self._embedder:
                    self._db.execute(
                        "INSERT OR IGNORE INTO meta VALUES('fingerprint',?)",
                        (self._embedder.fingerprint,),
                    )
                    self._check_dimension(vectors)
                inserted = []
                n = 0
                for doc, digest, spans in work:
                    self._db.execute("DELETE FROM docs WHERE id=?", (doc.id,))
                    self._db.execute(
                        "INSERT INTO docs VALUES(?,?,?,?,?)",
                        (doc.id, doc.title, doc.text,
                         json.dumps(doc.metadata, ensure_ascii=False), digest),
                    )  # fmt: skip
                    for span in spans:
                        vec = vectors[n] if vectors is not None else None
                        n += 1
                        cid = self._db.execute(
                            "INSERT INTO chunks(doc_id,start,end,vector) VALUES(?,?,?,?)",
                            (doc.id, span.start, span.end, vec.tobytes() if vec is not None else None),
                        ).lastrowid
                        inserted.append((cid, doc, span, vec))
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            for doc, _, _ in work:
                self._forget_rows(doc.id)
                self._docs[doc.id] = doc
            for cid, doc, span, vec in inserted:
                self._append(int(cid or 0), doc, span.start, span.end, vec)
            self._compact()
        result.added = len(work)
        result.chunks = len(passages)
        result.without_vectors = len(passages) if vectors is None else 0
        return result

    def _check_dimension(self, vectors: np.ndarray) -> None:
        width = self._vectors.shape[1]
        if width and self._has_vector.any() and vectors.shape[1] != width:
            raise IndexMismatch(
                f"the model now returns {vectors.shape[1]} dimensions, the index has {width}. "
                "Run: indicrecall reindex"
            )

    def _embed_documents(self, passages: Sequence[str]) -> np.ndarray | None:
        if not self._embedder or not passages:
            return None
        try:
            return self._embedder.documents(passages)
        except EmbeddingUnavailable as exc:
            log.warning("storing %d passages without vectors: %s", len(passages), exc)
            return None

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self._docs:
                return False
            self._db.execute("DELETE FROM docs WHERE id=?", (doc_id,))
            self._forget_rows(doc_id)
            self._compact()
            return True

    def _compact(self) -> None:
        if self._lex.dead > 1000 and self._lex.dead > len(self._lex) // 3:
            self._load()

    def backfill(self, batch: int = 64) -> int:
        """Embed passages stored while the model was unavailable. Raises if it still is."""
        if not self._embedder:
            return 0
        done = 0
        while True:
            with self._lock:
                rows = [
                    (row, self._rows[row])
                    for rs in self._doc_rows.values() for row in rs if not self._has_vector[row]
                ][:batch]  # fmt: skip
                texts = [self._passage(self._docs[d], s, e) for _, (_, d, s, e) in rows]
            if not rows:
                return done
            vectors = self._embedder.documents(texts)
            with self._lock:
                self._check_dimension(vectors)
                self._db.execute("BEGIN IMMEDIATE")
                try:
                    self._db.execute(
                        "INSERT OR IGNORE INTO meta VALUES('fingerprint',?)",
                        (self._embedder.fingerprint,),
                    )
                    for (_, (cid, *_r)), vec in zip(rows, vectors, strict=True):
                        self._db.execute("UPDATE chunks SET vector=? WHERE id=?", (vec.tobytes(), cid))
                    self._db.execute("COMMIT")
                except BaseException:
                    self._db.execute("ROLLBACK")
                    raise
                for (row, info), vec in zip(rows, vectors, strict=True):
                    # The document may have been replaced or the index compacted meanwhile.
                    if row < len(self._rows) and self._rows[row] == info:
                        if row in self._doc_rows.get(info[1], []):
                            self._set_vector(row, vec)
            done += len(rows)

    @staticmethod
    def drop_vectors(path: str | Path) -> None:
        """Forget all vectors so that another model can be used. Documents are kept."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(str(path))) as db, db:
            db.executescript(_SCHEMA)
            db.execute("UPDATE chunks SET vector=NULL")
            db.execute("DELETE FROM meta WHERE key='fingerprint'")

    # --- reading --------------------------------------------------------------------

    def get(self, doc_id: str) -> Document | None:
        with self._lock:
            return self._docs.get(doc_id)

    def ids(self) -> list[str]:
        with self._lock:
            return list(self._docs)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            live = sum(len(r) for r in self._doc_rows.values())
            return {
                "documents": len(self._docs),
                "passages": live,
                "passages_without_vectors": live - int(self._has_vector.sum()),
                "dimensions": int(self._vectors.shape[1]),
                "embedder": self._embedder.fingerprint if self._embedder else None,
            }

    def _query_vector(self, query: str) -> np.ndarray:
        assert self._embedder
        with self._lock:
            if query in self._cache:
                self._cache.move_to_end(query)
                return self._cache[query]
        vec = self._embedder.query(query)
        with self._lock:
            self._cache[query] = vec
            while len(self._cache) > 1024:
                self._cache.popitem(last=False)
        return vec

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        mode: Mode = "auto",
        filters: dict[str, str] | None = None,
        max_per_doc: int = 2,
        group_by: str | None = None,
        min_similarity: float | None = None,
    ) -> SearchResult:
        """Best passages for a query.

        ``group_by`` names a metadata field; each value appears once, with its best passage. Use it
        when the same content exists in several languages. ``min_similarity`` drops hits that match
        neither in meaning nor in words. The right value depends on the model.
        """
        started = time.perf_counter()
        query = " ".join(query.encode("utf-8", "replace").decode().split())
        if not query:
            raise ValueError("query is empty")
        if k < 1 or max_per_doc < 1:
            raise ValueError("k and max_per_doc must be at least 1")
        reason: str | None = None
        vec: np.ndarray | None = None
        if mode != "lexical":
            if not self._embedder:
                reason = "no embedding model is configured"
            else:
                try:
                    vec = self._query_vector(query)
                except (EmbeddingUnavailable, EmbeddingError) as exc:
                    reason = str(exc)
                    log.warning("keyword search only: %s", exc)
        if mode == "dense" and vec is None:
            raise EmbeddingUnavailable(reason or "no embedding available")

        with self._lock:
            n = len(self._rows)
            lex = self._lex.search(query)
            similarity: np.ndarray | None = None
            if vec is not None and self._has_vector[:n].any():
                if len(vec) != self._vectors.shape[1]:
                    raise IndexMismatch("query and index dimensions differ. Run: indicrecall reindex")
                similarity = np.where(self._has_vector[:n], self._vectors[:n] @ vec, np.nan)
            elif vec is not None and n:
                reason = "no passage has a vector yet; run backfill"
            if mode == "dense" and n and similarity is None:
                raise EmbeddingUnavailable(reason or "no passage has a vector yet")
            if mode == "dense" and similarity is not None:
                scores = np.nan_to_num(similarity, nan=-np.inf)
                allowed = np.isfinite(similarity)
            else:
                scores = fuse(similarity, lex, *self._weights)
                allowed = self._lex.alive.copy()
                if similarity is None:
                    allowed &= lex.scores > 0
            if filters:
                for doc_id, rows in self._doc_rows.items():
                    meta = self._docs[doc_id].metadata
                    if any(meta.get(key) != value for key, value in filters.items()):
                        allowed[rows] = False
            if min_similarity is not None:
                related = (lex.scores >= MIN_COVERAGE) | (lex.exact > 0)
                if similarity is not None:
                    related |= np.nan_to_num(similarity, nan=-1.0) >= min_similarity
                allowed &= related
            picked: list[int] = []
            seen: dict[tuple[str, str], int] = {}
            for row in self._ranked(scores, allowed, k * max_per_doc * 4):
                doc_id = self._rows[row][1]
                group = self._docs[doc_id].metadata.get(group_by) if group_by else None
                slot, limit = (("group", group), 1) if group else (("doc", doc_id), max_per_doc)
                if seen.get(slot, 0) >= limit:
                    continue
                seen[slot] = seen.get(slot, 0) + 1
                picked.append(row)
                if len(picked) == k:
                    break
            matched = self._lex.explain(query, picked)
            hits = []
            for row in picked:
                _, doc_id, start, end = self._rows[row]
                doc = self._docs[doc_id]
                sim = None if similarity is None or np.isnan(similarity[row]) else similarity[row]
                hits.append(
                    Hit(
                        doc_id, doc.title, doc.text[start:end], start, end,
                        round(float(scores[row]), 4),
                        None if sim is None else round(float(sim), 4),
                        round(float(lex.scores[row]), 4), matched[row], doc.metadata,
                    )
                )  # fmt: skip
        used = "lexical" if similarity is None else "dense" if mode == "dense" else "hybrid"
        took = round((time.perf_counter() - started) * 1000, 2)
        degraded = mode != "lexical" and similarity is None and self._embedder is not None and n > 0
        return SearchResult(hits, used, degraded, reason if mode != "lexical" else None, took)

    @staticmethod
    def _ranked(scores: np.ndarray, allowed: np.ndarray, first: int) -> Iterable[int]:
        """Rows from best to worst. Sorts a small head first, and the rest only if needed."""
        rows = np.flatnonzero(allowed)
        if len(rows) > first:
            part = np.argpartition(-scores[rows], first)
            head, tail = rows[part[:first]], rows[part[first:]]
        else:
            head, tail = rows, rows[:0]
        for block in (head, tail):
            if len(block):
                yield from (int(r) for r in block[np.lexsort((block, -scores[block]))])
