"""Retrieval benchmark on XQuAD-IN (Google's IndicGenBench, CC BY-SA 4.0).

Questions were translated by people into 12 Indian languages. Each has exactly one correct
passage. Four tasks are measured for each language:

* same      - question and passages in the same language
* romanised - the question transliterated to Latin letters (generated, see ``romanise``)
* to-en     - Indian-language question, English passages
* from-en   - English question, Indian-language passages

The fusion weights were chosen on Hindi and Telugu only. Headline numbers use the others.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
import unicodedata
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from .chunk import chunk
from .embed import Embedder
from .engine import fuse
from .lexical import LexicalIndex

SOURCE = (
    "https://raw.githubusercontent.com/google-research-datasets/indic-gen-bench/main/"
    "xquad_in/xquad_{}_test.json"
)
LANGUAGES = ["hi", "te", "bn", "gu", "kn", "ml", "mr", "pa", "ta", "as", "or", "ur"]
TUNED_ON = {"hi", "te"}
TASKS = ["same", "romanised", "to-en", "from-en"]
METHODS = ["dense", "keyword", "rrf", "indicrecall"]
_SCHEMES = {
    "hi": "devanagari", "mr": "devanagari", "bn": "bengali", "as": "bengali", "gu": "gujarati",
    "kn": "kannada", "ml": "malayalam", "pa": "gurmukhi", "ta": "tamil", "te": "telugu",
    "or": "oriya",
}  # fmt: skip


def romanise(question: str, language: str) -> str:
    """Approximate casual typing: IAST without accents, and without the silent final "a".

    This uses an independent library rather than our own sound key, so the test is not circular.
    Real users spell less regularly; treat these scores as an upper bound.
    """
    from indic_transliteration import sanscript

    swaps = [("ś", "sh"), ("ṣ", "sh"), ("c", "ch"), ("chch", "chchh"), ("ṃ", "n"), ("m̐", "n"),
             ("ṅ", "n"), ("jñ", "gy"), ("ñ", "n"), ("ṛ", "ri"), ("ḥ", "h")]  # fmt: skip
    out = []
    for word in question.split():
        if word.isascii():
            out.append(word.lower())
            continue
        latin = sanscript.transliterate(word, _SCHEMES[language], sanscript.IAST).lower()
        long_a = unicodedata.normalize("NFC", latin).rstrip("?.,!").endswith("ā")
        for old, new in swaps:
            latin = latin.replace(old, new)
        latin = "".join(c for c in unicodedata.normalize("NFD", latin) if c.isascii())
        stem = latin.rstrip("?.,!")
        if language not in ("kn", "ml", "ta", "te", "or") and not long_a and len(stem) > 3:
            latin = stem.removesuffix("a")
        out.append(latin)
    return " ".join(out)


def _load(language: str, cache: Path) -> list[dict[str, str]]:
    path = cache / f"xquad_{language}_test.json"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        reply = httpx.get(SOURCE.format(language), timeout=60, follow_redirects=True)
        reply.raise_for_status()
        json.loads(reply.content)
        path.write_bytes(reply.content)
    rows: list[dict[str, str]] = json.loads(path.read_text("utf-8"))["examples"]
    return rows


def _embed(embedder: Embedder, texts: list[str], kind: str, cache: Path) -> np.ndarray:
    digest = hashlib.sha256(
        json.dumps([embedder.fingerprint, kind, texts]).encode()
    ).hexdigest()[:24]  # fmt: skip
    path = cache / "vectors" / f"{digest}.npy"
    if path.exists():
        cached: np.ndarray = np.load(path)
        return cached
    if kind == "documents":
        out = embedder.documents(texts)
    else:
        out = np.stack([embedder.query(t) for t in texts])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


class _Corpus:
    def __init__(self, passages: list[str], embedder: Embedder | None, cache: Path) -> None:
        self.owner: list[int] = []
        texts: list[str] = []
        self.index = LexicalIndex()
        for i, passage in enumerate(passages):
            for span in chunk(passage):
                text = passage[span.start : span.end]
                texts.append(text)
                self.owner.append(i)
                self.index.add(text)
        self.count = len(passages)
        self.vectors = _embed(embedder, texts, "documents", cache) if embedder else None

    def rank(self, scores: np.ndarray, gold: int) -> int:
        """Rank of the correct passage. Ties count against us."""
        best = np.full(self.count, -np.inf)
        np.maximum.at(best, self.owner, scores)
        return int((best >= best[gold]).sum())


def _rrf(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Reciprocal rank fusion with the usual k=60: the standard hybrid-search recipe."""
    ranks_a, ranks_b = (-a).argsort().argsort(), (-b).argsort().argsort()
    out: np.ndarray = 1 / (61 + ranks_a) + np.where(b > 0, 1 / (61 + ranks_b), 0)
    return out


def _reciprocal(rank: int) -> float:
    return 1 / rank if rank <= 10 else 0.0


def _interval(gains: np.ndarray, queries: int, rng: np.random.Generator) -> tuple[float, float]:
    # Every language has the same questions, so whole questions are resampled, not single rows.
    diff = gains.reshape(-1, queries).mean(0)
    means = rng.choice(diff, (2000, len(diff))).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run(embedder: Embedder | None, queries: int, only: list[str], out: Path) -> int:
    unknown = set(only) - set(LANGUAGES)
    if unknown or queries < 1:
        raise ValueError(f"unknown languages {sorted(unknown)}" if unknown else "--queries must be > 0")
    languages = only or LANGUAGES
    methods = METHODS if embedder else ["keyword"]
    cache = Path("data/bench")
    english = _load("en", cache)
    passage_ids: dict[str, int] = {}
    for row in english:
        passage_ids.setdefault(row["context"], len(passage_ids))
    gold = {row["id"]: passage_ids[row["context"]] for row in english}
    sample = random.Random(7).sample(english, min(queries, len(english)))
    en_corpus = _Corpus(list(passage_ids), embedder, cache)
    en_questions = [row["question"] for row in sample]
    golds = [gold[row["id"]] for row in sample]

    ranks: dict[tuple[str, str, str], list[int]] = {}
    started = time.time()
    for language in languages:
        by_id = {row["id"]: row for row in _load(language, cache)}
        passages = [""] * len(passage_ids)
        for id_, row in by_id.items():
            passages[gold[id_]] = row["context"]
        corpus = _Corpus(passages, embedder, cache)
        native = [by_id[row["id"]]["question"] for row in sample]
        tasks = {"same": (corpus, native), "to-en": (en_corpus, native),
                 "from-en": (corpus, en_questions)}  # fmt: skip
        if language in _SCHEMES:
            tasks["romanised"] = (corpus, [romanise(q, language) for q in native])
        for task, (target, questions) in tasks.items():
            vectors = _embed(embedder, questions, "queries", cache) if embedder else None
            for i, (question, right) in enumerate(zip(questions, golds, strict=True)):
                lex = target.index.search(question)
                scored = {"keyword": lex.scores}
                if vectors is not None and target.vectors is not None:
                    dense = target.vectors @ vectors[i]
                    scored["dense"] = dense
                    scored["rrf"] = _rrf(dense, lex.scores)
                    scored["indicrecall"] = fuse(dense, lex)
                for method in methods:
                    ranks.setdefault((task, language, method), []).append(
                        target.rank(scored[method], right)
                    )
        print(f"{language} done, {time.time() - started:.0f}s", flush=True)
    return _report(ranks, languages, methods, embedder, len(sample), out)


def _report(
    ranks: dict[tuple[str, str, str], list[int]], languages: list[str], methods: list[str],
    embedder: Embedder | None, queries: int, out: Path,
) -> int:  # fmt: skip
    rng = np.random.default_rng(7)
    name = embedder.fingerprint if embedder else "none (keyword only)"
    held = [x for x in languages if x not in TUNED_ON] or languages
    lines = [
        "# Benchmark results", "", f"Embedding model: `{name}`  ",
        f"Data: XQuAD-IN test, {queries} questions per language, 240 passages per language.  ",
        f"Summary languages: {', '.join(held)}", "", "MRR@10 (share of questions with the right "
        "passage first in brackets). Higher is better.", "",
        "| Task | " + " | ".join(methods) + " | gain over dense, 95% interval |",
        "|---|" + "---|" * (len(methods) + 1),
    ]  # fmt: skip
    data: dict[str, Any] = {"model": name, "queries": queries, "languages": languages, "summary": {}}
    failed = False
    for task in TASKS:
        rows = {m: [r for x in held for r in ranks.get((task, x, m), [])] for m in methods}
        if not rows[methods[0]]:
            continue
        mrr = {m: float(np.mean([_reciprocal(r) for r in rows[m]])) for m in methods}
        top = {m: float(np.mean([r == 1 for r in rows[m]])) for m in methods}
        entry: dict[str, Any] = {"mrr": mrr, "top1": top}
        note = "n/a"
        if embedder:
            ours, dense = (np.array([_reciprocal(r) for r in rows[m]]) for m in ("indicrecall", "dense"))
            diff = ours - dense
            low, high = _interval(diff, queries, rng)
            entry["gain"] = {"mean": float(diff.mean()), "low": low, "high": high}
            note = f"{diff.mean():+.3f} ({low:+.3f} to {high:+.3f})"
            failed |= float(diff.mean()) < -0.01
        data["summary"][task] = entry
        cells = " | ".join(f"{mrr[m]:.3f} ({top[m]:.0%})" for m in methods)
        lines.append(f"| {task} | {cells} | {note} |")
    lines += ["", "## By language (MRR@10)", "",
              "| Task | Language | " + " | ".join(methods) + " |",
              "|---|---|" + "---|" * len(methods)]  # fmt: skip
    data["by_language"] = {}
    for task in TASKS:
        for language in languages:
            if (task, language, methods[0]) in ranks:
                cell = {m: float(np.mean([_reciprocal(r) for r in ranks[task, language, m]]))
                        for m in methods}  # fmt: skip
                data["by_language"][f"{task}/{language}"] = cell
                lines.append(f"| {task} | {language}{' (tuned)' if language in TUNED_ON else ''} | "
                             + " | ".join(f"{cell[m]:.3f}" for m in methods) + " |")  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.md").write_text("\n".join(lines) + "\n", "utf-8")
    (out / "benchmark.json").write_text(json.dumps(data, indent=2), "utf-8")
    print("\n" + "\n".join(lines[: lines.index("## By language (MRR@10)") - 1]))
    print(f"\nSaved to {out}")
    if failed:
        print("FAIL: fusion is more than 0.01 worse than the model alone on at least one task")
    return int(failed)
