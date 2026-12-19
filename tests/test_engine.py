import threading

import numpy as np
import pytest

from indicrecall.embed import EmbeddingUnavailable
from indicrecall.engine import Document, Engine, IndexMismatch, fuse
from indicrecall.lexical import LexicalResult

DOCS = [
    Document("en", "Apply for the scholarship before September.", "Students", {"lang": "en"}),
    Document("bn", "নতুন জলের সংযোগ দশ দিনে দেওয়া হয়।", "", {"lang": "bn"}),
    Document("hi", "दूध की कीमत बढ़ गई है।", "", {"lang": "hi"}),
    Document("c17", "Circular EX/AGRI/2026/017 covers wheat seed.", "", {"lang": "en"}),
    Document("c71", "Circular EX/AGRI/2026/071 covers mustard seed.", "", {"lang": "en"}),
    Document("x", "The office is closed on public holidays.", "", {"lang": "en"}),
]


@pytest.fixture
def engine(embedder):
    eng = Engine(embedder=embedder)
    eng.add(DOCS)
    yield eng
    eng.close()


@pytest.fixture(autouse=True)
def close_all(monkeypatch):
    """Close every engine a test opens, so Windows can delete the temporary files."""
    made = []
    original = Engine.__init__

    def tracked(self, *args, **kwargs):
        original(self, *args, **kwargs)
        made.append(self)

    monkeypatch.setattr(Engine, "__init__", tracked)
    yield
    for eng in made:
        eng.close()


def first(result):
    return result.hits[0].doc_id


def test_each_kind_of_query(engine):
    assert first(engine.search("छात्रवृत्ति")) == "en"  # meaning across languages
    assert first(engine.search("doodh ki kimat")) == "hi"  # romanised
    assert first(engine.search("EX/AGRI/2026/071")) == "c71"  # near-identical number
    assert engine.search("doodh").mode == "hybrid"


def test_citation_offsets_are_exact(embedder):
    eng = Engine(embedder=embedder, max_bytes=200)
    text = "पहला वाक्य है। " * 30 + "अंतिम छात्रवृत्ति वाक्य।"
    eng.add([Document("d", text, "शीर्षक")])
    for hit in eng.search("अंतिम छात्रवृत्ति", 10, max_per_doc=10).hits:
        assert text[hit.start : hit.end] == hit.text


def test_outage_during_search_falls_back_and_recovers(engine, server, embedder):
    server.down = True
    res = engine.search("doodh ki kimat")
    assert (first(res), res.mode, res.degraded) == ("hi", "lexical", True)
    assert res.reason
    with pytest.raises(EmbeddingUnavailable):
        engine.search("fresh query", mode="dense")
    server.down = False
    embedder._open_until = 0
    assert not engine.search("doodh ki kimat").degraded


def test_outage_during_indexing_then_backfill(embedder, server):
    server.down = True
    eng = Engine(embedder=embedder)
    res = eng.add(DOCS)
    assert res.without_vectors == res.chunks == 6
    assert first(eng.search("wheat seed")) == "c17"
    with pytest.raises(EmbeddingUnavailable):
        eng.backfill()
    server.down = False
    embedder._open_until = 0
    assert eng.backfill(batch=4) == 6
    assert eng.backfill() == 0
    assert first(eng.search("छात्रवृत्ति")) == "en"


def test_some_passages_without_vectors(engine, server, embedder):
    server.down = True
    engine.add([Document("new", "Pension is paid on the fifth.")])
    server.down = False
    embedder._open_until = 0
    assert first(engine.search("pension paid")) == "new"
    assert engine.search("pension paid").hits[0].similarity is None
    assert "new" not in [h.doc_id for h in engine.search("pension paid", 10, mode="dense").hits]


def test_survives_restart(tmp_path, embedder):
    path = tmp_path / "deep" / "x.db"
    eng = Engine(path, embedder)
    eng.add(DOCS)
    before = eng.search("छात्रवृत्ति").hits
    eng.close()
    again = Engine(path, embedder)
    assert again.search("छात्रवृत्ति").hits == before
    assert again.add(DOCS).unchanged == 6
    again.close()


def test_vectors_of_different_models_are_never_mixed(tmp_path, embedder):
    path = tmp_path / "x.db"
    eng = Engine(path, embedder)
    eng.add(DOCS)
    eng.close()
    embedder.fingerprint = "other"
    with pytest.raises(IndexMismatch, match="reindex"):
        Engine(path, embedder)
    Engine.drop_vectors(path)
    eng = Engine(path, embedder)
    assert eng.backfill() == 6
    eng.close()


def test_update_and_delete(engine):
    engine.add([Document("en", "Now about bicycles.")])
    assert engine.stats()["documents"] == 6
    assert not engine.search("scholarship September", mode="lexical").hits
    assert first(engine.search("bicycles")) == "en"
    assert engine.delete("en")
    assert not engine.delete("en")
    assert "en" not in [h.doc_id for h in engine.search("bicycles", 20).hits]


def test_compaction_keeps_results(embedder):
    eng = Engine()
    eng.add(Document(f"d{i}", f"item number{i} text") for i in range(2200))
    for i in range(1300):
        eng.delete(f"d{i}")
    assert len(eng._rows) < 2200
    assert first(eng.search("number2100")) == "d2100"
    assert eng.stats()["passages"] == 900


def test_duplicate_ids_in_one_call_keep_the_last(engine):
    engine.add([Document("dup", "old words"), Document("dup", "new words")])
    assert engine.get("dup").text == "new words"


def test_filters_and_limits(engine):
    res = engine.search("seed", 10, filters={"lang": "en"})
    assert {h.metadata["lang"] for h in res.hits} == {"en"}
    assert not engine.search("seed", filters={"lang": "zz"}).hits
    assert len(engine.search("seed", 2).hits) == 2


def test_one_document_cannot_fill_the_results():
    eng = Engine(max_bytes=100)
    eng.add([Document("long", "wheat seed price today here now ok. " * 50), Document("b", "wheat seed")])
    assert [h.doc_id for h in eng.search("wheat seed", 10).hits].count("long") == 2


@pytest.mark.parametrize("query", ["", "  ", "\n"])
def test_empty_query(engine, query):
    with pytest.raises(ValueError):
        engine.search(query)


@pytest.mark.parametrize(
    "query", ["?!", "🙂", "'; DROP TABLE docs;--", "\ud800x", "\x00", "क" * 2000, "中文"]
)
def test_odd_queries(engine, query):
    engine.search(query)
    assert engine.stats()["documents"] == 6


def test_empty_index(embedder):
    res = Engine(embedder=embedder).search("anything")
    assert not res.hits
    assert not res.degraded


@pytest.mark.parametrize("doc", [Document("", "x"), Document("a", " \n")])
def test_invalid_documents_change_nothing(engine, doc):
    with pytest.raises(ValueError):
        engine.add([Document("good", "text"), doc])
    assert engine.get("good") is None


def test_long_title_still_fits(embedder, server):
    eng = Engine(embedder=embedder)
    eng.add([Document("a", "क" * 5000, "ख" * 900)])
    assert all(len(t.encode()) <= 1800 for r in server.requests for t in r["input"])


def test_concurrent_use(embedder):
    eng = Engine(embedder=embedder)
    errors = []

    def work(n):
        try:
            for i in range(20):
                eng.add([Document(f"{n % 3}-{i}", f"water text {n} {i}")])
                eng.search("water")
                if i % 5 == 0:
                    eng.delete(f"{n % 3}-{i}")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert eng.stats()["passages"] == eng.stats()["documents"]
    assert eng.stats()["passages_without_vectors"] == 0


def lexical(scores, sound=0.0):
    scores = np.asarray(scores, dtype=float)
    return LexicalResult(scores, np.zeros_like(scores), sound)


def test_fusion_leaves_the_model_alone_without_word_overlap():
    sim = np.array([0.1, 0.9, 0.5])
    assert np.argsort(-fuse(sim, lexical([0, 0, 0]))).tolist() == [1, 2, 0]


def test_fusion_with_one_or_identical_rows():
    assert np.isfinite(fuse(np.array([0.5]), lexical([0.2]))).all()
    assert np.isfinite(fuse(np.full(4, 0.5), lexical([0, 0, 0, 0], 1.0))).all()


def test_reference_number_wins_among_lookalikes(embedder):
    eng = Engine(embedder=embedder)
    ids = [f"EX/EDU/2026/{i:03d}" for i in range(300)]
    eng.add(Document(i, f"Circular {i} revises the water scholarship.") for i in ids)
    for i in ids[::17]:
        assert first(eng.search(f"scholarship circular {i} ke baare mein batao", 1)) == i


def test_a_number_on_every_page_is_not_a_reference():
    eng = Engine()
    eng.add(Document(f"d{i}", f"helpline 1800123 topic{i}") for i in range(50))
    assert first(eng.search("1800123 topic31")) == "d31"
