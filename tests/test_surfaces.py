"""HTTP API, command line, MCP server and benchmark."""

import asyncio
import json
import logging
import random

import pytest
from fastapi.testclient import TestClient

from indicrecall import bench
from indicrecall.api import Settings, create_app
from indicrecall.cli import load_dotenv, main, read_documents
from indicrecall.engine import Document, Engine
from indicrecall.mcp_server import build

DOC = {"id": "a/1", "text": "किसान योजना", "title": "T"}


@pytest.fixture
def client():
    with TestClient(create_app(Engine, settings=Settings())) as c:
        yield c


def test_round_trip(client):
    assert client.post("/v1/documents", json={"documents": [DOC]}).json()["added"] == 1
    hit = client.post("/v1/search", json={"query": "kisan yojana"}).json()["hits"][0]
    assert hit["doc_id"] == "a/1"
    assert client.get("/v1/documents/a/1").json()["text"] == DOC["text"]
    assert client.delete("/v1/documents/a/1").status_code == 200
    assert client.delete("/v1/documents/a/1").status_code == 404
    assert client.get("/v1/stats").json()["documents"] == 0
    assert "Indic Recall" in client.get("/").text


@pytest.mark.parametrize(
    "path,body",
    [
        ("/v1/search", {"query": " "}), ("/v1/search", {"query": "x", "k": 0}),
        ("/v1/search", {"query": "x" * 2001}), ("/v1/search", {"query": "x", "mode": "magic"}),
        ("/v1/documents", {"documents": []}),
        ("/v1/documents", {"documents": [{"id": " ", "text": "x"}]}),
        ("/v1/documents", {"documents": [{"id": "a", "text": " "}]}),
    ],
)  # fmt: skip
def test_invalid_requests(client, path, body):
    assert client.post(path, json=body).status_code == 422


def test_dense_mode_without_a_model(client):
    assert client.post("/v1/search", json={"query": "x", "mode": "dense"}).status_code == 503


def test_body_limit(client):
    assert client.post("/v1/documents", content=b"x" * (17 * 1024 * 1024)).status_code == 413
    chunks = (b"x" * 1024 * 1024 for _ in range(17))
    assert client.post("/v1/documents", content=chunks).status_code == 413


def test_unknown_host_is_refused_without_a_key(client):
    assert client.get("/v1/stats", headers={"Host": "evil.example"}).status_code == 400


def test_key():
    with TestClient(create_app(Engine, settings=Settings(key="s3cret"))) as c:
        assert c.get("/v1/stats").status_code == 401
        assert c.get("/v1/stats", headers={"Authorization": "Bearer é".encode()}).status_code == 401
        assert c.get("/v1/stats", headers={"Authorization": "Bearer s3cret"}).status_code == 200
        assert c.get("/health").status_code == 200


def test_mcp_tools():
    engine = Engine()
    engine.add([Document("a", "किसान योजना " * 50)])
    server = build(engine)

    async def go():
        assert {t.name for t in await server.list_tools()} == {"search", "get_document"}
        found = await server.call_tool("search", {"query": "kisan", "k": 999})
        assert "किसान" in str(found)
        part = await server.call_tool("get_document", {"doc_id": "a", "start": -5, "length": 10})
        assert "किसान" in str(part)

    asyncio.run(go())
    engine.close()


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("EMBEDDER", "DB", "URL", "SERVER_KEY"):
        monkeypatch.delenv(f"INDICRECALL_{name}", raising=False)
    yield tmp_path
    for handler in logging.getLogger().handlers[:]:
        if type(handler) is logging.StreamHandler:
            logging.getLogger().removeHandler(handler)


def test_windows_encodings(project):
    folder = project / "docs"
    folder.mkdir()
    (folder / "bom.txt").write_bytes("योजना".encode("utf-8-sig"))
    (folder / "wide.txt").write_bytes("किसान".encode("utf-16"))
    (folder / "blank.txt").write_text("")
    (folder / "photo.png").write_bytes(b"\x89PNG")
    assert [d.text for d in read_documents(folder)] == ["योजना", "किसान"]
    (folder / "old.txt").write_bytes(b"caf\xe9")
    with pytest.raises(ValueError, match="not UTF-8"):
        list(read_documents(folder))


def test_cli(project, capsys):
    (project / "d.jsonl").write_text(json.dumps(DOC, ensure_ascii=False), "utf-8")
    assert main(["add", "d.jsonl"]) == 0
    assert main(["search", "kisan"]) == 0
    assert "a/1" in capsys.readouterr().out
    (project / "bad.jsonl").write_text('{"id": 1}')
    assert main(["add", "bad.jsonl"]) == 1
    assert "line 1" in capsys.readouterr().err
    assert main(["add", "missing"]) == 1
    assert main(["doctor"]) == 1
    assert main(["reindex"]) == 1
    assert main(["serve", "--host", "0.0.0.0"]) == 1
    assert "SERVER_KEY" in capsys.readouterr().err


def test_cli_damaged_database(project, capsys):
    (project / "data").mkdir()
    (project / "data" / "indicrecall.db").write_bytes(b"not a database" * 100)
    assert main(["search", "x"]) == 1
    assert "error:" in capsys.readouterr().err


def test_cli_switch_model(project, embedder, monkeypatch, capsys):
    assert main(["add", "d.jsonl"]) == 1
    (project / "d.jsonl").write_text(json.dumps(DOC), "utf-8")
    assert main(["add", "d.jsonl"]) == 0
    monkeypatch.setattr("indicrecall.cli.from_env", lambda: embedder)
    monkeypatch.setattr("indicrecall.api.from_env", lambda: embedder)
    assert main(["doctor"]) == 0
    assert main(["reindex"]) == 0
    assert "embedded 1" in capsys.readouterr().out


def test_dotenv(project, monkeypatch):
    monkeypatch.setenv("IR_TEST_A", "kept")
    (project / ".env").write_text('\ufeff# note\nIR_TEST_A=x\nIR_TEST_B="two words"\n', "utf-8")
    monkeypatch.setenv("IR_TEST_B", "")
    monkeypatch.delenv("IR_TEST_B")
    load_dotenv()
    import os

    assert (os.environ["IR_TEST_A"], os.environ.pop("IR_TEST_B")) == ("kept", "two words")


def test_benchmark_report(project, embedder, monkeypatch, capsys):
    rng = random.Random(3)
    vocab = ["पानी", "फसल", "किसान", "विद्यालय", "नदी", "पर्वत", "सड़क", "बाज़ार"]
    contexts = [f"{vocab[i]} {rng.choice(vocab)} कथन {i}।" for i in range(8)]

    def load(language, _cache):
        return [{"id": str(i), "context": contexts[i] if language != "en" else f"passage {i}",
                 "question": f"{vocab[i]} {i}?"} for i in range(8)]  # fmt: skip

    monkeypatch.setattr(bench, "_load", load)
    code = bench.run(embedder, 8, ["hi", "mr"], project / "out")
    assert code in (0, 1)
    data = json.loads((project / "out" / "benchmark.json").read_text("utf-8"))
    assert set(data["summary"]) == set(bench.TASKS)
    assert data["summary"]["same"]["mrr"]["indicrecall"] > 0.9
    assert bench.run(None, 8, ["hi"], project / "out2") == 0


def test_rank_counts_ties_against_us():
    corpus = bench._Corpus(["a", "b", "c"], None, None)
    import numpy as np

    assert corpus.rank(np.zeros(3), 0) == 3
