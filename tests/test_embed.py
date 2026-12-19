import httpx
import numpy as np
import pytest

from indicrecall.embed import (
    QUERY_INSTRUCTION,
    EmbeddingError,
    EmbeddingUnavailable,
    HttpEmbedder,
    diagnose,
    from_env,
)  # fmt: skip


def ok(rows):
    return httpx.Response(200, json={"data": rows})


def test_only_queries_carry_the_instruction(embedder, server):
    embedder.documents(["a", "b"])
    embedder.query("a")
    assert "instruction" not in server.requests[0]
    assert server.requests[1]["instruction"] == QUERY_INSTRUCTION


def test_results_follow_index_not_arrival_order(embedder):
    together = embedder.documents(["water", "crop"])
    assert np.allclose(together[0], embedder.documents(["water"])[0], atol=1e-5)
    assert np.allclose(np.linalg.norm(together, axis=1), 1)


@pytest.mark.parametrize(
    "fault",
    [httpx.Response(503), httpx.Response(429), httpx.ReadTimeout("slow"), httpx.ConnectError("x")],
)
def test_temporary_faults_are_retried(embedder, server, fault):
    server.script = [fault, fault]
    assert embedder.documents(["a"]).shape == (1, 256)


def test_permanent_faults_are_not_retried(embedder, server):
    server.script = [httpx.Response(401, text="bad key")]
    with pytest.raises(EmbeddingError, match="401"):
        embedder.documents(["a"])
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(200, text="<html>"),
        httpx.Response(200, json=[]),
        httpx.Response(200, json={"data": None}),
        ok([]),
        ok([{"index": 5, "embedding": [1.0] * 256}]),
        ok([{"index": 0, "embedding": [0.0] * 256}]),
        ok([{"index": 0, "embedding": [1.0] * 100}]),
        ok([{"index": 0, "embedding": ["x"] * 256}]),
        ok([{"index": 0, "embedding": [1.0] * 256}] * 2),
        httpx.Response(200, text='{"data":[{"index":0,"embedding":[NaN]}]}'),
    ],
)
def test_bad_replies_are_refused(embedder, server, reply):
    server.script = [reply]
    with pytest.raises(EmbeddingError):
        embedder.documents(["a"])


def test_breaker_stops_calling_a_dead_server(server, monkeypatch):
    monkeypatch.setattr("indicrecall.embed.time.sleep", lambda _: None)
    emb = HttpEmbedder("http://m", transport=httpx.MockTransport(server), breaker_seconds=30)
    server.script = [httpx.Response(503)] * 100
    for _ in range(3):
        with pytest.raises(EmbeddingUnavailable):
            emb.query("a")
    calls = len(server.requests)
    with pytest.raises(EmbeddingUnavailable, match="recently"):
        emb.query("a")
    assert len(server.requests) == calls
    emb._open_until = 0
    server.script = []
    assert emb.query("a").shape == (2048,)


def test_doctor_passes_a_healthy_server(embedder):
    assert all(passed for passed, _ in diagnose(embedder))


def test_doctor_catches_an_ignored_instruction(embedder, server):
    server.ignores_instruction = True
    assert [m for passed, m in diagnose(embedder) if not passed and "IGNORED" in m]


def test_doctor_reports_a_dead_server(embedder, server):
    server.down = True
    assert diagnose(embedder)[0][0] is False


@pytest.mark.parametrize(
    "env",
    [
        {"INDICRECALL_EMBEDDER": "magic"},
        {"INDICRECALL_EMBEDDER": "http"},
        {"INDICRECALL_EMBEDDER": "http", "INDICRECALL_URL": "localhost:8000"},
        {"INDICRECALL_DIMENSIONS": "300"},
        {"INDICRECALL_DIMENSIONS": "many"},
    ],
)
def test_bad_settings(env):
    with pytest.raises(EmbeddingError):
        from_env(env)


def test_settings():
    assert from_env({}) is None
    emb = from_env({"INDICRECALL_EMBEDDER": "http", "INDICRECALL_URL": "http://x/v1/"})
    assert emb._url == "http://x/v1/embeddings"
