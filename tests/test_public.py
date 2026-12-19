"""Public, search-only mode."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from indicrecall.api import RateLimiter, Settings, create_app
from indicrecall.cli import main, read_documents
from indicrecall.engine import Document, Engine

DEPLOY = Path(__file__).parent.parent / "deploy" / "bharatai"


def filled(embedder=None):
    engine = Engine(embedder=embedder)
    engine.add(
        [
            Document("s/en", "Scholarship for students", "", {"scheme": "s", "url": "https://x.in"}),
            Document("s/hi", "विद्यार्थी के लिए छात्रवृत्ति scholarship", "", {"scheme": "s"}),
            Document("w/en", "Water connection", "", {"scheme": "w"}),
        ]
    )
    return engine


def site(embedder=None, **options):
    return TestClient(create_app(lambda: filled(embedder), settings=Settings(public=True, **options)))


def search(client, query="scholarship", **headers):
    return client.post("/v1/search", json={"query": query}, headers=headers)


def test_visitors_can_search_and_nothing_else():
    with site() as c:
        assert search(c).json()["hits"]
        assert c.get("/v1/stats").status_code == 200
        assert c.post("/v1/documents", json={"documents": [{"id": "x", "text": "x"}]}).status_code == 403
        assert c.delete("/v1/documents/s/en").status_code == 403
        assert c.get("/v1/documents/s/en").status_code == 403
        assert c.post("/v1/backfill").status_code == 403
        assert c.get("/docs").status_code == c.get("/openapi.json").status_code == 404
        assert c.get("/v1/stats").json()["documents"] == 3


def test_owner_key_still_works():
    with site(key="k") as c:
        new = {"documents": [{"id": "x", "text": "zebra"}]}
        assert c.post("/v1/documents", json=new).status_code == 401
        assert (
            c.post("/v1/documents", json=new, headers={"Authorization": "Bearer k"}).status_code == 200
        )
        assert search(c, "zebra").json()["hits"]


def test_rate_limit_applies_to_visitors_not_the_owner():
    with site(key="k", rate=4) as c:
        codes = [search(c).status_code for _ in range(4)]
        assert codes == [200, 200, 429, 429]
        assert int(search(c).headers["Retry-After"]) >= 1
        assert all(search(c, Authorization="Bearer k").status_code == 200 for _ in range(10))


def test_faking_the_forwarded_address_does_not_help():
    with site(rate=2) as c:  # no proxy configured: the header is ignored
        assert [search(c, **{"X-Forwarded-For": f"9.9.9.{i}"}).status_code for i in range(3)][1:] == [
            429,
            429,
        ]
    with site(rate=2, proxies=1) as c:  # the proxy appended the real address at the end
        codes = [search(c, **{"X-Forwarded-For": f"9.9.9.{i}, 5.5.5.5"}).status_code for i in range(3)]
        assert codes == [200, 429, 429]
        assert search(c, **{"X-Forwarded-For": "6.6.6.6"}).status_code == 200


def test_one_ipv6_network_is_one_visitor():
    with site(rate=2, proxies=1) as c:
        codes = [search(c, **{"X-Forwarded-For": f"2001:db8::{i}"}).status_code for i in range(1, 4)]
        assert codes == [200, 429, 429]


def test_limiter_memory_is_bounded_and_refills(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("indicrecall.api.time.monotonic", lambda: clock[0])
    limit = RateLimiter(60, capacity=100)
    for i in range(1000):
        limit.wait(str(i))
    assert len(limit._buckets) == 100
    while limit.wait("a") == 0:
        pass
    clock[0] += 1.01
    assert limit.wait("a") == 0


def test_errors_do_not_leak_details(server, embedder):
    with site(embedder) as c:
        server.down = True
        res = search(c, "scholarship please").json()
        assert res["degraded"]
        assert "ConnectError" not in json.dumps(res)
        res = c.post("/v1/search", json={"query": "fresh words", "mode": "dense"})
        assert res.status_code == 503
        assert "ConnectError" not in res.text


def test_one_result_per_scheme():
    with site(group_by="scheme") as c:
        assert [h["metadata"]["scheme"] for h in search(c).json()["hits"]] == ["s"]


def test_limits_on_visitor_input():
    with site() as c:
        assert search(c, "x" * 301).status_code == 422
        assert c.post("/v1/search", content=b"x" * 70_000).status_code == 413


def test_security_headers_and_hosts():
    with site(hosts=["search.example"], origins=["https://main.example"]) as c:
        page = c.get("/")
        assert "script-src 'self'" in page.headers["Content-Security-Policy"]
        assert "<script>" not in page.text
        assert "style=" not in page.text
        assert c.get("/static/app.js").status_code == 200
        assert c.get("/health", headers={"Host": "search.example"}).status_code == 200
        assert c.get("/health", headers={"Host": "evil.example"}).status_code == 400
        ask = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
        allowed = c.options("/v1/search", headers={"Origin": "https://main.example", **ask})
        assert allowed.headers["access-control-allow-origin"] == "https://main.example"
        refused = c.options("/v1/search", headers={"Origin": "https://evil.example", **ask})
        assert "access-control-allow-origin" not in refused.headers


def test_similarity_floor(embedder):
    engine = filled(embedder)
    assert not engine.search("pizza", min_similarity=0.5).hits
    assert engine.search("पानी", min_similarity=0.5).hits[0].doc_id == "w/en"  # meaning only
    assert engine.search("pizza").hits
    engine.close()


def test_settings(tmp_path):
    (tmp_path / "s.json").write_text('{"title": "T"}', "utf-8")
    got = Settings.from_env(
        {
            "INDICRECALL_PUBLIC": "1", "INDICRECALL_HOSTS": "a.in, b.in", "INDICRECALL_RATE": "5",
            "INDICRECALL_MIN_SIMILARITY": "0.8", "INDICRECALL_SITE": str(tmp_path / "s.json"),
        }
    )  # fmt: skip
    assert (got.public, got.hosts, got.rate, got.min_similarity) == (True, ["a.in", "b.in"], 5, 0.8)
    assert got.site["title"] == "T"
    for bad in ({"INDICRECALL_RATE": "0"}, {"INDICRECALL_PROXIES": "x"}):
        with pytest.raises(ValueError):
            Settings.from_env(bad)


def test_sync_removes_what_is_gone(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INDICRECALL_EMBEDDER", "none")
    folder = tmp_path / "d"
    folder.mkdir()
    (folder / "a.txt").write_text("alpha")
    (folder / "b.txt").write_text("beta")
    assert main(["add", "d", "--sync"]) == 0
    (folder / "b.txt").unlink()
    assert main(["add", "d", "--sync"]) == 0
    assert '"deleted": 1' in capsys.readouterr().out
    (folder / "a.txt").unlink()
    assert main(["add", "d", "--sync"]) == 1  # an empty source must not wipe the index


def test_shipped_schemes_are_sound():
    docs = list(read_documents(DEPLOY / "schemes.jsonl"))
    assert len({d.metadata["scheme"] for d in docs}) == 10
    assert not [d.id for d in docs if d.metadata["scheme"] == "stand-up"]
    assert all(d.metadata["url"].startswith("https://") for d in docs)
    assert json.loads((DEPLOY / "site.json").read_text("utf-8"))["examples"]


def test_shipped_queries_work_without_a_model():
    engine = Engine()
    engine.add(read_documents(DEPLOY / "schemes.jsonl"))
    rows = [json.loads(x) for x in (DEPLOY / "queries.jsonl").read_text("utf-8").splitlines()]
    rows = [r for r in rows if r["scheme"]]
    right = sum(
        any(
            h.metadata["scheme"] == r["scheme"] for h in engine.search(r["q"], 3, group_by="scheme").hits
        )
        for r in rows
    )
    assert right >= 0.9 * len(rows)
    engine.close()
