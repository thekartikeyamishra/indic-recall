"""A fake embedding server that follows the contract on the Param 2 Embedding model card."""

import json

import httpx
import numpy as np
import pytest

from indicrecall.embed import HttpEmbedder

# Words grouped by meaning, so the fake model "understands" across languages.
CONCEPTS = [
    {"scholarship", "छात्रवृत्ति", "உதவித்தொகை"},
    {"water", "पानी", "जल", "জল", "জলের"},
    {"crop", "फसल", "பயிர்"},
    {"holiday", "holidays", "छुट्टी"},
    {"किसान", "kisan", "farmer", "योजना", "yojana", "eligibility"},
]


def vector(text: str, dim: int = 256) -> np.ndarray:
    rng = np.random.default_rng(abs(hash(text)) % 2**32)
    out = rng.normal(0, 0.02, dim)
    for word in text.lower().replace(".", " ").split():
        for i, group in enumerate(CONCEPTS):
            if word in group:
                out[i] += 1
    return out


class FakeServer:
    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.script: list = []  # replies to send instead of vectors
        self.down = False
        self.ignores_instruction = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("refused")
        body = json.loads(request.content)
        self.requests.append(body)
        if self.script:
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
            return step
        seed = "" if self.ignores_instruction else body.get("instruction", "")
        rows = []
        for i, text in enumerate(body["input"]):
            vec = vector(text, body.get("dimensions", 2048))
            if seed:
                vec[-1] += 0.3
            rows.append({"index": i, "embedding": vec.tolist()})
        return httpx.Response(200, json={"data": rows[::-1]})  # order is deliberately reversed


@pytest.fixture
def server():
    return FakeServer()


@pytest.fixture
def embedder(server, monkeypatch):
    monkeypatch.setattr("indicrecall.embed.time.sleep", lambda _: None)
    return HttpEmbedder("http://model", dimensions=256, transport=httpx.MockTransport(server))
