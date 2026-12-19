"""Embedding back ends.

Queries and documents go through different methods on purpose: Param 2 Embedding expects an
instruction on queries and none on documents, and mixing them up fails silently.
"""

from __future__ import annotations

import math
import os
import random
import threading
import time
from collections.abc import Sequence
from typing import Any, Protocol

import httpx
import numpy as np

QUERY_INSTRUCTION = "Retrieve text based on user query."
MODEL_ID = "bharatgenai/Param2-Embedding-1.4B"
DIMENSIONS = (2048, 1024, 512, 256)


class EmbeddingUnavailable(RuntimeError):
    """Temporary: the server is down, overloaded or too slow. Search continues without it."""


class EmbeddingError(RuntimeError):
    """Permanent: wrong URL, key, model or response. Retrying will not help."""


class Embedder(Protocol):
    fingerprint: str  # changes whenever old and new vectors are not comparable

    def documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def query(self, text: str) -> np.ndarray: ...


def unit(vectors: Any) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or not arr.size:
        raise EmbeddingError("embedding response is not a list of vectors")
    if not np.isfinite(arr).all():
        raise EmbeddingError("embedding response contains NaN or infinity")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if (norms < 1e-8).any():
        raise EmbeddingError("embedding response contains an all-zero vector")
    out: np.ndarray = arr / norms
    return out


class HttpEmbedder:
    """Client for a ``param2-embedding-serve`` (vLLM) endpoint."""

    def __init__(
        self,
        url: str,
        *,
        model: str = MODEL_ID,
        dimensions: int | None = None,
        api_key: str | None = None,
        batch_size: int = 32,
        query_timeout: float = 5.0,
        document_timeout: float = 60.0,
        retries: int = 3,
        breaker_after: int = 3,
        breaker_seconds: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        base = url.rstrip("/")
        self._url = (base if base.endswith("/v1") else base + "/v1") + "/embeddings"
        self._model = model
        self._dimensions = dimensions
        self._batch = batch_size
        self._query_timeout = query_timeout
        self._document_timeout = document_timeout
        self._retries = retries
        self._breaker_after = breaker_after
        self._breaker_seconds = breaker_seconds
        self._failures = 0
        self._open_until = 0.0
        self._lock = threading.Lock()
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(headers=headers, transport=transport)
        self.fingerprint = f"{model}|{dimensions or 'full'}"

    def close(self) -> None:
        self._client.close()

    def documents(self, texts: Sequence[str]) -> np.ndarray:
        rows = [
            self.raw(texts[i : i + self._batch], None, self._document_timeout, self._retries)
            for i in range(0, len(texts), self._batch)
        ]
        return np.concatenate(rows)

    def query(self, text: str) -> np.ndarray:
        # A person is waiting: one quick retry, then fall back to keyword search.
        vec: np.ndarray = self.raw([text], QUERY_INSTRUCTION, self._query_timeout, 1)[0]
        return vec

    def raw(
        self, texts: Sequence[str], instruction: str | None, timeout: float, retries: int
    ) -> np.ndarray:
        with self._lock:
            if time.monotonic() < self._open_until:
                raise EmbeddingUnavailable("embedding server failed recently; waiting to retry")
        body: dict[str, Any] = {"model": self._model, "input": list(texts)}
        if instruction:
            body["instruction"] = instruction
        if self._dimensions:
            body["dimensions"] = self._dimensions
        problem = ""
        for attempt in range(retries + 1):
            if attempt:
                time.sleep(min(8.0, 0.25 * 2**attempt) * random.uniform(0.5, 1.0))
            try:
                reply = self._client.post(self._url, json=body, timeout=timeout)
            except httpx.HTTPError as exc:
                problem = f"{type(exc).__name__} contacting the embedding server"
                continue
            if reply.status_code == 429 or reply.status_code >= 500:
                problem = f"embedding server returned HTTP {reply.status_code}"
                continue
            if reply.status_code != 200:
                raise EmbeddingError(
                    f"embedding server returned HTTP {reply.status_code}: {reply.text[:200]}"
                )
            vectors = self._parse(reply, len(texts))
            with self._lock:
                self._failures = 0
            return vectors
        with self._lock:
            self._failures += 1
            if self._failures >= self._breaker_after:
                self._open_until = time.monotonic() + self._breaker_seconds
                self._failures = 0
        raise EmbeddingUnavailable(problem)

    def _parse(self, reply: httpx.Response, expected: int) -> np.ndarray:
        try:
            data = reply.json()["data"]
            # The API identifies vectors by "index"; their order in the list is not promised.
            by_index = {int(item["index"]): item["embedding"] for item in data}
            rows = [by_index[i] for i in range(expected)]
            vectors = unit(rows)
        except (KeyError, TypeError, ValueError) as exc:
            raise EmbeddingError(f"unexpected embedding response: {exc!r}") from exc
        if len(data) != expected:
            raise EmbeddingError(f"asked for {expected} vectors, received {len(data)}")
        if self._dimensions and vectors.shape[1] != self._dimensions:
            raise EmbeddingError(f"asked for {self._dimensions} dimensions, received {vectors.shape[1]}")
        return vectors


class LocalEmbedder:
    """Runs the model in this process with Transformers, as its model card describes."""

    def __init__(self, *, model: str = MODEL_ID, dimensions: int | None = None, batch_size: int = 8):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise EmbeddingError('run: pip install -e ".[local]"') from exc
        cuda = torch.cuda.is_available()
        # Older GPUs (T4) have no native bfloat16. The model was not published in float16.
        dtype = torch.bfloat16 if not cuda or torch.cuda.is_bf16_supported() else torch.float32
        self._tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        net = AutoModel.from_pretrained(model, trust_remote_code=True, dtype=dtype)
        self._net = (net.to("cuda") if cuda else net).eval()
        self._torch = torch
        self._options = {"dimensions": dimensions} if dimensions else {}
        self._batch = batch_size
        self._lock = threading.Lock()
        self.fingerprint = f"{model}|{dimensions or 'full'}"

    def _encode(self, texts: Sequence[str], **options: Any) -> np.ndarray:
        rows = []
        with self._lock, self._torch.inference_mode():
            for i in range(0, len(texts), self._batch):
                out = self._net.encode(
                    list(texts[i : i + self._batch]), self._tok, **options, **self._options
                )
                rows.append(out.float().cpu().numpy() if hasattr(out, "cpu") else np.asarray(out))
        return unit(np.concatenate(rows))

    def documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts)

    def query(self, text: str) -> np.ndarray:
        vec: np.ndarray = self._encode([text], instruction=QUERY_INSTRUCTION)[0]
        return vec


class OnnxE5Embedder:
    """multilingual-e5-small on CPU. A stand-in for machines that cannot run Param 2."""

    MAX_TOKENS = 512

    def __init__(self, folder: str, batch_size: int = 16) -> None:
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise EmbeddingError('run: pip install -e ".[e5]"') from exc
        model = next(
            (p for n in ("model_quantized.onnx", "model.onnx")
             if os.path.exists(p := os.path.join(folder, n))), None,
        )  # fmt: skip
        if not model:
            raise EmbeddingError(f"no ONNX model in {folder}; run: python scripts/get_e5.py")
        self._session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._session.get_inputs()}
        self._tok = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        self._tok.enable_truncation(self.MAX_TOKENS)
        self._batch = batch_size
        self.fingerprint = f"multilingual-e5-small-onnx|{os.path.basename(model)}"

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: np.ndarray | None = None
        for b in range(0, len(order), self._batch):
            idx = order[b : b + self._batch]
            encoded = [self._tok.encode(texts[i]) for i in idx]
            width = max(len(e.ids) for e in encoded)
            ids = np.ones((len(idx), width), dtype=np.int64)
            mask = np.zeros((len(idx), width), dtype=np.int64)
            for r, e in enumerate(encoded):
                ids[r, : len(e.ids)] = e.ids
                mask[r, : len(e.ids)] = 1
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self._session.run(None, feed)[0]
            pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            if out is None:
                out = np.zeros((len(texts), pooled.shape[1]), dtype=np.float32)
            out[idx] = pooled
        assert out is not None
        return unit(out)

    def documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(["passage: " + t for t in texts])

    def query(self, text: str) -> np.ndarray:
        vec: np.ndarray = self._encode(["query: " + text])[0]
        return vec


def from_env(env: dict[str, str] | None = None) -> Embedder | None:
    """Build the back end named by INDICRECALL_EMBEDDER. ``none`` means keyword search only."""
    e = dict(os.environ) if env is None else env
    kind = e.get("INDICRECALL_EMBEDDER", "none").strip().lower()
    model = e.get("INDICRECALL_MODEL") or MODEL_ID
    raw_dim = (e.get("INDICRECALL_DIMENSIONS") or "").strip()
    try:
        dim = int(raw_dim) if raw_dim else None
    except ValueError:
        dim = -1
    if dim is not None and dim not in DIMENSIONS:
        raise EmbeddingError(f"INDICRECALL_DIMENSIONS must be one of {DIMENSIONS}")
    if kind == "none":
        return None
    if kind == "http":
        url = e.get("INDICRECALL_URL", "")
        if not url.startswith(("http://", "https://")):
            raise EmbeddingError("INDICRECALL_URL must be set, e.g. http://localhost:8000")
        return HttpEmbedder(url, model=model, dimensions=dim, api_key=e.get("INDICRECALL_API_KEY"))
    if kind == "local":
        return LocalEmbedder(model=model, dimensions=dim)
    if kind == "e5":
        return OnnxE5Embedder(e.get("INDICRECALL_E5_DIR") or "models/e5-small")
    raise EmbeddingError(f"INDICRECALL_EMBEDDER must be none, http, local or e5, not {kind!r}")


def diagnose(embedder: Embedder) -> list[tuple[bool, str]]:
    """Find set-up mistakes that would lower quality without raising any error."""
    checks: list[tuple[bool, str]] = []
    a = "किसान सम्मान योजना के लिए पात्रता क्या है?"
    b = "The office is closed on public holidays."
    try:
        start = time.perf_counter()
        both = embedder.documents([a, b])
        took = (time.perf_counter() - start) * 1000
    except (EmbeddingError, EmbeddingUnavailable) as exc:
        return [(False, f"cannot embed text: {exc}")]
    checks.append((True, f"embeds text: {both.shape[1]} dimensions, {took:.0f} ms for 2 texts"))
    alone = embedder.documents([b])[0]
    same = float(both[1] @ alone) > 0.99
    good, bad = "batched and single results agree", "a text gets a different vector inside a batch"
    checks.append((same, good if same else bad))
    differs = float(both[0] @ embedder.query(a)) < 0.9999
    good = "query instruction is applied"
    bad = (
        "the query instruction is IGNORED by this server, so queries are embedded as documents. "
        "Serve with the param2-embedding-serve entrypoint, not plain vLLM"
    )
    checks.append((differs, good if differs else bad))
    try:
        embedder.documents(["क" * 600])
        checks.append((True, "accepts the longest passage the chunker can produce"))
    except (EmbeddingError, EmbeddingUnavailable) as exc:
        checks.append((False, f"rejects a maximum-length passage: {exc}"))
    related = float(embedder.query("kisan yojana eligibility") @ both[0])
    unrelated = float(embedder.query("kisan yojana eligibility") @ both[1])
    ok = math.isfinite(related) and related > unrelated
    checks.append((ok, f"related text scores higher ({related:.2f} vs {unrelated:.2f})"))
    return checks
