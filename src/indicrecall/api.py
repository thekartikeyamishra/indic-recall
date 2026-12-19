"""HTTP API and demo page."""

from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import __version__
from .embed import EmbeddingError, EmbeddingUnavailable, from_env
from .engine import Document, Engine, IndexMismatch, Mode

log = logging.getLogger("indicrecall")
MAX_BODY = 16 * 1024 * 1024
LOCAL_HOSTS = ["localhost", "127.0.0.1", "[::1]", "testserver"]
STATIC = Path(__file__).parent / "static"
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
    "connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'self'; "
    "frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
}

DocId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]


class DocumentIn(BaseModel):
    id: DocId
    text: str = Field(min_length=1, max_length=2_000_000)
    title: str = Field(default="", max_length=1000)
    metadata: dict[str, str] = Field(default_factory=dict, max_length=50)


class AddRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=500)


class SearchRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    k: int = Field(default=5, ge=1, le=100)
    mode: Mode = "auto"
    filters: dict[str, str] = Field(default_factory=dict, max_length=20)
    max_per_doc: int = Field(default=2, ge=1, le=100)


class BodyLimit:
    """Reject oversized uploads while they stream in, with or without a Content-Length."""

    def __init__(self, app: Any, limit: int) -> None:
        self.app, self.limit = app, limit

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        parts, size, more = [], 0, True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            parts.append(message.get("body", b""))
            size += len(parts[-1])
            more = message.get("more_body", False)
            if size > self.limit:
                reply = JSONResponse({"detail": "request body is too large"}, 413)
                await reply(scope, receive, send)
                return
        sent = False

        async def replay() -> Any:
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": b"".join(parts), "more_body": False}

        await self.app(scope, replay, send)


def current_engine(request: Request) -> Engine:
    found: Engine = request.app.state.engine
    return found


Eng = Annotated[Engine, Depends(current_engine)]


@dataclass(frozen=True)
class Settings:
    key: str = ""
    public: bool = False  # anyone may search; changing documents needs the key, or is off
    rate: int = 30  # searches per minute for each visitor without the key
    proxies: int = 0  # how many of our own reverse proxies sit in front
    hosts: list[str] = field(default_factory=list)
    origins: list[str] = field(default_factory=list)  # other sites allowed to call the API
    group_by: str | None = None
    min_similarity: float | None = None
    site: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env

        def get(name: str, default: str = "") -> str:
            return (e.get("INDICRECALL_" + name) or default).strip()

        def items(name: str) -> list[str]:
            return [x.strip() for x in get(name).split(",") if x.strip()]

        site: dict[str, Any] = {}
        if get("SITE"):
            site = json.loads(Path(get("SITE")).read_text("utf-8-sig"))
        try:
            rate, proxies = int(get("RATE", "30")), int(get("PROXIES", "0"))
            floor = float(get("MIN_SIMILARITY")) if get("MIN_SIMILARITY") else None
        except ValueError as exc:
            raise ValueError(f"INDICRECALL_RATE, PROXIES or MIN_SIMILARITY: {exc}") from exc
        if rate < 1 or proxies < 0:
            raise ValueError("INDICRECALL_RATE must be at least 1, INDICRECALL_PROXIES at least 0")
        return cls(
            get("SERVER_KEY"), get("PUBLIC").lower() in ("1", "true", "yes"), rate, proxies,
            items("HOSTS"), items("ORIGINS"), get("GROUP_BY") or None, floor, site,
        )  # fmt: skip


class RateLimiter:
    """Token bucket for each visitor, kept in memory. Old entries are dropped, so it stays small."""

    def __init__(self, per_minute: int, capacity: int = 20_000) -> None:
        self._rate = per_minute / 60
        self._burst = float(max(1, per_minute // 2))
        self._capacity = capacity
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()
        self._lock = threading.Lock()

    def wait(self, who: str) -> float:
        """Seconds until this visitor may go on. 0 means now, and uses one token."""
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.pop(who, (self._burst, now))
            tokens = min(self._burst, tokens + (now - last) * self._rate)
            allowed = tokens >= 1
            self._buckets[who] = (tokens - 1 if allowed else tokens, now)
            while len(self._buckets) > self._capacity:
                self._buckets.popitem(last=False)
        return 0.0 if allowed else (1 - tokens) / self._rate


def visitor(request: Request, proxies: int) -> str:
    """Address to count requests by.

    X-Forwarded-For is written left to right, and a visitor can put anything in it. Only the
    entries added by our own proxies, at the right-hand end, can be believed.
    """
    address = request.client.host if request.client else "unknown"
    if proxies:
        chain = [x.strip() for h in request.headers.getlist("x-forwarded-for") for x in h.split(",")]
        if len(chain) >= proxies:
            address = chain[-proxies]
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return address[:64]
    # One home or phone gets a whole IPv6 /64, so count that as one visitor.
    return str(ipaddress.ip_network(f"{ip}/64", strict=False)) if ip.version == 6 else str(ip)


def open_engine() -> Engine:
    return Engine(os.environ.get("INDICRECALL_DB") or "data/indicrecall.db", from_env())


def create_app(
    factory: Callable[[], Engine] = open_engine, *, settings: Settings | None = None
) -> FastAPI:
    conf = settings if settings is not None else Settings.from_env()
    limiter = RateLimiter(conf.rate)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.engine = factory()
        yield
        app.state.engine.close()

    def has_key(authorization: str) -> bool:
        return bool(conf.key) and hmac.compare_digest(
            authorization.encode(), f"Bearer {conf.key}".encode()
        )

    def may_write(authorization: Annotated[str, Header()] = "") -> None:
        if has_key(authorization):
            return
        if conf.key:
            raise HTTPException(401, "missing or wrong API key")
        if conf.public:
            raise HTTPException(403, "this site is search-only")

    def may_read(request: Request, authorization: Annotated[str, Header()] = "") -> None:
        if conf.public:
            request.state.trusted = has_key(authorization)
            return
        may_write(authorization)
        request.state.trusted = True

    def may_search(request: Request, authorization: Annotated[str, Header()] = "") -> None:
        may_read(request, authorization)
        if not request.state.trusted:
            wait = limiter.wait(visitor(request, conf.proxies))
            if wait:
                raise HTTPException(
                    429, "Too many searches. Please wait a moment.", {"Retry-After": str(int(wait) + 1)}
                )

    api_docs: dict[str, Any] = {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(
        title="Indic Recall", version=__version__, lifespan=lifespan, **(api_docs if conf.public else {})
    )
    app.add_middleware(BodyLimit, limit=MAX_BODY if conf.key or not conf.public else 64 * 1024)
    if conf.origins:
        app.add_middleware(
            CORSMiddleware, allow_origins=conf.origins, allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )  # fmt: skip
    if conf.hosts or not (conf.key or conf.public):
        # With neither a key nor public mode, only answer to local names. This stops DNS-rebinding
        # attacks, in which a web page reaches a server on the visitor's own machine.
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS + conf.hosts)

    @app.middleware("http")
    async def headers(request: Request, call_next: Any) -> Any:
        reply = await call_next(request)
        if not request.url.path.startswith(("/docs", "/redoc")):
            for name, value in SECURITY_HEADERS.items():
                reply.headers.setdefault(name, value)
        return reply

    def problem(exc: Exception, public_text: str) -> str:
        """Visitors to a public site get a plain message; the detail goes to the log."""
        if not conf.public:
            return str(exc)
        log.error("%s: %s", type(exc).__name__, exc)
        return public_text

    @app.exception_handler(EmbeddingUnavailable)
    async def unavailable(_: Request, exc: EmbeddingUnavailable) -> JSONResponse:
        return JSONResponse(
            {"detail": problem(exc, "Search is busy. Please try again.")}, 503, {"Retry-After": "15"}
        )

    @app.exception_handler(EmbeddingError)
    async def bad_upstream(_: Request, exc: EmbeddingError) -> JSONResponse:
        return JSONResponse({"detail": problem(exc, "Search is unavailable.")}, 502)

    @app.exception_handler(IndexMismatch)
    async def mismatch(_: Request, exc: IndexMismatch) -> JSONResponse:
        return JSONResponse({"detail": problem(exc, "Search is unavailable.")}, 409)

    @app.exception_handler(ValueError)
    async def invalid(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, 422)

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    guarded = [Depends(may_write)]

    @app.get("/v1/site")
    def site() -> dict[str, Any]:
        return {**conf.site, "can_add": not conf.public}

    @app.get("/v1/stats", dependencies=[Depends(may_read)])
    def stats(eng: Eng) -> dict[str, Any]:
        return eng.stats()

    @app.post("/v1/documents", dependencies=guarded)
    def add(body: AddRequest, eng: Eng) -> dict[str, int]:
        return vars(eng.add(Document(**d.model_dump()) for d in body.documents))

    @app.get("/v1/documents/{doc_id:path}", dependencies=guarded)
    def get(doc_id: str, eng: Eng) -> dict[str, Any]:
        doc = eng.get(doc_id)
        if not doc:
            raise HTTPException(404, "no such document")
        return vars(doc)

    @app.delete("/v1/documents/{doc_id:path}", dependencies=guarded)
    def delete(doc_id: str, eng: Eng) -> dict[str, bool]:
        if not eng.delete(doc_id):
            raise HTTPException(404, "no such document")
        return {"deleted": True}

    @app.post("/v1/backfill", dependencies=guarded)
    def backfill(eng: Eng) -> dict[str, int]:
        return {"embedded": eng.backfill()}

    @app.post("/v1/search", dependencies=[Depends(may_search)])
    def search(body: SearchRequest, request: Request, eng: Eng) -> dict[str, Any]:
        trusted = request.state.trusted
        if not trusted:
            if len(body.query) > 300:
                raise HTTPException(422, "Please use at most 300 characters.")
            body.k = min(body.k, 20)
        found = eng.search(
            body.query, body.k, mode=body.mode, filters=body.filters, max_per_doc=body.max_per_doc,
            group_by=conf.group_by, min_similarity=conf.min_similarity,
        )  # fmt: skip
        if found.reason and not trusted:
            found.reason = "search by meaning is unavailable right now"
        return found.as_dict()

    return app
