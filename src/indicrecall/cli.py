"""Command line interface."""

from __future__ import annotations

import argparse
import codecs
import json
import logging
import os
import sqlite3
import sys
from collections.abc import Iterator
from pathlib import Path

from . import __version__
from .embed import EmbeddingError, diagnose, from_env
from .engine import Document, Engine

TEXT_TYPES = {".txt", ".md"}


def load_dotenv(path: Path = Path(".env")) -> None:
    """Read KEY=VALUE lines. Variables that are already set win."""
    if not path.is_file():
        return
    for line in path.read_text("utf-8-sig").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and not key.lstrip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def decode(raw: bytes, name: str) -> str:
    """Windows editors save UTF-8 with a BOM, or UTF-16. Anything else is refused, not guessed."""
    for bom in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE):
        if raw.startswith(bom):
            return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{name} is not UTF-8; save it as UTF-8 and try again") from exc


def read_documents(source: Path) -> Iterator[Document]:
    if not source.exists():
        raise ValueError(f"{source} does not exist")
    files = sorted(p for p in source.rglob("*") if p.is_file()) if source.is_dir() else [source]
    root = source if source.is_dir() else source.parent
    for path in files:
        kind = path.suffix.lower()
        if kind == ".jsonl":
            for n, line in enumerate(decode(path.read_bytes(), path.name).splitlines(), 1):
                if line.strip():
                    try:
                        item = json.loads(line)
                        meta = {str(k): str(v) for k, v in (item.get("metadata") or {}).items()}
                        yield Document(str(item["id"]), item["text"], item.get("title") or "", meta)
                    except (ValueError, KeyError, TypeError, AttributeError) as exc:
                        raise ValueError(f"{path.name} line {n}: {exc!r}") from exc
        elif kind in TEXT_TYPES:
            text = decode(path.read_bytes(), path.name)
            if text.strip():
                yield Document(path.relative_to(root).as_posix(), text, path.stem)
        elif not source.is_dir():
            raise ValueError(f"{path.name}: only .txt, .md and .jsonl are supported")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # Windows consoles default to a legacy code page
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="indicrecall", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="start the API and demo page")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=None, help="default: PORT, or 8080")
    add = sub.add_parser("add", help="index a file or folder")
    add.add_argument("path", type=Path)
    add.add_argument("--sync", action="store_true", help="also delete documents not in the source")
    find = sub.add_parser("search", help="search from the terminal")
    find.add_argument("query")
    find.add_argument("-k", type=int, default=5)
    sub.add_parser("doctor", help="check the embedding model for silent set-up mistakes")
    sub.add_parser("backfill", help="embed passages that were stored while the model was down")
    sub.add_parser("reindex", help="re-embed everything after changing model or dimensions")
    sub.add_parser("mcp", help="run as an MCP server over stdio")
    bench = sub.add_parser("bench", help="measure quality on XQuAD-IN")
    bench.add_argument("--queries", type=int, default=400, help="questions per language")
    bench.add_argument("--languages", default="", help="comma separated codes; default is all")
    bench.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        load_dotenv()
        return _run(args)
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def _run(args: argparse.Namespace) -> int:
    from .api import Settings, create_app, open_engine

    if args.command == "serve":
        import uvicorn

        settings = Settings.from_env()
        local = args.host in ("127.0.0.1", "localhost", "::1")
        if not local and not settings.key and not settings.public:
            raise ValueError(
                "before listening on a public address, set INDICRECALL_SERVER_KEY, "
                "or INDICRECALL_PUBLIC=1 for a search-only site"
            )
        port = args.port or int(os.environ.get("PORT") or 8080)
        # The app reads forwarded addresses itself, and only when told how many proxies to trust.
        uvicorn.run(
            create_app(settings=settings), host=args.host, port=port,
            proxy_headers=False, server_header=False, limit_concurrency=200,
        )  # fmt: skip
        return 0
    if args.command == "doctor":
        embedder = from_env()
        if not embedder:
            raise EmbeddingError("INDICRECALL_EMBEDDER is none; there is no model to check")
        checks = diagnose(embedder)
        for ok, message in checks:
            print(("ok    " if ok else "FAIL  ") + message)
        return 0 if all(ok for ok, _ in checks) else 1
    if args.command == "bench":
        from .bench import run

        return run(from_env(), args.queries, [x for x in args.languages.split(",") if x], args.out)
    if args.command == "reindex":
        embedder = from_env()
        if not embedder:
            raise EmbeddingError("INDICRECALL_EMBEDDER is none; nothing to re-embed with")
        embedder.documents(["test"])  # fail before dropping anything
        Engine.drop_vectors(os.environ.get("INDICRECALL_DB") or "data/indicrecall.db")

    engine = open_engine()
    try:
        if args.command == "add":
            batch: list[Document] = []
            totals: dict[str, int] = {}

            def flush() -> None:
                for key, value in vars(engine.add(batch)).items():
                    totals[key] = totals.get(key, 0) + value
                batch.clear()

            seen = set()
            for doc in read_documents(args.path):
                batch.append(doc)
                seen.add(doc.id.strip())
                if len(batch) == 100:
                    flush()
            flush()
            if args.sync:
                if not seen:
                    raise ValueError("the source has no documents; refusing to empty the index")
                stale = [i for i in engine.ids() if i not in seen]
                totals["deleted"] = sum(engine.delete(i) for i in stale)
            print(json.dumps(totals))
            if totals["without_vectors"] and from_env_kind() != "none":
                print("the model was unavailable; run: indicrecall backfill", file=sys.stderr)
        elif args.command == "search":
            found = engine.search(args.query, args.k)
            print(f"[{found.mode}{', degraded' if found.degraded else ''}, {found.took_ms} ms]")
            for n, hit in enumerate(found.hits, 1):
                print(f"\n{n}. {hit.title or hit.doc_id}  ({hit.doc_id} {hit.start}-{hit.end})")
                print("   " + " ".join(hit.text.split())[:300])
        elif args.command in ("backfill", "reindex"):
            print(f"embedded {engine.backfill()} passages")
        elif args.command == "mcp":
            from .mcp_server import build

            build(engine).run()
    finally:
        engine.close()
    return 0


def from_env_kind() -> str:
    return os.environ.get("INDICRECALL_EMBEDDER", "none").strip().lower()


if __name__ == "__main__":
    sys.exit(main())
