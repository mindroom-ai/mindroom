"""Short-lived Chroma access shared by startup and knowledge conversions."""

from __future__ import annotations

import stat
from contextlib import contextmanager
from typing import TYPE_CHECKING, cast

from mindroom.tool_system.dependencies import optional_dependency_environment

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from chromadb.api.client import Client
    from chromadb.api.models.Collection import Collection
    from chromadb.api.types import GetResult, Include

__all__ = ["CHROMA_FILE", "legacy_chroma_pages", "legacy_chroma_store_exists", "open_legacy_chroma"]

CHROMA_FILE = "chroma.sqlite3"
_COPY_PAGE_ROWS = 500


def legacy_chroma_store_exists(storage: Path) -> bool:
    """Return whether a legacy directory holds a Chroma database."""
    try:
        return stat.S_ISREG((storage / CHROMA_FILE).stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False


@contextmanager
def open_legacy_chroma(storage: Path) -> Iterator[Client]:
    """Open and close the legacy Chroma system, including its SQLite and HNSW handles."""
    with optional_dependency_environment():
        from chromadb import PersistentClient, Settings  # noqa: PLC0415

    client = cast("Client", PersistentClient(path=str(storage), settings=Settings(anonymized_telemetry=False)))
    try:
        yield client
    finally:
        client.close()


def legacy_chroma_pages(collection: Collection, include: Include) -> Iterator[GetResult]:
    """Read a stable source one bounded page at a time, with no embedding function."""
    offset = 0
    while (page := collection.get(limit=_COPY_PAGE_ROWS, offset=offset, include=include))["ids"]:
        yield page
        offset += len(page["ids"])
