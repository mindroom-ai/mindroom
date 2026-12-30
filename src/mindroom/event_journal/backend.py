"""The storage contract the journal, projection, and outbox are written against.

Every durable operation is a plain synchronous function of one transaction.
Admission needs its journal insert, membership check, and projection update to
commit together, so the unit of durability is the transaction rather than the
individual statement, and every backend implements exactly that.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

__all__ = ["Backend", "Operation", "PublishSignals", "Row", "Transaction", "TransactionBackend"]

type _Params = Sequence[Any]
type Row = Mapping[str, Any]
# Receives, on the writer's loop, the signals of every operation in one committed batch, in batch order.
type PublishSignals = Callable[[Sequence[object]], None]


class Transaction(Protocol):
    """Statement execution inside one committed unit of work."""

    def execute(self, sql: str, params: _Params = ()) -> None:
        """Run one statement."""
        ...

    def fetchone(self, sql: str, params: _Params = ()) -> Row | None:
        """Run one query and return its first row, if any."""
        ...

    def fetchall(self, sql: str, params: _Params = ()) -> tuple[Row, ...]:
        """Run one query and return every row."""
        ...

    def fetchset(self, sql: str, params: _Params = ()) -> frozenset[tuple[Any, ...]]:
        """Return distinct result tuples in SELECT column order, without named row wrappers."""
        ...

    def signal(self, value: object) -> None:
        """Record what this operation's commit tells in-process listeners; an operation that rolls back tells nothing.

        Only a write publishes what it records, once its batch commits; a read or the schema transaction drops it.
        """
        ...


type Operation[T] = Callable[[Transaction], T]


class TransactionBackend(Protocol):
    """A store that can run read and write transactions."""

    async def write[T](self, operation: Operation[T]) -> T:
        """Run one operation atomically through the serialized writer and await its commit."""
        ...

    async def read[T](self, operation: Operation[T]) -> T:
        """Run one operation in a read transaction, against one snapshot of committed state."""
        ...


class Backend(TransactionBackend, Protocol):
    """A durable journal with runtime ownership."""

    async def hold_exclusively(self, identity: str) -> bool:
        """Claim the journal named ``identity`` for this runtime until close; ``False`` when another runtime holds it."""
        ...

    async def still_usable(self) -> bool:
        """Return whether the claim ``hold_exclusively`` took still holds and the journal can still be used."""
        ...

    async def close(self) -> None:
        """Release every connection this backend owns, and the claim."""
        ...
