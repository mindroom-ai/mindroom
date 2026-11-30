"""Test seams shared by runtime flows that use a scripted judgment wire response."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from mindroom.judgment.client import JudgmentClient

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import pytest


def install_judgment_post(
    monkeypatch: pytest.MonkeyPatch,
    reply: Callable[[JudgmentClient, bytes], Awaitable[bytes]],
) -> None:
    """Fake the wire round trip, retaining the provider-specific response decoder."""

    async def post[T](client: JudgmentClient, body: bytes, decode: Callable[[object], T]) -> T:
        return decode(json.loads(await reply(client, body)))

    monkeypatch.setattr(JudgmentClient, "_post", post)
