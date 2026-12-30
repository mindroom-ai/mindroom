"""Bounded, process-only provider continuation across an approval pause."""

from __future__ import annotations

from collections import OrderedDict
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.llm.messages import Message, ProviderExchange

__all__ = ["restore_provider_exchange", "save_provider_exchange"]

_MAX_PAUSES = 8
_PAUSE_SECONDS = 3600
_pauses: OrderedDict[str, tuple[float, dict[str, ProviderExchange]]] = OrderedDict()
_lock = Lock()


def save_provider_exchange(run_id: str, messages: Sequence[Message]) -> None:
    """Keep only the opaque state of this paused run, never the source media or request messages."""
    state = {message.id: message._provider_exchange for message in messages if message._provider_exchange is not None}
    if not state:
        return
    with _lock:
        _pauses.pop(run_id, None)
        _pauses[run_id] = (monotonic() + _PAUSE_SECONDS, state)
        while len(_pauses) > _MAX_PAUSES:
            _pauses.popitem(last=False)


def restore_provider_exchange(run_id: str, messages: Sequence[Message]) -> None:
    """Recover live state once; the adapter must still validate its route, projected prefix and source authority."""
    with _lock:
        paused = _pauses.pop(run_id, None)
    if paused is not None and monotonic() < paused[0]:
        for message in messages:
            if message.id in paused[1]:
                message._provider_exchange = paused[1][message.id]
