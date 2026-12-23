"""Blank deleted Matrix messages in the stored conversation before an approval resumes."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

from mindroom.history.interrupted_replay import stored_turn_input
from mindroom.history.summary_message import is_compaction_summary
from mindroom.prompt_message_tags import DELETED_MESSAGE_NOTE, blank_msg_tags
from mindroom.session_storage.codec import source_event_ids
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.session_storage.summary_rows import redaction_candidates

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from mindroom.session_storage.store import ConversationStore

__all__ = ["blank_redacted_messages"]


async def blank_redacted_messages(
    open_store: Callable[[], ConversationStore],
    session_id: str,
    scope_key: str,
    waiting_run_id: str,
    redacted_history_events: Callable[[tuple[str, ...]], Awaitable[Mapping[str, str | None]]],
) -> list[str]:
    """Blank text without cutting the waiting run; leave event provenance for the next ordinary turn."""
    in_lane = partial(run_session_storage_operation, open_store, session_id=session_id)
    candidates = await in_lane(partial(redaction_candidates, session_id=session_id, scope_key=scope_key))
    if candidates and (deleted := await redacted_history_events(tuple(sorted(candidates)))):
        return await in_lane(partial(_blank_runs, session_id, waiting_run_id, set(deleted)))
    return []


def _blank_runs(session_id: str, waiting_run_id: str, deleted: set[str], store: ConversationStore) -> list[str]:
    if (session := store.load_session(session_id)) is None:
        return []
    blanked: set[str] = set()
    for run in session.runs:
        answered = deleted & source_event_ids(run.metadata) if run.run_id != waiting_run_id else set()
        prompt = stored_turn_input(run.messages).prompt if answered else None
        messages, changed = list(run.messages), set()
        for i, message in enumerate(run.messages):
            if message.role != "user" or not isinstance(message.content, str) or is_compaction_summary(message):
                continue
            content, matches = blank_msg_tags(message.content, deleted)
            missing = answered - matches.keys() if message is prompt else set()
            if missing:
                content = DELETED_MESSAGE_NOTE
            if content != message.content:
                # Media has no per-event attribution within a stored message, so drop it all.
                messages[i] = replace(message, content=content, images=None, audio=None, videos=None, files=None)
                changed.update(event_id for event_id, did_change in matches.items() if did_change)
                changed.update(missing)
        if changed and store.save_interrupted_record(session, replace(run, messages=messages)) == "written":
            blanked.update(changed)
    return sorted(blanked)
