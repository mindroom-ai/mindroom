"""Keep messages deleted during an approval wait out of what the reply sends once it goes on.

Ordinary replies cut their history at a deleted message. The waiting run comes after that message, so the cut would
remove it too. Only the message's text goes here; what the agent wrote, did, or summarized after reading it stays
until the next ordinary reply cuts the history.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

from mindroom.history.interrupted_replay import stored_turn_input
from mindroom.prompt_message_tags import DELETED_MESSAGE_NOTE, blank_msg_tags, parse_msg_tags
from mindroom.session_storage.codec import source_event_ids
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.session_storage.summary_rows import redaction_candidates

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from mindroom.llm.messages import Message
    from mindroom.session_storage.store import ConversationStore

__all__ = ["blank_redacted_messages"]


async def blank_redacted_messages(
    open_store: Callable[[], ConversationStore],
    session_id: str,
    redacted_history_events: Callable[[tuple[str, ...]], Awaitable[Mapping[str, str | None]]],
    *,
    waiting_run_id: str,
) -> list[str]:
    """Blank deleted Matrix messages in the stored runs and return the IDs the journal marked deleted.

    The runs still name those events so the next ordinary reply can find them and cut the history.
    """
    in_lane = partial(run_session_storage_operation, open_store, session_id=session_id)
    event_ids = await in_lane(partial(redaction_candidates, session_id=session_id))
    if event_ids and (deleted := await redacted_history_events(tuple(sorted(event_ids)))):
        await in_lane(partial(_blank_runs, session_id=session_id, deleted=set(deleted), waiting_run_id=waiting_run_id))
        return sorted(deleted)
    return []


def _blank_runs(store: ConversationStore, *, session_id: str, deleted: set[str], waiting_run_id: str) -> None:
    if (session := store.load_session(session_id)) is None:
        return
    for run in session.runs:
        prompt = stored_turn_input(run.messages).prompt
        if run.run_id == waiting_run_id:
            # At least one source survives while approval stands. A lone tag can name a question or old reply, not
            # the message the person sent to answer it.
            kept = prompt if prompt is not None and _holds_one_message(prompt) else None
            messages = [m if m is kept else _blanked(m, deleted) for m in run.messages]
        else:
            answered = not deleted.isdisjoint(source_event_ids(run.metadata))
            messages = [_blanked(m, deleted, whole=answered and m is prompt) for m in run.messages]
        if messages != run.messages:
            store.save_interrupted_record(session, replace(run, messages=messages))


def _holds_one_message(message: Message) -> bool:
    return isinstance(message.content, str) and len(parse_msg_tags(message.content, default_sender="")) == 1


def _blanked(message: Message, deleted: set[str], *, whole: bool = False) -> Message:
    if message.role != "user" or not isinstance(message.content, str):
        return message
    # A rerun or an answered question can show the message under another event's ID.
    content = blank_msg_tags(message.content, deleted) or (DELETED_MESSAGE_NOTE if whole else message.content)
    if content == message.content:
        return message
    # Nothing records which media came with each event in a stored message, so drop it all.
    return replace(message, content=content, images=None, audio=None, videos=None, files=None)
