"""Matrix transport, conversation reader, and membership test helpers."""

from collections.abc import (
    Awaitable,
    Callable,
    Mapping,
    Sequence,
)
from contextlib import AbstractContextManager
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import nio

from mindroom.constants import ROUTE_EVENT_TYPE, RuntimePaths
from mindroom.event_journal.membership_state import claim_membership_epoch
from mindroom.event_journal.models import (
    ConversationPage,
    VisibleMessage,
)
from mindroom.event_journal.store import PrincipalStore
from mindroom.final_delivery import FinalDeliveryOutcome, TurnEnding
from mindroom.interactive import InteractiveMetadata
from mindroom.matrix.client_delivery import DeliveredMatrixEvent, build_edit_event_content
from mindroom.matrix.client_session import MindRoomAsyncClient, matrix_client_config, olm_store_dir
from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
from mindroom.matrix.conversation_reads import ConversationReader
from mindroom.matrix.relation_lookup import RelationLookup
from mindroom.matrix_rtc.call_manager import CallManager
from tests.runtime_fixture_helpers import (
    FakeRelationStore,
    make_relation_lookup,
)
from tests.support.turn_deps import RuntimeBot, unwrap_extracted_collaborator

if TYPE_CHECKING:
    from mindroom.event_journal.views import RelationView
    from mindroom.llm.provider import ModelRequest
    from mindroom.streaming import _StreamingResponse


async def membership_epoch_is_active(store: PrincipalStore, room_id: str, epoch: int) -> bool:
    """Probe the journal's row-locked active-membership predicate."""
    # This is deliberately white-box: production callers use higher-level store guards.
    return await store._backend.write(
        lambda transaction: claim_membership_epoch(
            transaction,
            store._principal_id,
            room_id=room_id,
            expected_membership_epoch=epoch,
        ),
    )


def _outcome(
    ending: TurnEnding,
    event_id: str | None = None,
    is_visible_response: bool = False,
    final_visible_body: str | None = None,
    delivery_kind: str | None = None,
    tool_trace: tuple[object, ...] = (),
    extra_content: Mapping[str, object] | None = None,
    option_map: dict[str, str] | None = None,
    options_list: tuple[dict[str, str], ...] | None = None,
) -> FinalDeliveryOutcome:
    """Build one compact terminal outcome for tests."""
    return FinalDeliveryOutcome(
        ending=ending,
        event_id=event_id,
        is_visible_response=is_visible_response,
        final_visible_body=final_visible_body,
        delivery_kind=delivery_kind,
        tool_trace=tool_trace,
        extra_content=dict(extra_content or {}),
        interactive_metadata=InteractiveMetadata._from_parts(option_map, options_list),
    )


async def push_stream_chunk(streaming: "_StreamingResponse", chunk: str, client: object) -> None:
    """Apply one visible chunk to a stream and let its throttle decide whether to deliver it."""
    prior_delta_at = streaming.last_delta_at
    streaming.apply_chunk(chunk)
    await streaming._throttled_send(client, prior_delta_at=prior_delta_at)


def legacy_default_store_client(
    homeserver: str,
    user_id: str,
    device_id: str,
    access_token: str,
    runtime_paths: RuntimePaths,
) -> MindRoomAsyncClient:
    """Open a client on the ordinary nio DefaultStore that MindRoom wrote before owned sessions existed."""
    store_dir = olm_store_dir(user_id, runtime_paths)
    store_dir.mkdir(parents=True, exist_ok=True)
    client = MindRoomAsyncClient(homeserver, user_id, store_path=str(store_dir), config=matrix_client_config())
    client.restore_login(user_id, device_id, access_token)
    return client


def parsed_route(
    content: dict[str, Any],
    *,
    sender: str,
    event_id: str = "$route",
    origin_server_ts: int = 1_001,
    **source: object,
) -> nio.UnknownEvent:
    """Return a steward's hidden route event as nio parses it off the timeline."""
    event = nio.Event.parse_event(
        {
            "type": ROUTE_EVENT_TYPE,
            "event_id": event_id,
            "sender": sender,
            "origin_server_ts": origin_server_ts,
            "content": content,
            **source,
        },
    )
    assert isinstance(event, nio.UnknownEvent)
    return event


def delivered_matrix_event(
    event_id: str,
    content: Mapping[str, object] | None = None,
) -> DeliveredMatrixEvent:
    """Return one delivered Matrix event using the exact content payload seen by the helper."""
    return DeliveredMatrixEvent(
        event_id=event_id,
        content_sent={} if content is None else dict(content),
    )


def patch_send_file_outcome(event_id: str = "$file_evt") -> AbstractContextManager[AsyncMock]:
    """Patch ``attachments.send_file_message_outcome`` to return one delivered event."""
    return patch(
        "mindroom.custom_tools.attachments.send_file_message_outcome",
        new=AsyncMock(return_value=delivered_matrix_event(event_id)),
    )


def delivered_matrix_side_effect(event_id: str) -> Callable[..., Awaitable[DeliveredMatrixEvent]]:
    """Build one async mock side effect that mirrors send/edit helpers returning delivered events."""

    async def _deliver(*args: object, **kwargs: object) -> DeliveredMatrixEvent:
        if "content" in kwargs:
            content = kwargs["content"]
            content_mapping = content if isinstance(content, Mapping) else None
            return delivered_matrix_event(event_id, content_mapping)
        if "new_content" in kwargs:
            new_content = kwargs["new_content"]
            new_text = kwargs.get("new_text")
            if isinstance(new_content, Mapping) and isinstance(new_text, str):
                return delivered_matrix_event(
                    event_id,
                    build_edit_event_content(
                        event_id=str(args[2]) if len(args) > 2 else "",
                        new_content=dict(new_content),
                        new_text=new_text,
                    ),
                )
            content = new_content
            content_mapping = content if isinstance(content, Mapping) else None
            return delivered_matrix_event(event_id, content_mapping)
        if len(args) > 4 and isinstance(args[3], Mapping) and isinstance(args[4], str):
            return delivered_matrix_event(
                event_id,
                build_edit_event_content(
                    event_id=str(args[2]),
                    new_content=dict(args[3]),
                    new_text=args[4],
                ),
            )
        content_index = 2 if len(args) <= 3 else 3
        content = args[content_index] if len(args) > content_index else None
        content_mapping = content if isinstance(content, Mapping) else None
        return delivered_matrix_event(event_id, content_mapping)

    return _deliver


def summarized_lines(request: "ModelRequest") -> list[str]:
    """Return the thread lines one summary request asked the model to summarize."""
    prompt = request.messages[-1].get_content_string()
    start = prompt.index("<thread_messages>\n") + len("<thread_messages>\n")
    return prompt[start : prompt.index("\n</thread_messages>")].splitlines()


def serve_conversation_reader(
    reader: ConversationReader,
    messages: Sequence[ResolvedVisibleMessage],
    *,
    room_id: str = "!test:localhost",
    thread_id: str | None = None,
) -> None:
    """Point one stub reader at these messages, as the projection would serve them."""
    page = ConversationPage(
        messages=tuple(
            VisibleMessage(
                logical_event_id=message.event_id,
                room_id=room_id,
                thread_id=thread_id,
                sender=message.sender,
                created_ts=message.timestamp,
                revision_event_id=message.latest_event_id,
                revision_ts=message.edited_timestamp if message.edited_timestamp is not None else message.timestamp,
                content=dict(message.content),
            )
            for message in messages
        ),
        refresh_pending=(),
        next_cursor=None,
    )
    reader.read.return_value = page
    reader.read_strict.return_value = page


def install_relation_lookup(
    bot: object,
    *,
    threads: dict[str, str | None] | None = None,
    client: object | None = None,
    failure: Exception | None = None,
) -> FakeRelationStore:
    """Point one bot's resolver at a relation lookup a test controls.

    Returns the journal stand-in so a test can assert what was asked of it.
    `RelationLookup` is frozen, so the whole collaborator is replaced rather
    than patched.
    """
    store = FakeRelationStore(threads=dict(threads or {}), failure=failure)
    # The bot's own client unless a test says otherwise, so mocks a test already
    # placed on it keep answering and keep being observable.
    resolved_client = SimpleNamespace(client=client if client is not None else bot.client)  # type: ignore[attr-defined]
    lookup = RelationLookup(
        store=cast("RelationView", store),
        runtime=resolved_client,  # type: ignore[arg-type]
    )
    bot._relations = lookup  # type: ignore[attr-defined]
    # Tests wrap collaborators in a proxy, and setting `deps` on the wrapper
    # would leave the resolver that actually runs holding its old ones.
    resolver = unwrap_extracted_collaborator(bot._conversation_resolver)  # type: ignore[attr-defined]
    resolver.deps = replace(resolver.deps, relations=lookup)
    return store


def event_serving_client(
    event_id: str,
    *,
    content: dict[str, object],
    event_type: str = "m.room.message",
) -> MagicMock:
    """Return a homeserver that serves one event for every point lookup."""
    client = MagicMock()
    client.room_get_event = AsyncMock(
        return_value=nio.RoomGetEventResponse.from_dict(
            {
                "event_id": event_id,
                "sender": "@user:localhost",
                "origin_server_ts": 1,
                "room_id": "!room:localhost",
                "type": event_type,
                "content": content,
            },
        ),
    )
    return client


def thread_reply_client(reply_event_id: str, thread_root_id: str) -> MagicMock:
    """Return a homeserver that answers every event lookup with one reply inside a thread."""
    content = {
        "msgtype": "m.text",
        "body": "reply",
        "m.relates_to": {"rel_type": "m.thread", "event_id": thread_root_id},
    }
    return event_serving_client(reply_event_id, content=content)


def make_thread_reply_lookup(reply_event_id: str, thread_root_id: str) -> RelationLookup:
    """Return a relation lookup whose homeserver answers every event lookup with one reply inside a thread."""
    return make_relation_lookup(client=thread_reply_client(reply_event_id, thread_root_id))


def make_latest_thread_event_id_mock(projected: str | None = None) -> AsyncMock:
    """Return a reply-fallback stand-in that follows the real precedence.

    A double that answered one fixed value would let a caller stop passing
    ``known_latest_thread_event_id`` -- or start passing one where a deliberate
    reply target already decided the answer -- and still pass. ``projected`` is
    what the projection would report; without it, an empty thread answers with
    its own root, exactly as the real reader does.
    """

    async def _answer(
        *,
        room_id: str,  # noqa: ARG001 - part of the signature under test
        thread_id: str | None,
        reply_to_event_id: str | None = None,
        existing_event_id: str | None = None,
        known_latest_thread_event_id: str | None = None,
    ) -> str | None:
        if thread_id is None or existing_event_id is not None or reply_to_event_id is not None:
            return None
        return known_latest_thread_event_id or projected or thread_id

    return AsyncMock(side_effect=_answer)


def make_membership_stub() -> PrincipalStore:
    """Return the narrow membership view used by runtime test collaborators."""
    return cast(
        "PrincipalStore",
        SimpleNamespace(
            membership_epoch=AsyncMock(return_value=0),
            interactive_prompt_is_current=AsyncMock(return_value=True),
        ),
    )


async def start_call_manager(bot: RuntimeBot) -> MagicMock:
    """Start ``bot``'s call wiring as startup does, with a spec'd call-manager fake built for its config; return it."""
    call_manager = MagicMock(spec=CallManager)
    with patch("mindroom.bot.maybe_build_call_manager", new=AsyncMock(return_value=call_manager)):
        await bot._register_call_manager_callbacks(MagicMock(spec=nio.AsyncClient))
    return call_manager
