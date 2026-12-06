"""Tests for the thread tags tool."""

from __future__ import annotations

import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from unittest.mock import ANY, AsyncMock, patch

import nio
import pytest
from pydantic import ValidationError

import mindroom.tools  # noqa: F401
from mindroom import thread_tag_vocabulary
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.custom_tools.thread_tags import ThreadTagsTools
from mindroom.matrix.room_thread_pages import RoomThreadsPageError
from mindroom.message_target import MessageTarget
from mindroom.thread_tags import ThreadTagRecord, ThreadTagsError, ThreadTagsListing, ThreadTagsState
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import (
    ToolRuntimeContext,
    tool_runtime_context,
)
from mindroom.tool_system.tool_schema import tool_description
from tests.agent_tool_helpers import toolkit_offers
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.conftest import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.test_matrix_api_tool import _raw_event
from tests.test_matrix_tool_history_visibility import _member, _visibility
from tests.test_thread_tags import _thread_tag_state_event

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths


def _make_context(
    *,
    room_id: str = "!room:localhost",
    thread_id: str | None = "$thread:localhost",
    reply_to_event_id: str | None = None,
    requester_id: str = "@user:localhost",
) -> ToolRuntimeContext:
    runtime_root = Path(tempfile.mkdtemp())
    config = bind_runtime_paths(
        Config(agents={"general": AgentConfig(display_name="General Agent")}),
        test_runtime_paths(runtime_root),
    )
    return make_test_tool_runtime_context(
        agent_name="general",
        target=MessageTarget.resolve(
            room_id=room_id,
            thread_id=thread_id,
            reply_to_event_id=reply_to_event_id,
        ),
        requester_id=requester_id,
        client=make_matrix_client_mock(),
        config=config,
        runtime_paths=runtime_paths_for(config),
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        room=None,
        storage_path=None,
    )


def _state(thread_root_id: str, **tags: ThreadTagRecord) -> ThreadTagsState:
    return ThreadTagsState(
        room_id="!room:localhost",
        thread_root_id=thread_root_id,
        tags=tags,
    )


def _listing(tag_state: dict[str, ThreadTagsState]) -> ThreadTagsListing:
    return ThreadTagsListing(
        tag_state=tag_state,
        include_untagged=False,
        truncated=False,
    )


def _record(
    *,
    note: str | None = None,
    data: dict[str, object] | None = None,
) -> ThreadTagRecord:
    return ThreadTagRecord(
        set_by="@user:localhost",
        set_at=datetime(2026, 3, 21, 19, 2, 3, tzinfo=UTC),
        note=note,
        data=data or {},
    )


def test_thread_tags_tool_registered_and_instantiates() -> None:
    """Thread tags should be available from the metadata registry."""
    runtime_root = Path(tempfile.mkdtemp())
    config = bind_runtime_paths(
        Config(agents={"general": AgentConfig(display_name="General Agent")}),
        test_runtime_paths(runtime_root),
    )

    assert "thread_tags" in builtin_tool_registry()
    assert builtin_tool_registry().entries["thread_tags"].requires_room_context
    assert isinstance(
        get_tool_by_name("thread_tags", runtime_paths_for(config), worker_target=None, tools=builtin_tool_registry()),
        ThreadTagsTools,
    )


@pytest.mark.asyncio
async def test_thread_tags_tool_requires_runtime_context() -> None:
    """Tool calls should fail clearly outside Matrix runtime context."""
    payload = json.loads(await ThreadTagsTools().thread_tags("tag", tag="topic"))

    assert payload["status"] == "error"
    assert payload["tool"] == "thread_tags"
    assert "context" in payload["message"]


@pytest.mark.asyncio
async def test_untag_thread_requires_runtime_context() -> None:
    """Untag should fail clearly outside Matrix runtime context."""
    payload = json.loads(await ThreadTagsTools().thread_tags("untag", tag="topic"))

    assert payload["status"] == "error"
    assert payload["tool"] == "thread_tags"
    assert "context" in payload["message"]


@pytest.mark.asyncio
async def test_list_thread_tags_requires_runtime_context() -> None:
    """List should fail clearly outside Matrix runtime context."""
    payload = json.loads(await ThreadTagsTools().thread_tags("list"))

    assert payload["status"] == "error"
    assert payload["tool"] == "thread_tags"
    assert "context" in payload["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("repeat_room_id", [False, True])
async def test_tag_thread_defaults_to_context_thread_id(repeat_room_id: bool) -> None:
    """Tag should use the active thread root when room_id is omitted or repeats the current room."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")
    room_kwargs = {"room_id": context.room_id} if repeat_room_id else {}

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$ctx-thread:localhost"),
        ) as mock_normalize,
        patch(
            "mindroom.custom_tools.thread_tags.set_thread_tag",
            new=AsyncMock(return_value=_state("$ctx-thread:localhost", topic=_record())),
        ) as mock_set,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("tag", tag="topic", **room_kwargs))

    assert payload["status"] == "ok"
    assert payload["action"] == "tag"
    assert payload["thread_id"] == "$ctx-thread:localhost"
    mock_normalize.assert_awaited_once_with(
        context.conversation_reader,
        context.relations,
        context.room_id,
        "$ctx-thread:localhost",
        allow_standalone_root=True,
    )
    mock_set.assert_awaited_once_with(
        context.client,
        context.room_id,
        "$ctx-thread:localhost",
        "topic",
        set_by=context.requester_id,
        note=None,
        data=None,
    )


@pytest.mark.asyncio
async def test_tag_thread_preserves_bridge_actor_across_general_tool_identity() -> None:
    """Thread tags must attribute changes to the joined bridge actor."""
    alias = "@telegram_alice:localhost"
    tool = ThreadTagsTools()
    context = _make_context(requester_id=alias)

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$thread:localhost"),
        ),
        patch(
            "mindroom.custom_tools.thread_tags.set_thread_tag",
            new=AsyncMock(return_value=_state("$thread:localhost", topic=_record())),
        ) as mock_set,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("tag", tag="topic"))

    assert payload["status"] == "ok"
    mock_set.assert_awaited_once_with(
        context.client,
        context.room_id,
        "$thread:localhost",
        "topic",
        set_by=alias,
        note=None,
        data=None,
    )


@pytest.mark.asyncio
async def test_tag_thread_explicit_thread_id_overrides_same_room_context() -> None:
    """An explicit thread target should win over the active same-room thread context."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$explicit-thread:localhost"),
        ) as mock_normalize,
        patch(
            "mindroom.custom_tools.thread_tags.set_thread_tag",
            new=AsyncMock(return_value=_state("$explicit-thread:localhost", topic=_record())),
        ) as mock_set,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("tag", tag="topic", thread_id="$explicit-event:localhost"))

    assert payload["status"] == "ok"
    assert payload["thread_id"] == "$explicit-thread:localhost"
    mock_normalize.assert_awaited_once_with(
        context.conversation_reader,
        context.relations,
        context.room_id,
        "$explicit-event:localhost",
        allow_standalone_root=True,
    )
    mock_set.assert_awaited_once_with(
        context.client,
        context.room_id,
        "$explicit-thread:localhost",
        "topic",
        set_by=context.requester_id,
        note=None,
        data=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("repeat_room_id", [False, True])
async def test_untag_thread_defaults_to_context_thread_id(repeat_room_id: bool) -> None:
    """Untag should use the active thread root when room_id is omitted or repeats the current room."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")
    room_kwargs = {"room_id": context.room_id} if repeat_room_id else {}

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$ctx-thread:localhost"),
        ) as mock_normalize,
        patch(
            "mindroom.custom_tools.thread_tags.remove_thread_tag",
            new=AsyncMock(return_value=_state("$ctx-thread:localhost")),
        ) as mock_remove,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("untag", tag="topic", **room_kwargs))

    assert payload["status"] == "ok"
    assert payload["action"] == "untag"
    assert payload["thread_id"] == "$ctx-thread:localhost"
    assert payload["tags"] == {}
    mock_normalize.assert_awaited_once_with(
        context.conversation_reader,
        context.relations,
        context.room_id,
        "$ctx-thread:localhost",
        allow_standalone_root=True,
    )
    mock_remove.assert_awaited_once_with(
        context.client,
        context.room_id,
        "$ctx-thread:localhost",
        "topic",
        requester_user_id=context.requester_id,
    )


@pytest.mark.asyncio
async def test_untag_thread_coerces_free_form_tag_input() -> None:
    """Untag should canonicalize free-form input exactly like tag creation."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$ctx-thread:localhost"),
        ),
        patch(
            "mindroom.custom_tools.thread_tags.remove_thread_tag",
            new=AsyncMock(return_value=_state("$ctx-thread:localhost")),
        ) as mock_remove,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("untag", tag="Follow Up"))

    assert payload["status"] == "ok"
    assert payload["tag"] == "follow-up"
    mock_remove.assert_awaited_once_with(
        context.client,
        context.room_id,
        "$ctx-thread:localhost",
        "follow-up",
        requester_user_id=context.requester_id,
    )


@pytest.mark.asyncio
async def test_untag_thread_preserves_long_canonical_tag_beside_prefix_sibling() -> None:
    """Untag must target a valid long ID instead of its 25-character sibling."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")
    long_tag = "abcdefghijklmnopqrstuvwxyz"
    short_sibling = long_tag[:25]

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$ctx-thread:localhost"),
        ),
        patch(
            "mindroom.custom_tools.thread_tags.remove_thread_tag",
            new=AsyncMock(return_value=_state("$ctx-thread:localhost", **{short_sibling: _record()})),
        ) as remove,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("untag", tag=long_tag))

    assert payload["status"] == "ok"
    assert payload["tag"] == long_tag
    remove.assert_awaited_once_with(
        context.client,
        context.room_id,
        "$ctx-thread:localhost",
        long_tag,
        requester_user_id=context.requester_id,
    )


@pytest.mark.asyncio
async def test_untag_thread_explicit_thread_id_overrides_same_room_context() -> None:
    """An explicit untag target should not be silently replaced by context state."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$explicit-thread:localhost"),
        ) as mock_normalize,
        patch(
            "mindroom.custom_tools.thread_tags.remove_thread_tag",
            new=AsyncMock(return_value=_state("$explicit-thread:localhost")),
        ) as mock_remove,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("untag", tag="topic", thread_id="$explicit-event:localhost"))

    assert payload["status"] == "ok"
    assert payload["thread_id"] == "$explicit-thread:localhost"
    mock_normalize.assert_awaited_once_with(
        context.conversation_reader,
        context.relations,
        context.room_id,
        "$explicit-event:localhost",
        allow_standalone_root=True,
    )
    mock_remove.assert_awaited_once_with(
        context.client,
        context.room_id,
        "$explicit-thread:localhost",
        "topic",
        requester_user_id=context.requester_id,
    )


@pytest.mark.asyncio
async def test_list_thread_tags_defaults_to_context_thread_id() -> None:
    """List should use the active thread root when not overridden."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$ctx-thread:localhost"),
        ) as mock_normalize,
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(
                return_value=_listing(
                    {"$ctx-thread:localhost": _state("$ctx-thread:localhost", resolved=_record(note="done"))},
                ),
            ),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list"))

    assert payload["status"] == "ok"
    assert payload["action"] == "list"
    assert payload["thread_id"] == "$ctx-thread:localhost"
    assert payload["tags"]["resolved"]["note"] == "done"
    mock_normalize.assert_awaited_once_with(
        context.conversation_reader,
        context.relations,
        context.room_id,
        "$ctx-thread:localhost",
        allow_standalone_root=True,
    )
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag=None,
        include_tag=None,
        exclude_tag=None,
        include_untagged=False,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )


@pytest.mark.asyncio
async def test_list_thread_tags_explicit_thread_id_overrides_same_room_context() -> None:
    """Room-wide context should not override an explicit list target in the same room."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$explicit-thread:localhost"),
        ) as mock_normalize,
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(
                return_value=_listing(
                    {"$explicit-thread:localhost": _state("$explicit-thread:localhost", resolved=_record(note="done"))},
                ),
            ),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list", thread_id="$explicit-event:localhost"))

    assert payload["status"] == "ok"
    assert payload["thread_id"] == "$explicit-thread:localhost"
    assert payload["tags"]["resolved"]["note"] == "done"
    mock_normalize.assert_awaited_once_with(
        context.conversation_reader,
        context.relations,
        context.room_id,
        "$explicit-event:localhost",
        allow_standalone_root=True,
    )
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag=None,
        include_tag=None,
        exclude_tag=None,
        include_untagged=False,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["tag", "untag", "list"])
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_thread_tags_explicit_room_target_requires_authorization(action: Literal["tag", "untag", "list"]) -> None:
    """Explicit room targeting should enforce the same room access checks as matrix_message."""
    tool = ThreadTagsTools()
    context = _make_context()

    with tool_runtime_context(context):
        tag = None if action == "list" else "topic"
        payload = json.loads(await tool.thread_tags(action, tag=tag, room_id="!other:localhost"))

    assert payload["status"] == "error"
    assert payload["room_id"] == "!other:localhost"
    assert "Not authorized" in payload["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "tag"),
    [
        ("tag", "topic"),
        ("untag", "topic"),
        ("list", None),
    ],
)
async def test_thread_tags_reject_blank_explicit_room_id(
    action: Literal["tag", "untag", "list"],
    tag: str | None,
) -> None:
    """Explicit blank room IDs should not fall back to the current room."""
    tool = ThreadTagsTools()
    context = _make_context()

    with tool_runtime_context(context):
        payload = json.loads(await tool.thread_tags(action, tag=tag, room_id=""))

    assert payload["status"] == "error"
    assert payload["room_id"] == ""
    assert "room_id" in payload["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        {"action": "tag", "tag": "topic", "room_id": 123},
        {"action": "untag", "tag": "topic", "room_id": 123},
        {"action": "list", "room_id": 123},
    ],
)
async def test_thread_tags_reject_non_string_room_id(arguments: dict[str, object]) -> None:
    """Explicit non-string room IDs fail call validation before the tool body runs."""
    entrypoint = toolkit_offers(ThreadTagsTools(), "thread_tags").entrypoint
    context = _make_context()

    with tool_runtime_context(context), pytest.raises(ValidationError):
        await entrypoint(**arguments)


@pytest.mark.asyncio
async def test_thread_tags_cross_room_does_not_inherit_context_thread() -> None:
    """Cross-room tagging should not silently reuse the origin room thread context."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$origin-thread:localhost")

    with (
        patch("mindroom.custom_tools.thread_tags.room_access_allowed", return_value=True),
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("tag", tag="topic", room_id="!other:localhost"))

    assert payload["status"] == "error"
    assert payload["action"] == "tag"
    assert "thread_id is required" in payload["message"]


@pytest.mark.asyncio
async def test_tag_thread_normalizes_explicit_thread_id_before_write() -> None:
    """Explicit event IDs should be normalized to the canonical thread root."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None)

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$thread-root:localhost"),
        ) as mock_normalize,
        patch(
            "mindroom.custom_tools.thread_tags.set_thread_tag",
            new=AsyncMock(
                return_value=_state(
                    "$thread-root:localhost",
                    blocked=_record(data={"blocked_by": ["$other:localhost"]}),
                ),
            ),
        ) as mock_set,
        tool_runtime_context(context),
    ):
        payload = json.loads(
            await tool.thread_tags(
                "tag",
                tag="blocked",
                thread_id="$reply-event:localhost",
                data={"blocked_by": ["$other:localhost"]},
            ),
        )

    assert payload["status"] == "ok"
    assert payload["thread_id"] == "$thread-root:localhost"
    mock_normalize.assert_awaited_once_with(
        context.conversation_reader,
        context.relations,
        context.room_id,
        "$reply-event:localhost",
        allow_standalone_root=True,
    )
    mock_set.assert_awaited_once_with(
        context.client,
        context.room_id,
        "$thread-root:localhost",
        "blocked",
        set_by=context.requester_id,
        note=None,
        data={"blocked_by": ["$other:localhost"]},
    )


@pytest.mark.asyncio
async def test_tag_thread_returns_error_when_normalization_fails() -> None:
    """Normalization failures should surface as structured errors instead of guessing."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$reply:localhost")

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value=None),
        ),
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("tag", tag="topic"))

    assert payload["status"] == "error"
    assert payload["action"] == "tag"
    assert payload["thread_id"] == "$reply:localhost"
    assert "canonical thread root" in payload["message"]


@pytest.mark.asyncio
async def test_tag_thread_surfaces_write_failures() -> None:
    """State write failures should return structured tool errors."""
    tool = ThreadTagsTools()
    context = _make_context()

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$thread:localhost"),
        ),
        patch(
            "mindroom.custom_tools.thread_tags.set_thread_tag",
            new=AsyncMock(side_effect=ThreadTagsError("write failed")),
        ),
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("tag", tag="topic"))

    assert payload["status"] == "error"
    assert payload["thread_id"] == "$thread:localhost"
    assert payload["message"] == "write failed"


@pytest.mark.asyncio
async def test_list_thread_tags_uses_room_wide_listing_without_thread_context() -> None:
    """Room-level replies without thread context should not infer a synthetic thread root."""
    tool = ThreadTagsTools()
    context = _make_context(
        thread_id=None,
        reply_to_event_id="$root-event:localhost",
    )

    with (
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(
                return_value=_listing({"$thread-one:localhost": _state("$thread-one:localhost", resolved=_record())}),
            ),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list"))

    assert payload["status"] == "ok"
    assert payload["room_wide"] is True
    assert payload["threads"]["$thread-one:localhost"]["resolved"]["data"] == {}
    assert payload["threads"]["$thread-one:localhost"]["resolved"]["set_by"] == "@user:localhost"
    assert payload["threads"]["$thread-one:localhost"]["resolved"]["set_at"].startswith("2026-03-21T19:02:03")
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag=None,
        include_tag=None,
        exclude_tag=None,
        include_untagged=False,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )


@pytest.mark.asyncio
async def test_list_thread_tags_lists_room_wide_when_no_thread_is_available() -> None:
    """No thread target should switch the tool into room-wide listing mode."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None, reply_to_event_id=None)

    with (
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(
                return_value=_listing(
                    {
                        "$thread-two:localhost": _state(
                            "$thread-two:localhost",
                            blocked=_record(data={"blocked_by": ["$other:localhost"]}),
                            resolved=_record(note="done"),
                        ),
                    },
                ),
            ),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list", tag="blocked"))

    assert payload["status"] == "ok"
    assert payload["room_wide"] is True
    assert payload["tag"] == "blocked"
    assert list(payload["threads"]) == ["$thread-two:localhost"]
    assert list(payload["threads"]["$thread-two:localhost"]) == ["blocked"]
    assert payload["threads"]["$thread-two:localhost"]["blocked"]["data"] == {"blocked_by": ["$other:localhost"]}
    assert payload["threads"]["$thread-two:localhost"]["blocked"]["set_by"] == "@user:localhost"
    assert datetime.fromisoformat(payload["threads"]["$thread-two:localhost"]["blocked"]["set_at"]).tzinfo is not None
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag="blocked",
        include_tag=None,
        exclude_tag=None,
        include_untagged=False,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )


@pytest.mark.asyncio
async def test_list_thread_tags_room_wide_filters_by_include_tag_only() -> None:
    """Room-wide listing should keep only threads that carry the included tag."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None, reply_to_event_id=None)

    with (
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(
                return_value=_listing(
                    {
                        "$thread-one:localhost": _state(
                            "$thread-one:localhost",
                            blocked=_record(data={"blocked_by": ["$other:localhost"]}),
                        ),
                        "$thread-three:localhost": _state(
                            "$thread-three:localhost",
                            blocked=_record(data={"blocked_by": ["$other:localhost"]}),
                            resolved=_record(note="done"),
                        ),
                    },
                ),
            ),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list", include_tag="blocked"))

    assert payload["status"] == "ok"
    assert payload["room_wide"] is True
    assert payload["include_tag"] == "blocked"
    assert payload["exclude_tag"] is None
    assert list(payload["threads"]) == ["$thread-one:localhost", "$thread-three:localhost"]
    assert set(payload["threads"]["$thread-one:localhost"]) == {"blocked"}
    assert set(payload["threads"]["$thread-three:localhost"]) == {"blocked", "resolved"}
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag=None,
        include_tag="blocked",
        exclude_tag=None,
        include_untagged=False,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )


@pytest.mark.asyncio
async def test_list_thread_tags_room_wide_requires_tag_and_include_tag_together() -> None:
    """Room-wide listing should require both tag filters when tag and include_tag are combined."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None, reply_to_event_id=None)

    with (
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(
                return_value=_listing(
                    {
                        "$thread-two:localhost": _state(
                            "$thread-two:localhost",
                            blocked=_record(data={"blocked_by": ["$other:localhost"]}),
                            waiting=_record(data={"waiting_on": ["@owner:localhost"]}),
                        ),
                    },
                ),
            ),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list", tag="blocked", include_tag="waiting"))

    assert payload["status"] == "ok"
    assert payload["room_wide"] is True
    assert payload["tag"] == "blocked"
    assert payload["include_tag"] == "waiting"
    assert list(payload["threads"]) == ["$thread-two:localhost"]
    assert list(payload["threads"]["$thread-two:localhost"]) == ["blocked"]
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag="blocked",
        include_tag="waiting",
        exclude_tag=None,
        include_untagged=False,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )


@pytest.mark.asyncio
async def test_list_thread_tags_room_wide_requires_tag_without_excluded_tag() -> None:
    """Room-wide listing should keep threads with the tag unless they also carry the excluded tag."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None, reply_to_event_id=None)

    with (
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(
                return_value=_listing(
                    {
                        "$thread-one:localhost": _state(
                            "$thread-one:localhost",
                            blocked=_record(data={"blocked_by": ["$other:localhost"]}),
                        ),
                    },
                ),
            ),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list", tag="blocked", exclude_tag="resolved"))

    assert payload["status"] == "ok"
    assert payload["room_wide"] is True
    assert payload["tag"] == "blocked"
    assert payload["exclude_tag"] == "resolved"
    assert list(payload["threads"]) == ["$thread-one:localhost"]
    assert list(payload["threads"]["$thread-one:localhost"]) == ["blocked"]
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag="blocked",
        include_tag=None,
        exclude_tag="resolved",
        include_untagged=False,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )


@pytest.mark.asyncio
async def test_list_thread_tags_room_wide_returns_empty_when_include_tag_matches_nothing() -> None:
    """Room-wide listing should return an empty result when no thread has the included tag."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None, reply_to_event_id=None)

    with (
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(
                return_value=_listing({}),
            ),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list", include_tag="nonexistent"))

    assert payload["status"] == "ok"
    assert payload["room_wide"] is True
    assert payload["include_tag"] == "nonexistent"
    assert payload["threads"] == {}
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag=None,
        include_tag="nonexistent",
        exclude_tag=None,
        include_untagged=False,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )


@pytest.mark.asyncio
async def test_list_thread_tags_room_wide_returns_empty_when_exclude_tag_filters_all_threads() -> None:
    """Room-wide listing should return an empty result when every thread has the excluded tag."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None, reply_to_event_id=None)

    with (
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(
                return_value=_listing({}),
            ),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list", exclude_tag="resolved"))

    assert payload["status"] == "ok"
    assert payload["room_wide"] is True
    assert payload["exclude_tag"] == "resolved"
    assert payload["threads"] == {}
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag=None,
        include_tag=None,
        exclude_tag="resolved",
        include_untagged=False,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )


@pytest.mark.asyncio
async def test_list_thread_tags_room_wide_normalizes_mixed_case_include_and_exclude_tags() -> None:
    """Room-wide listing should normalize include and exclude tag inputs before filtering."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None, reply_to_event_id=None)

    with (
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(
                return_value=_listing(
                    {
                        "$thread-one:localhost": _state(
                            "$thread-one:localhost",
                            blocked=_record(data={"blocked_by": ["$other:localhost"]}),
                        ),
                    },
                ),
            ),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list", include_tag="BloCked", exclude_tag="ReSoLved"))

    assert payload["status"] == "ok"
    assert payload["room_wide"] is True
    assert payload["include_tag"] == "blocked"
    assert payload["exclude_tag"] == "resolved"
    assert list(payload["threads"]) == ["$thread-one:localhost"]
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag=None,
        include_tag="blocked",
        exclude_tag="resolved",
        include_untagged=False,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )


@pytest.mark.asyncio
async def test_list_thread_tags_coerces_all_free_form_tag_filters() -> None:
    """Every list filter should use the same model-facing tag coercion."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None, reply_to_event_id=None)

    with (
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(return_value=_listing({})),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(
            await tool.thread_tags(
                "list",
                tag="Follow Up",
                include_tag=" Needs Review ",
                exclude_tag="Already_Resolved",
            ),
        )

    assert payload["status"] == "ok"
    assert payload["tag"] == "follow-up"
    assert payload["include_tag"] == "needs-review"
    assert payload["exclude_tag"] == "already-resolved"
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag="follow-up",
        include_tag="needs-review",
        exclude_tag="already-resolved",
        include_untagged=False,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )


@pytest.mark.asyncio
async def test_list_thread_tags_preserves_long_canonical_filter_beside_prefix_sibling() -> None:
    """List filters must preserve exact 26-50 character canonical tag IDs."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None, reply_to_event_id=None)
    long_tag = "abcdefghijklmnopqrstuvwxyz"
    short_sibling = long_tag[:25]

    with (
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(return_value=_listing({})),
        ) as list_tags,
        tool_runtime_context(context),
    ):
        payload = json.loads(
            await tool.thread_tags(
                "list",
                tag=long_tag,
                include_tag=long_tag,
                exclude_tag=short_sibling,
            ),
        )

    assert payload["tag"] == long_tag
    assert payload["include_tag"] == long_tag
    assert payload["exclude_tag"] == short_sibling
    list_tags.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag=long_tag,
        include_tag=long_tag,
        exclude_tag=short_sibling,
        include_untagged=False,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )


@pytest.mark.asyncio
async def test_list_thread_tags_explicit_same_room_target_can_list_room_wide_from_thread_context() -> None:
    """An explicit same-room target should disable thread fallback and allow room-wide listing."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(),
        ) as mock_normalize,
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(
                return_value=_listing(
                    {
                        "$thread-two:localhost": _state(
                            "$thread-two:localhost",
                            blocked=_record(data={"blocked_by": ["$other:localhost"]}),
                            resolved=_record(note="done"),
                        ),
                    },
                ),
            ),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list", room_id=context.room_id, tag="blocked"))

    assert payload["status"] == "ok"
    assert payload["room_wide"] is True
    assert list(payload["threads"]) == ["$thread-two:localhost"]
    assert list(payload["threads"]["$thread-two:localhost"]) == ["blocked"]
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag="blocked",
        include_tag=None,
        exclude_tag=None,
        include_untagged=False,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )
    mock_normalize.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_thread_tags_room_wide_returns_error_on_room_state_failure() -> None:
    """Room-wide listing should surface helper read failures as tool errors."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None, reply_to_event_id=None)

    with (
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(side_effect=ThreadTagsError("room state forbidden")),
        ),
        tool_runtime_context(context),
    ):
        payload = json.loads(
            await tool.thread_tags("list", include_tag="blocked", exclude_tag="resolved", include_untagged=True),
        )

    assert payload["status"] == "error"
    assert payload["action"] == "list"
    assert payload["room_id"] == context.room_id
    assert payload["tag"] is None
    assert payload["include_tag"] == "blocked"
    assert payload["exclude_tag"] == "resolved"
    assert payload["include_untagged"] is True
    assert payload["message"] == "room state forbidden"


@pytest.mark.asyncio
async def test_list_thread_tags_include_untagged_headline_query_from_runtime_context() -> None:
    """The unresolved-threads query should return tagged-not-resolved and untagged roots."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")
    listing = ThreadTagsListing(
        tag_state={
            "$blocked-thread:localhost": _state(
                "$blocked-thread:localhost",
                blocked=_record(data={"blocked_by": ["$other:localhost"]}),
            ),
            "$untagged-thread:localhost": _state("$untagged-thread:localhost"),
        },
        include_untagged=True,
        truncated=False,
    )

    with (
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(return_value=listing),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list", exclude_tag="resolved", include_untagged=True))

    assert payload["status"] == "ok"
    assert payload["room_wide"] is True
    assert payload["include_untagged"] is True
    assert payload["truncated"] is False
    assert list(payload["threads"]) == ["$blocked-thread:localhost", "$untagged-thread:localhost"]
    assert payload["threads"]["$untagged-thread:localhost"] == {}
    assert "tag_state" not in payload
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag=None,
        include_tag=None,
        exclude_tag="resolved",
        include_untagged=True,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )


@pytest.mark.asyncio
async def test_list_thread_tags_include_untagged_preserves_matrix_thread_order_in_json() -> None:
    """The JSON payload should preserve non-lexicographic /threads order for callers."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None)
    listing = ThreadTagsListing(
        tag_state={
            "$z_thread:localhost": _state("$z_thread:localhost"),
            "$m_thread:localhost": _state("$m_thread:localhost", blocked=_record()),
            "$a_thread:localhost": _state("$a_thread:localhost"),
        },
        include_untagged=True,
        truncated=False,
    )

    with (
        patch("mindroom.custom_tools.thread_tags.list_tagged_threads", new=AsyncMock(return_value=listing)),
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list", include_untagged=True))

    assert list(payload["threads"]) == ["$z_thread:localhost", "$m_thread:localhost", "$a_thread:localhost"]
    assert "tag_state" not in payload


@pytest.mark.asyncio
async def test_list_thread_tags_rejects_thread_id_with_include_untagged() -> None:
    """Explicit thread targets are incompatible with include_untagged room-wide enumeration."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None)

    with tool_runtime_context(context):
        payload = json.loads(
            await tool.thread_tags("list", thread_id="$thread:localhost", include_untagged=True),
        )

    assert payload["status"] == "error"
    assert payload["action"] == "list"
    assert payload["thread_id"] == "$thread:localhost"
    assert payload["message"] == "`include_untagged=True` is only valid for room-wide queries; do not pass `thread_id`."


@pytest.mark.asyncio
async def test_list_thread_tags_include_untagged_suppresses_in_thread_context_fallback() -> None:
    """include_untagged should force room-wide listing even inside an active thread."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")
    listing = ThreadTagsListing(
        tag_state={"$untagged-thread:localhost": _state("$untagged-thread:localhost")},
        include_untagged=True,
        truncated=False,
    )

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(),
        ) as mock_normalize,
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(return_value=listing),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list", include_untagged=True))

    assert payload["status"] == "ok"
    assert payload["room_wide"] is True
    assert list(payload["threads"]) == ["$untagged-thread:localhost"]
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag=None,
        include_tag=None,
        exclude_tag=None,
        include_untagged=True,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )
    mock_normalize.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_thread_tags_include_untagged_tag_filter_excludes_untagged_threads() -> None:
    """tag= should not return synthesized untagged entries in include_untagged mode."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None)
    listing = ThreadTagsListing(
        tag_state={"$resolved-thread:localhost": _state("$resolved-thread:localhost", resolved=_record())},
        include_untagged=True,
        truncated=False,
    )

    with (
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(return_value=listing),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list", tag="resolved", include_untagged=True))

    assert payload["status"] == "ok"
    assert list(payload["threads"]) == ["$resolved-thread:localhost"]
    assert "resolved" in payload["threads"]["$resolved-thread:localhost"]
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag="resolved",
        include_tag=None,
        exclude_tag=None,
        include_untagged=True,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )


@pytest.mark.asyncio
async def test_list_thread_tags_include_untagged_surfaces_enumeration_error_fields() -> None:
    """Room thread enumeration failures should preserve structured error details."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None)

    with (
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(
                side_effect=RoomThreadsPageError(
                    response="rate limited",
                    errcode="M_LIMIT_EXCEEDED",
                    retry_after_ms=250,
                ),
            ),
        ),
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list", exclude_tag="resolved", include_untagged=True))

    assert payload["status"] == "error"
    assert payload["action"] == "list"
    assert payload["room_id"] == context.room_id
    assert payload["message"] == "Failed to enumerate room thread roots: rate limited"
    assert payload["response"] == "rate limited"
    assert payload["errcode"] == "M_LIMIT_EXCEEDED"
    assert payload["retry_after_ms"] == 250
    assert payload["include_untagged"] is True


@pytest.mark.asyncio
async def test_list_thread_tags_include_untagged_returns_truncated_flag() -> None:
    """Cap-hit listings should expose truncated=True in the tool payload."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None)
    listing = ThreadTagsListing(
        tag_state={"$thread:localhost": _state("$thread:localhost")},
        include_untagged=True,
        truncated=True,
    )

    with (
        patch("mindroom.custom_tools.thread_tags.list_tagged_threads", new=AsyncMock(return_value=listing)),
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list", include_untagged=True))

    assert payload["status"] == "ok"
    assert payload["include_untagged"] is True
    assert payload["truncated"] is True
    assert payload["threads"]["$thread:localhost"] == {}


def test_list_thread_tags_schema_exposes_include_untagged_parameter() -> None:
    """The model-visible schema should expose include_untagged and mindroom_output_path on thread_tags."""
    function = toolkit_offers(ThreadTagsTools(), "thread_tags")

    schema = function.parameters["properties"]["include_untagged"]

    assert schema["type"] == "boolean"
    assert function.parameters["required"] == ["action"]
    assert function.offer_output_path is True
    assert function.description is not None
    assert "enumerate every thread root" in function.description
    assert "defaults to False" in function.description


def test_thread_tags_descriptions_and_action_schema_match_enum_values() -> None:
    """Tool metadata, docstring, and action parameter schema should unmistakably name tag/untag/list."""
    metadata = builtin_tool_registry().entries["thread_tags"]
    function = toolkit_offers(ThreadTagsTools(), "thread_tags")
    action_schema = function.parameters["properties"]["action"]

    assert "Add, remove" not in metadata.description
    for action_name in ("'tag'", "'untag'", "'list'"):
        assert action_name in metadata.description
    assert function.description is not None
    assert function.description.startswith("Tag, untag, or list")
    assert "Add, remove" not in function.description
    assert action_schema["enum"] == ["tag", "untag", "list"]
    for action_name in ("'tag'", "'untag'", "'list'"):
        assert action_name in action_schema["description"]
    thread_id_desc = function.parameters["properties"]["thread_id"]["description"]
    assert "room-wide" in thread_id_desc


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tag", "include_tag", "exclude_tag"),
    [
        ("resolved", None, None),
        (None, "blocked", None),
        (None, None, "resolved"),
    ],
)
async def test_list_thread_tags_tag_filters_query_room_wide_inside_thread(
    tag: str | None,
    include_tag: str | None,
    exclude_tag: str | None,
) -> None:
    """Passing any tag filter without thread_id queries room-wide even inside an active thread."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(),
        ) as mock_normalize,
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(
                return_value=_listing(
                    {
                        "$other-thread:localhost": _state(
                            "$other-thread:localhost",
                            resolved=_record(),
                            blocked=_record(),
                        ),
                    },
                ),
            ),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(
            await tool.thread_tags("list", tag=tag, include_tag=include_tag, exclude_tag=exclude_tag),
        )

    assert payload["status"] == "ok"
    assert payload["room_wide"] is True
    assert list(payload["threads"]) == ["$other-thread:localhost"]
    mock_normalize.assert_not_awaited()
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag=tag,
        include_tag=include_tag,
        exclude_tag=exclude_tag,
        include_untagged=False,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )


@pytest.mark.asyncio
async def test_list_thread_tags_filters_thread_specific_payload() -> None:
    """Explicit thread_id with a tag filter still returns single-thread output."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$ctx-thread:localhost"),
        ),
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(
                return_value=_listing(
                    {
                        "$ctx-thread:localhost": _state(
                            "$ctx-thread:localhost",
                            resolved=_record(),
                            blocked=_record(data={"blocked_by": ["$other:localhost"]}),
                        ),
                    },
                ),
            ),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("list", thread_id="$ctx-thread:localhost", tag="blocked"))

    assert payload["status"] == "ok"
    assert "room_wide" not in payload
    assert payload["thread_id"] == "$ctx-thread:localhost"
    assert payload["tags"]["blocked"]["data"] == {"blocked_by": ["$other:localhost"]}
    assert payload["tags"]["blocked"]["set_by"] == "@user:localhost"
    assert datetime.fromisoformat(payload["tags"]["blocked"]["set_at"]).tzinfo is not None
    mock_list.assert_awaited_once_with(
        context.client,
        context.room_id,
        tag="blocked",
        include_tag=None,
        exclude_tag=None,
        include_untagged=False,
        state_events=ANY,
        allows_timestamp=ANY,
        allows_thread_root=ANY,
    )


@pytest.mark.asyncio
async def test_list_thread_tags_thread_specific_include_exclude_filters() -> None:
    """Thread-specific listing should respect include_tag and exclude_tag filters."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$ctx-thread:localhost"),
        ),
        patch(
            "mindroom.custom_tools.thread_tags.list_tagged_threads",
            new=AsyncMock(
                side_effect=[
                    _listing(
                        {
                            "$ctx-thread:localhost": _state(
                                "$ctx-thread:localhost",
                                resolved=_record(),
                                blocked=_record(data={"blocked_by": ["$other:localhost"]}),
                            ),
                        },
                    ),
                    _listing({}),
                    _listing({}),
                    _listing({}),
                ],
            ),
        ),
        tool_runtime_context(context),
    ):
        # include_tag matches → thread returned with all tags
        payload = json.loads(await tool.thread_tags("list", thread_id="$ctx-thread:localhost", include_tag="blocked"))
        assert payload["status"] == "ok"
        assert "blocked" in payload["tags"]
        assert "resolved" in payload["tags"]

        # exclude_tag matches → thread excluded (empty tags)
        payload = json.loads(await tool.thread_tags("list", thread_id="$ctx-thread:localhost", exclude_tag="resolved"))
        assert payload["status"] == "ok"
        assert payload["tags"] == {}

        # include_tag matches but exclude_tag also matches → excluded
        payload = json.loads(
            await tool.thread_tags(
                "list",
                thread_id="$ctx-thread:localhost",
                include_tag="blocked",
                exclude_tag="resolved",
            ),
        )
        assert payload["status"] == "ok"
        assert payload["tags"] == {}

        # include_tag doesn't match → excluded
        payload = json.loads(
            await tool.thread_tags("list", thread_id="$ctx-thread:localhost", include_tag="nonexistent"),
        )
        assert payload["status"] == "ok"
        assert payload["tags"] == {}


@pytest.mark.asyncio
async def test_untag_thread_canonical_skips_normalization() -> None:
    """Canonical mode should clear the marker without fetching the live event."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id=None, reply_to_event_id="$orphaned-root:localhost")

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value=None),
        ) as mock_normalize,
        patch(
            "mindroom.custom_tools.thread_tags.remove_thread_tag",
            new=AsyncMock(return_value=_state("$orphaned-root:localhost")),
        ) as mock_remove,
        tool_runtime_context(context),
    ):
        payload = json.loads(
            await tool.thread_tags("untag", tag="topic", thread_id="$orphaned-root:localhost", canonical=True),
        )

    assert payload["status"] == "ok"
    assert payload["action"] == "untag"
    assert payload["thread_id"] == "$orphaned-root:localhost"
    context.client.room_get_event.assert_not_awaited()
    context.client.room_get_state.assert_awaited_once_with(context.room_id)
    mock_normalize.assert_not_awaited()
    mock_remove.assert_awaited_once_with(
        context.client,
        context.room_id,
        "$orphaned-root:localhost",
        "topic",
        requester_user_id=context.requester_id,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("root_at", "tag_at", "status"), [(None, 40, "ok"), (None, 20, "error"), (20, 40, "error")])
async def test_canonical_untag_requires_visible_orphan_state(root_at: int | None, tag_at: int, status: str) -> None:
    """Only a genuinely missing root can be replaced by proof that its tag is visible."""
    root = "$orphan"
    ctx = _make_context()
    ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(
        [
            _visibility("joined"),
            _member(ctx.requester_id, 30),
            {**_thread_tag_state_event(root, "topic"), "origin_server_ts": tag_at},
        ],
        ctx.room_id,
    )
    fetched = (
        nio.RoomGetEventError("missing", status_code="M_NOT_FOUND")
        if root_at is None
        else nio.RoomGetEventResponse.from_dict(_raw_event(event_id=root, origin_server_ts=root_at))
    )
    ctx.client.room_get_event = AsyncMock(return_value=fetched)
    with (
        patch(
            "mindroom.custom_tools.thread_tags.remove_thread_tag",
            new=AsyncMock(return_value=_state(root)),
        ) as remove,
        tool_runtime_context(ctx),
    ):
        result = json.loads(await ThreadTagsTools().thread_tags("untag", tag="topic", thread_id=root, canonical=True))
    assert result["status"] == status
    ctx.client.room_get_state.assert_awaited_once_with(ctx.room_id)
    ctx.client.room_get_event.assert_awaited_once_with(ctx.room_id, root)
    assert remove.await_count == int(status == "ok")


# -- vocabulary-aware tool description --


def _vocabulary_runtime_paths(
    tmp_path: Path,
    room_tags: dict[str, list[str]],
) -> RuntimePaths:
    """Create runtime paths with room-scoped ranked vocabulary snapshots."""
    runtime_paths = test_runtime_paths(tmp_path)
    for room_id, tags in room_tags.items():
        path = thread_tag_vocabulary._snapshot_path(runtime_paths, room_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "version": thread_tag_vocabulary._SNAPSHOT_VERSION,
                    "room_id": room_id,
                    "built_at": datetime.now(UTC).isoformat(),
                    "tags": [{"tag": tag, "count": len(tags) - index} for index, tag in enumerate(tags)],
                },
            ),
            encoding="utf-8",
        )
    return runtime_paths


def test_tag_thread_description_embeds_ranked_room_vocabulary(tmp_path: Path) -> None:
    """The thread_tags description lists the top tags ranked, without counts."""
    room_id = "!room-a:localhost"
    runtime_paths = _vocabulary_runtime_paths(
        tmp_path,
        {room_id: [f"tag{i:02d}" for i in range(25)]},
    )
    tool = ThreadTagsTools(
        runtime_paths=runtime_paths,
        current_room_id=room_id,
    )

    description = toolkit_offers(tool, "thread_tags").description

    assert description is not None
    assert "rebuilt once a day" in description
    assert "tag00, tag01" in description
    assert "tag19" in description
    assert "tag20" not in description  # capped at the top 20
    assert "25" not in description.split("Most-used short tags", 1)[1]  # no counts in the ranked list


def test_tag_thread_description_never_leaks_another_room_vocabulary(tmp_path: Path) -> None:
    """The current room's tool schema excludes tags from every other room."""
    room_a = "!room-a:localhost"
    room_b = "!room-b:localhost"
    runtime_paths = _vocabulary_runtime_paths(
        tmp_path,
        {room_a: ["alpha"], room_b: ["secret-beta"]},
    )
    tool = ThreadTagsTools(
        runtime_paths=runtime_paths,
        current_room_id=room_a,
    )

    description = toolkit_offers(tool, "thread_tags").description

    assert description is not None
    assert "alpha" in description
    assert "secret-beta" not in description


def test_tag_thread_description_without_snapshot_keeps_guidance(tmp_path: Path) -> None:
    """With no snapshot on disk the description still carries tagging guidance."""
    room_id = "!room-a:localhost"
    tool = ThreadTagsTools(
        runtime_paths=_vocabulary_runtime_paths(tmp_path, {}),
        current_room_id=room_id,
    )

    description = toolkit_offers(tool, "thread_tags").description

    assert description is not None
    assert "Prefer existing tags" in description
    assert "Thread lifecycle state cannot be changed" in description
    assert "No reusable short tags are in use yet" in description


def test_tag_thread_description_untouched_without_room_identity(tmp_path: Path) -> None:
    """Construction without Matrix room identity exposes no vocabulary snapshot."""
    tool = ThreadTagsTools(runtime_paths=_vocabulary_runtime_paths(tmp_path, {}))

    assert toolkit_offers(tool, "thread_tags").description == tool_description(tool.thread_tags)


@pytest.mark.asyncio
async def test_tag_thread_coerces_free_form_tag_input() -> None:
    """Free-form tag input is coerced to the canonical slug before writing."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$ctx-thread:localhost"),
        ),
        patch(
            "mindroom.custom_tools.thread_tags.set_thread_tag",
            new=AsyncMock(return_value=_state("$ctx-thread:localhost", **{"follow-up": _record()})),
        ) as mock_set,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("tag", tag="Follow Up"))

    assert payload["status"] == "ok"
    assert payload["tag"] == "follow-up"
    mock_set.assert_awaited_once_with(
        context.client,
        context.room_id,
        "$ctx-thread:localhost",
        "follow-up",
        set_by=context.requester_id,
        note=None,
        data=None,
    )


@pytest.mark.asyncio
async def test_tag_thread_preserves_long_canonical_tag() -> None:
    """Exact canonical IDs should round-trip through creation and references."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")
    long_tag = "abcdefghijklmnopqrstuvwxyz"

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$ctx-thread:localhost"),
        ),
        patch(
            "mindroom.custom_tools.thread_tags.set_thread_tag",
            new=AsyncMock(return_value=_state("$ctx-thread:localhost", **{long_tag: _record()})),
        ) as set_tag,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("tag", tag=long_tag))

    assert payload["tag"] == long_tag
    set_tag.assert_awaited_once_with(
        context.client,
        context.room_id,
        "$ctx-thread:localhost",
        long_tag,
        set_by=context.requester_id,
        note=None,
        data=None,
    )


@pytest.mark.asyncio
async def test_tag_thread_rejects_tag_with_no_valid_characters() -> None:
    """Tag input that coerces to nothing returns a structured error before Matrix I/O."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")

    with (
        patch(
            "mindroom.custom_tools.thread_tags.set_thread_tag",
            new=AsyncMock(),
        ) as mock_set,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags("tag", tag="!!!"))

    assert payload["status"] == "error"
    assert "at least one letter" in payload["message"]
    mock_set.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name", ["tag", "untag"])
@pytest.mark.parametrize("tag", ["resolved", "Resolved", "resolved!"])
async def test_thread_tag_mutations_reject_resolved_before_matrix_io(method_name: str, tag: str) -> None:
    """Topic-tag mutations must reject normalized lifecycle state before Matrix I/O."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")

    with (
        patch("mindroom.custom_tools.thread_tags.set_thread_tag", new=AsyncMock()) as mock_set,
        patch("mindroom.custom_tools.thread_tags.remove_thread_tag", new=AsyncMock()) as mock_remove,
        tool_runtime_context(context),
    ):
        if method_name == "tag":
            payload = json.loads(await tool.thread_tags("tag", tag=tag))
        else:
            payload = json.loads(await tool.thread_tags("untag", tag=tag))

    assert payload["status"] == "error"
    assert payload["action"] == method_name
    assert "thread lifecycle state" in payload["message"]
    mock_set.assert_not_awaited()
    mock_remove.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name", ["tag", "untag"])
async def test_tag_thread_refuses_snoozed(method_name: str) -> None:
    """The snoozed tag is lifecycle state owned by thread_snooze."""
    tool = ThreadTagsTools()
    context = _make_context(thread_id="$ctx-thread:localhost")

    with (
        patch("mindroom.custom_tools.thread_tags.set_thread_tag", new=AsyncMock()) as mock_set,
        patch("mindroom.custom_tools.thread_tags.remove_thread_tag", new=AsyncMock()) as mock_remove,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_tags(method_name, tag="snoozed"))

    assert payload["status"] == "error"
    assert payload["message"] == (
        "Tag 'snoozed' is thread lifecycle state and cannot be changed with thread_tags. "
        "Use thread_snooze when that capability is explicitly configured."
    )
    mock_set.assert_not_awaited()
    mock_remove.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "expected_error"),
    [
        ({"action": "tag"}, "`tag` is required for action='tag'."),
        ({"action": "tag", "tag": "   "}, "`tag` is required for action='tag'."),
        ({"action": "untag"}, "`tag` is required for action='untag'."),
        ({"action": "tag", "tag": "topic", "exclude_tag": "resolved"}, "cannot be used with action='tag'."),
        ({"action": "tag", "tag": "topic", "canonical": True}, "cannot be used with action='tag'."),
        ({"action": "untag", "tag": "topic", "note": "nope"}, "cannot be used with action='untag'."),
        ({"action": "untag", "tag": "topic", "include_untagged": True}, "cannot be used with action='untag'."),
        ({"action": "list", "note": "nope"}, "cannot be used with action='list'."),
        ({"action": "list", "data": {"k": 1}}, "cannot be used with action='list'."),
        ({"action": "list", "canonical": True}, "cannot be used with action='list'."),
        ({"action": "add", "tag": "topic"}, "Unsupported thread_tags action 'add'. Expected one of: tag, untag, list."),
        ({"action": "bogus"}, "Unsupported thread_tags action 'bogus'. Expected one of: tag, untag, list."),
    ],
)
async def test_thread_tags_validates_action_specific_parameters(
    kwargs: dict[str, object],
    expected_error: str,
) -> None:
    """Action-specific required and disallowed parameters fail cleanly before Matrix I/O."""
    tool = ThreadTagsTools()
    payload = json.loads(await tool.thread_tags(**kwargs))  # type: ignore[arg-type]

    assert payload["status"] == "error"
    assert expected_error in payload["message"]
