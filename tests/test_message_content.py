"""Tests for centralized message content extraction with large message support."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
from nio import crypto

import mindroom.matrix.message_content as message_content_module
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.constants import ACTING_REQUESTER_KEY, AGENT_AUTHORED_KEY, TURN_RESTRICTIONS_KEY, RuntimePaths
from mindroom.entity_resolution import entity_identity_registry
from mindroom.matrix.client_visible_messages import (
    extract_visible_edit_body,
    message_preview,
    resolve_visible_event_source,
    thread_root_body_preview,
)
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.message_content import (
    _download_mxc_text,
    extract_and_resolve_message,
    extract_edit_body,
    resolve_event_source_content,
)
from mindroom.matrix.sidecar_content import holds_unresolved_sidecar, sidecar_mxc_url
from mindroom.matrix.state import MatrixState
from mindroom.matrix.thread_links import ORIGIN_KEY
from mindroom.matrix.visible_body import (
    strip_matrix_rich_reply_fallback,
    visible_body_from_event_source,
    visible_content_from_content,
)
from mindroom.matrix_content_keys import ROUTE_REVISION_KEY, STREAM_STATUS_KEY, STREAM_WARMUP_SUFFIX_KEY
from mindroom.tool_system.events import ToolTraceEntry, build_tool_trace_content
from tests.identity_helpers import persist_entity_accounts
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fixture_helpers import (
    FakeMediaResponse,
    bind_runtime_paths,
    make_matrix_client_mock,
    runtime_paths_for,
    test_runtime_paths,
)


def _trusted_entity_sender_ids(config: Config, runtime_paths: RuntimePaths) -> frozenset[str]:
    return entity_identity_registry(config, runtime_paths)._internal_sender_ids


def _make_message_event(
    *,
    body: str,
    content: dict[str, object],
    event_id: str = "$event",
    sender: str = "@alice:example.com",
    timestamp_ms: int = 1234567890,
) -> nio.RoomMessageText:
    """Create a Matrix text event for message content tests."""
    event = nio.RoomMessageText(
        source={
            "content": content,
            "event_id": event_id,
            "sender": sender,
            "origin_server_ts": timestamp_ms,
            "type": "m.room.message",
        },
        body=body,
        formatted_body=None,
        format=None,
    )
    event.sender = sender
    return event


def _make_client() -> AsyncMock:
    """Return one AsyncClient-shaped test mock with a local agent user ID."""
    return make_matrix_client_mock(user_id="@mindroom_general:localhost")


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["complete", "cycle", "missing", "invalid"])
async def test_sidecar_chain_preserves_full_content_and_event_relation(ending: str) -> None:
    """Nested historical sidecars resolve fully or retain explicit unreadability."""
    metadata = {"version": 2, "encoding": "matrix_event_content_json"}
    first = {"msgtype": "m.file", "body": "preview", "url": "mxc://server/first", "io.mindroom.long_text": metadata}
    second = {**first, "url": "mxc://server/second"}
    relation = {"rel_type": "m.replace", "event_id": "$actual"}
    source = {"content": {**first, "m.relates_to": relation}}
    terminal = {
        "msgtype": "m.text",
        "body": "complete body",
        "io.mindroom.tool_trace": {"full": "tool output"},
        "m.relates_to": {"rel_type": "m.thread", "event_id": "$forged"},
    }
    client = _make_client()
    final_response = nio.DownloadResponse(
        json.dumps(terminal if ending == "complete" else first).encode(),
        "application/json",
        None,
    )
    if ending == "missing":
        final_response = nio.DownloadError("M_NOT_FOUND")
    elif ending == "invalid":
        final_response = nio.DownloadResponse(b"not JSON", "application/json", None)
    client.download.side_effect = [
        nio.DownloadResponse(json.dumps({"m.new_content": second}).encode(), "application/json", None),
        final_response,
    ]

    resolved = await resolve_event_source_content(source, client)

    assert client.download.await_count == 2
    assert resolved["content"]["m.relates_to"] == relation
    if ending == "complete":
        assert resolved["content"] == {**terminal, "m.relates_to": relation}
    else:
        assert holds_unresolved_sidecar(resolved["content"])


@pytest.mark.asyncio
async def test_sidecar_chain_has_a_bounded_download_budget() -> None:
    """Unique sidecar URLs cannot cause an unbounded walk."""

    def preview(index: int) -> dict:
        return {
            "body": "preview",
            "url": f"mxc://server/{index}",
            "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
        }

    client = _make_client()
    client.download.side_effect = [
        nio.DownloadResponse(json.dumps(preview(index)).encode(), "application/json", None) for index in range(1, 10)
    ]
    resolved = await resolve_event_source_content({"content": preview(0)}, client)
    assert client.download.await_count == 8
    assert holds_unresolved_sidecar(resolved["content"])


@pytest.mark.asyncio
@pytest.mark.parametrize("placement", ["none", "message", "outer-edit", "inner-edit", "both-edit"])
async def test_sidecar_hydration_trusts_only_wire_provenance(placement: str) -> None:
    """Reusing a sidecar cannot lose wire denials or give an event an old acting requester."""
    denial = {"denied": ["slack:write"]}
    forged = {ACTING_REQUESTER_KEY: "@forged:server", TURN_RESTRICTIONS_KEY: {"denied": []}}
    full = {"msgtype": "m.text", "body": "full", **(forged if placement != "message" else {})}
    preview = {
        "msgtype": "m.file",
        "body": "preview",
        "url": "mxc://server/sidecar",
        "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
    }
    expected: dict[str, object] = {}
    if placement == "message":
        # A forwarded preview can carry stricter provenance than its original upload.
        preview[TURN_RESTRICTIONS_KEY] = denial
        expected = {TURN_RESTRICTIONS_KEY: denial}
    elif placement.endswith("edit"):
        relation = {"rel_type": "m.replace", "event_id": "$root"}
        full = {**full, "m.relates_to": relation, "m.new_content": full}
        preview = {"msgtype": "m.text", "body": "* preview", "m.relates_to": relation, "m.new_content": preview}
        expected = {TURN_RESTRICTIONS_KEY: denial, ACTING_REQUESTER_KEY: "@real:server"}
        if placement == "outer-edit":
            preview.update(expected)
        else:
            preview["m.new_content"].update(expected)
            if placement == "both-edit":
                preview.update(forged)
    client = _make_client()
    client.download.return_value = nio.DownloadResponse(json.dumps(full).encode(), "application/json", None)
    resolved = (await resolve_event_source_content({"content": preview}, client))["content"]
    client.download.assert_awaited_once()
    for layer in [resolved, resolved["m.new_content"]] if "m.new_content" in full else [resolved]:
        assert layer["body"] == "full"
        assert {key: layer[key] for key in forged if key in layer} == expected


class TestResolvedMessageExtraction:
    """Tests for coherent visible message extraction."""

    def test_sidecar_url_validation_prefers_the_encrypted_file_url(self) -> None:
        """Hydration must pick the MXC URL, not the plain HTTP one beside it."""
        content = {
            "body": "Preview body",
            "msgtype": "m.file",
            "io.mindroom.long_text": {
                "version": 2,
                "encoding": "matrix_event_content_json",
            },
            "url": "https://example.test/not-mxc",
            "file": {"url": "mxc://server/encrypted-sidecar"},
        }

        assert sidecar_mxc_url(content) == "mxc://server/encrypted-sidecar"

    @pytest.mark.parametrize("malformed_url", ["mxc://", "mxc://server"])
    def test_sidecar_url_validation_rejects_incomplete_mxc_uris(self, malformed_url: str) -> None:
        """Incomplete content URIs must not enter hydration."""
        metadata = {
            "version": 2,
            "encoding": "matrix_event_content_json",
        }
        direct_content = {
            "io.mindroom.long_text": metadata,
            "url": malformed_url,
        }
        encrypted_content = {
            "io.mindroom.long_text": metadata,
            "file": {"url": malformed_url},
        }

        assert sidecar_mxc_url(direct_content) is None
        assert sidecar_mxc_url(encrypted_content) is None

    @pytest.mark.asyncio
    async def test_extract_and_resolve_message_hydrates_v2_sidecar_content(self) -> None:
        """Regular v2 sidecars should return the canonical content and body."""
        original_content = {
            "msgtype": "m.text",
            "body": "Full response body",
            "io.mindroom.tool_trace": {"version": 1, "events": [{"tool": "shell"}]},
        }
        event = _make_message_event(
            body="Preview body",
            content={
                "msgtype": "m.file",
                "body": "Preview body",
                "info": {"mimetype": "application/json"},
                "io.mindroom.long_text": {
                    "version": 2,
                    "encoding": "matrix_event_content_json",
                },
                "url": "mxc://server/sidecar",
            },
        )
        client = _make_client()
        client.download = AsyncMock(
            return_value=MagicMock(
                spec=nio.DownloadResponse,
                body=json.dumps(original_content).encode("utf-8"),
            ),
        )
        resolved = await extract_and_resolve_message(event, client)

        assert resolved["body"] == "Full response body"
        assert resolved["content"] == original_content

    @pytest.mark.asyncio
    async def test_extract_and_resolve_message_hydrates_v2_edit_wrapper(self) -> None:
        """Edit-sidecar events should resolve to the canonical outer replacement payload."""
        canonical_content = {
            "msgtype": "m.text",
            "body": "* Full edit body",
            "m.new_content": {
                "msgtype": "m.text",
                "body": "Full edit body",
                "io.mindroom.tool_trace": {"version": 1, "events": [{"tool": "shell"}]},
            },
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
        }
        event = _make_message_event(
            body="* Preview edit",
            content={
                "msgtype": "m.text",
                "body": "* Preview edit",
                "m.new_content": {
                    "msgtype": "m.file",
                    "body": "Preview edit",
                    "info": {"mimetype": "application/json"},
                    "io.mindroom.long_text": {
                        "version": 2,
                        "encoding": "matrix_event_content_json",
                    },
                    "url": "mxc://server/edit-sidecar",
                },
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
            },
        )
        client = _make_client()
        client.download = AsyncMock(
            return_value=MagicMock(
                spec=nio.DownloadResponse,
                body=json.dumps(canonical_content).encode("utf-8"),
            ),
        )

        resolved = await extract_and_resolve_message(event, client)

        assert resolved["body"] == "* Full edit body"
        assert resolved["content"] == canonical_content
        assert resolved["content"]["body"] == resolved["body"]

    @pytest.mark.asyncio
    async def test_extract_edit_body_hydrates_v2_edit_sidecar(self) -> None:
        """Edit extraction should return the canonical m.new_content from a v2 sidecar."""
        canonical_content = {
            "msgtype": "m.text",
            "body": "* Full edit body",
            "m.new_content": {
                "msgtype": "m.text",
                "body": "Full edit body",
                "io.mindroom.tool_trace": {"version": 1, "events": [{"tool": "shell"}]},
            },
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
        }
        client = _make_client()
        client.download = AsyncMock(
            return_value=MagicMock(
                spec=nio.DownloadResponse,
                body=json.dumps(canonical_content).encode("utf-8"),
            ),
        )

        body, content = await extract_edit_body(
            {
                "content": {
                    "msgtype": "m.text",
                    "body": "* Preview edit",
                    "m.new_content": {
                        "msgtype": "m.file",
                        "body": "Preview edit",
                        "info": {"mimetype": "application/json"},
                        "io.mindroom.long_text": {
                            "version": 2,
                            "encoding": "matrix_event_content_json",
                        },
                        "url": "mxc://server/edit-sidecar",
                    },
                    "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
                },
            },
            client,
        )

        assert body == "Full edit body"
        assert content == canonical_content["m.new_content"]

    @pytest.mark.asyncio
    async def test_extract_and_resolve_message_leaves_legacy_v1_preview_untouched(self) -> None:
        """Unsupported v1 sidecars should stay on the preview payload without download."""
        event = _make_message_event(
            body="Preview body",
            content={
                "msgtype": "m.file",
                "body": "Preview body",
                "io.mindroom.long_text": {
                    "version": 1,
                    "original_size": 100000,
                },
                "url": "mxc://server/legacy-sidecar",
            },
        )
        client = _make_client()
        client.download = AsyncMock()

        resolved = await extract_and_resolve_message(event, client)

        assert resolved["body"] == "Preview body"
        assert resolved["content"]["body"] == "Preview body"
        client.download.assert_not_called()

    @pytest.mark.asyncio
    async def test_extract_edit_body_leaves_legacy_v1_preview_untouched(self) -> None:
        """Unsupported v1 edit sidecars should keep the preview body/content coherent."""
        client = _make_client()
        client.download = AsyncMock()

        body, content = await extract_edit_body(
            {
                "content": {
                    "msgtype": "m.text",
                    "body": "* Preview edit",
                    "m.new_content": {
                        "msgtype": "m.file",
                        "body": "Preview edit",
                        "io.mindroom.long_text": {
                            "version": 1,
                            "original_size": 100000,
                        },
                        "url": "mxc://server/legacy-edit-sidecar",
                    },
                    "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
                },
            },
            client,
        )

        assert body == "Preview edit"
        assert content == {
            "msgtype": "m.file",
            "body": "Preview edit",
            "io.mindroom.long_text": {
                "version": 1,
                "original_size": 100000,
            },
            "url": "mxc://server/legacy-edit-sidecar",
        }
        client.download.assert_not_called()

    @pytest.mark.asyncio
    async def test_resolve_event_source_content_hydrates_v2_edit_payload(self) -> None:
        """Event-source hydration should expose canonical edit metadata for mention routing."""
        canonical_content = {
            "msgtype": "m.text",
            "body": "* @agent full edit",
            "m.new_content": {
                "msgtype": "m.text",
                "body": "@agent full edit",
                "m.mentions": {"user_ids": ["@mindroom_agent:example.com"]},
            },
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
        }
        client = _make_client()
        client.download = AsyncMock(
            return_value=MagicMock(
                spec=nio.DownloadResponse,
                body=json.dumps(canonical_content).encode("utf-8"),
            ),
        )

        event_source = await resolve_event_source_content(
            {
                "content": {
                    "msgtype": "m.text",
                    "body": "* Preview edit",
                    "m.new_content": {
                        "msgtype": "m.file",
                        "body": "Preview edit",
                        "info": {"mimetype": "application/json"},
                        "io.mindroom.long_text": {
                            "version": 2,
                            "encoding": "matrix_event_content_json",
                        },
                        "url": "mxc://server/context-edit-sidecar",
                    },
                    "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
                },
            },
            client,
        )

        assert event_source["content"] == canonical_content

    @pytest.mark.asyncio
    async def test_hydration_keeps_the_relation_the_event_carries(self) -> None:
        """A sidecar payload supplies text, never the event's place in the relation graph.

        The metadata naming the sidecar sits inside ``m.new_content``, so a payload that restated
        ``m.relates_to`` would erase the ``m.replace`` and hand whoever uploaded the file the choice
        of which conversation the message joins - a thread nothing about the event agrees with.
        """
        client = _make_client()
        client.download = AsyncMock(
            return_value=MagicMock(
                spec=nio.DownloadResponse,
                body=json.dumps(
                    {
                        "msgtype": "m.text",
                        "body": "Full text",
                        "m.relates_to": {"rel_type": "m.thread", "event_id": "$claimed"},
                    },
                ).encode("utf-8"),
            ),
        )

        event_source = await resolve_event_source_content(
            {
                "type": "m.room.message",
                "content": {
                    "msgtype": "m.text",
                    "body": "* Preview edit",
                    "m.new_content": {
                        "msgtype": "m.file",
                        "body": "Preview edit",
                        "io.mindroom.long_text": {
                            "version": 2,
                            "encoding": "matrix_event_content_json",
                        },
                        "url": "mxc://server/crafted-edit-sidecar",
                    },
                    "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
                },
            },
            client,
        )

        # The text is hydrated, so this pins preservation rather than a skipped download.
        assert event_source["content"]["body"] == "Full text"
        event_info = EventInfo.from_event(event_source)
        assert event_info.is_edit is True
        assert event_info.original_event_id == "$original"
        assert event_info.thread_id is None

    @pytest.mark.parametrize(
        "preview",
        [{}, {"io.mindroom.thread_model": None}, {"io.mindroom.thread_model": {"model": "fast"}}],
    )
    @pytest.mark.parametrize("has_sidecar_pick", [False, True])
    @pytest.mark.asyncio
    async def test_long_text_takes_its_model_pick_only_from_the_preview(
        self,
        preview: dict[str, object],
        has_sidecar_pick: bool,
    ) -> None:
        """Hydration cannot add, replace, or remove an opening pick."""
        key = "io.mindroom.thread_model"
        downloaded = {"msgtype": "m.text", "body": "Full text"}
        if has_sidecar_pick:
            downloaded[key] = {"model": "other"}
        client = _make_client()
        client.download = AsyncMock(
            return_value=MagicMock(spec=nio.DownloadResponse, body=json.dumps(downloaded).encode()),
        )
        source = await resolve_event_source_content(
            {
                "content": {
                    "msgtype": "m.file",
                    "body": "Preview",
                    "url": "mxc://server/long-text",
                    "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
                    **preview,
                },
            },
            client,
        )
        assert source["content"]["body"] == "Full text"
        content = source["content"]
        assert (key in content) == (key in preview)
        assert content.get(key) == preview.get(key)

    @pytest.mark.asyncio
    async def test_hydration_cannot_give_a_relation_free_event_a_relation(self) -> None:
        """An event that relates to nothing still relates to nothing once its text arrives."""
        client = _make_client()
        client.download = AsyncMock(
            return_value=MagicMock(
                spec=nio.DownloadResponse,
                body=json.dumps(
                    {
                        "msgtype": "m.text",
                        "body": "Full text",
                        "m.relates_to": {"rel_type": "m.thread", "event_id": "$claimed"},
                    },
                ).encode("utf-8"),
            ),
        )

        event_source = await resolve_event_source_content(
            {
                "type": "m.room.message",
                "content": {
                    "msgtype": "m.file",
                    "body": "Preview",
                    "io.mindroom.long_text": {
                        "version": 2,
                        "encoding": "matrix_event_content_json",
                    },
                    "url": "mxc://server/crafted-plain-sidecar",
                },
            },
            client,
        )

        assert event_source["content"]["body"] == "Full text"
        assert "m.relates_to" not in event_source["content"]
        assert EventInfo.from_event(event_source).thread_id is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("marked_layer", ["message", "edit wrapper", "edit replacement"])
    async def test_hydration_keeps_the_agent_authored_marker_the_event_carries(self, marked_layer: str) -> None:
        """Who wrote an event is a fact of the event, so a sidecar payload without the marker cannot undo it.

        Listening and history read the hydrated content, and of an edit its replacement content.
        """
        agent = "@mind:example.com"
        preview = {
            "msgtype": "m.file",
            "body": "Preview",
            "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
            "url": "mxc://server/unmarked-sidecar",
        }
        payload: dict[str, object] = {"msgtype": "m.text", "body": "Full text"}
        if marked_layer == "message":
            content: dict[str, object] = {**preview, AGENT_AUTHORED_KEY: agent}
        else:
            relation = {"rel_type": "m.replace", "event_id": "$original"}
            content = {"msgtype": "m.text", "body": "* Preview", "m.new_content": preview, "m.relates_to": relation}
            marked = content if marked_layer == "edit wrapper" else preview
            marked[AGENT_AUTHORED_KEY] = agent
            payload = {"msgtype": "m.text", "body": "* Full text", "m.new_content": payload}
        client = _make_client()
        client.download = AsyncMock(
            return_value=MagicMock(spec=nio.DownloadResponse, body=json.dumps(payload).encode("utf-8")),
        )

        event_source = await resolve_event_source_content({"type": "m.room.message", "content": content}, client)

        resolved = event_source["content"]
        # The text is hydrated, so this pins the marker's survival rather than a skipped download.
        assert visible_content_from_content(resolved)["body"] == "Full text"
        assert resolved[AGENT_AUTHORED_KEY] == agent
        assert visible_content_from_content(resolved)[AGENT_AUTHORED_KEY] == agent

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("journaled", "filed"),
        [
            # A file its sender uploaded cannot say which edit the message is.
            pytest.param(None, [9_007_199_254_740_991, "$future"], id="only-the-file-says"),
            # The edit a waiting message took is on its journal row, and reading its file keeps it.
            pytest.param([1_000_002, "$e2"], None, id="only-the-row-says"),
            pytest.param([1_000_002, "$e2"], [9_007_199_254_740_991, "$future"], id="both-say"),
        ],
    )
    async def test_hydration_takes_which_edit_a_message_is_from_the_event_alone(
        self,
        journaled: list[int | str] | None,
        filed: list[int | str] | None,
    ) -> None:
        """Which edit a waiting message's text is, its journal row says: the file holds its text and no more."""
        preview: dict[str, object] = {
            "msgtype": "m.file",
            "body": "Preview",
            "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
            "url": "mxc://server/long-text",
        }
        payload: dict[str, object] = {"msgtype": "m.text", "body": "Full text"}
        if journaled is not None:
            preview[ROUTE_REVISION_KEY] = journaled
        if filed is not None:
            payload[ROUTE_REVISION_KEY] = filed
        client = _make_client()
        client.download = AsyncMock(
            return_value=MagicMock(spec=nio.DownloadResponse, body=json.dumps(payload).encode("utf-8")),
        )

        event_source = await resolve_event_source_content({"type": "m.room.message", "content": preview}, client)

        resolved = event_source["content"]
        assert resolved["body"] == "Full text"
        assert resolved.get(ROUTE_REVISION_KEY) == journaled

    @pytest.mark.asyncio
    @pytest.mark.parametrize("has_origin", [True, False])
    async def test_hydration_takes_origin_only_from_envelope(self, *, has_origin: bool) -> None:
        """A legacy or untrusted sidecar cannot add or replace an event's origin."""
        envelope: dict[str, object] = {
            "msgtype": "m.file",
            "body": "Preview",
            "url": "mxc://server/long-text",
            "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
        }
        origin = {"v": 1, "thread_id": "$actual", "event_id": "$actual"}
        if has_origin:
            envelope[ORIGIN_KEY] = origin
        payload = {"msgtype": "m.text", "body": "Full text", ORIGIN_KEY: {"v": 1, "id": "a" * 64}}
        client = _make_client()
        client.download = AsyncMock(
            return_value=MagicMock(spec=nio.DownloadResponse, body=json.dumps(payload).encode()),
        )
        resolved = (await resolve_event_source_content({"content": envelope}, client))["content"]
        assert resolved["body"] == "Full text"
        assert (ORIGIN_KEY in resolved) == has_origin
        assert resolved.get(ORIGIN_KEY) == (origin if has_origin else None)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("edit", [False, True], ids=["message", "edit"])
    async def test_hydration_cannot_mark_an_event_that_carries_no_marker(self, *, edit: bool) -> None:
        """A sidecar payload that carries the marker cannot say an agent wrote an event that does not say so.

        Admission reads the event and listening the hydrated content, so both must see the event's own answer.
        """
        marker = {AGENT_AUTHORED_KEY: "@mind:example.com"}
        preview = {
            "msgtype": "m.file",
            "body": "Preview",
            "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
            "url": "mxc://server/marked-sidecar",
        }
        content: dict[str, object] = preview
        payload: dict[str, object] = {"msgtype": "m.text", "body": "Full text", **marker}
        if edit:
            relation = {"rel_type": "m.replace", "event_id": "$original"}
            content = {"msgtype": "m.text", "body": "* Preview", "m.new_content": preview, "m.relates_to": relation}
            payload = {"msgtype": "m.text", "body": "* Full text", "m.new_content": payload, **marker}
        client = _make_client()
        client.download = AsyncMock(
            return_value=MagicMock(spec=nio.DownloadResponse, body=json.dumps(payload).encode("utf-8")),
        )

        event_source = await resolve_event_source_content({"type": "m.room.message", "content": content}, client)

        resolved = event_source["content"]
        assert visible_content_from_content(resolved)["body"] == "Full text"
        assert AGENT_AUTHORED_KEY not in resolved
        assert AGENT_AUTHORED_KEY not in visible_content_from_content(resolved)

    def test_visible_body_from_event_source_prefers_visible_edit_content(self) -> None:
        """Visible-body extraction should use m.new_content when present."""
        event_source = {
            "content": {
                "msgtype": "m.text",
                "body": "* Preview edit",
                "m.new_content": {
                    "msgtype": "m.text",
                    "body": "Full edit body",
                },
            },
        }

        assert visible_body_from_event_source(event_source, "* Preview edit") == "Full edit body"

    def test_visible_body_from_event_source_prefers_canonical_stream_body(self) -> None:
        """Visible-body extraction should prefer canonical stream text over transient warmup suffixes."""
        event_source = {
            "sender": "@mindroom_general:localhost",
            "content": {
                "msgtype": "m.text",
                "body": "hello\n\n⏳ Preparing isolated worker...",
                "io.mindroom.visible_body": "hello",
            },
        }

        assert (
            visible_body_from_event_source(
                event_source,
                "hello",
                trusted_sender_ids={"@mindroom_general:localhost"},
            )
            == "hello"
        )

    def test_visible_body_from_event_source_uses_explicit_warmup_suffix_metadata(self) -> None:
        """Trusted streamed previews may remove only the exact suffix that was explicitly appended."""
        warmup_suffix = "⏳ Preparing isolated worker..."
        event_source = {
            "sender": "@mindroom_general:localhost",
            "content": {
                "msgtype": "m.text",
                "body": f"hello\n\n{warmup_suffix}",
                STREAM_WARMUP_SUFFIX_KEY: warmup_suffix,
            },
        }

        assert (
            visible_body_from_event_source(
                event_source,
                "hello",
                trusted_sender_ids={"@mindroom_general:localhost"},
            )
            == "hello"
        )

    def test_visible_body_from_event_source_ignores_empty_canonical_stream_body(self) -> None:
        """Empty canonical stream metadata should fall back to the actual Matrix body."""
        event_source = {
            "sender": "@mindroom_general:localhost",
            "content": {
                "msgtype": "m.text",
                "body": "Thinking...",
                "io.mindroom.visible_body": "",
            },
        }

        assert visible_body_from_event_source(
            event_source,
            "Thinking...",
            trusted_sender_ids={"@mindroom_general:localhost"},
        ) == ("Thinking...")

    def test_visible_body_from_event_source_ignores_untrusted_visible_body(self) -> None:
        """Untrusted inbound events should not override the real Matrix body via visible_body."""
        event_source = {
            "sender": "@mindroom_fake:localhost",
            "content": {
                "msgtype": "m.text",
                "body": "benign body",
                "io.mindroom.visible_body": "spoofed body",
            },
        }

        assert visible_body_from_event_source(
            event_source,
            "benign body",
            trusted_sender_ids={"@mindroom_general:localhost"},
        ) == ("benign body")

    def test_visible_body_from_event_source_does_not_strip_literal_status_text_without_explicit_metadata(self) -> None:
        """Legitimate final content should stay intact when no explicit warmup metadata is present."""
        event_source = {
            "sender": "@mindroom_general:localhost",
            "content": {
                "msgtype": "m.text",
                "body": "Diagnosis follows\n\n⚠️ Worker startup failed for shell.run: intentional example.",
                STREAM_STATUS_KEY: "completed",
            },
        }

        assert visible_body_from_event_source(
            event_source,
            "Diagnosis follows",
            trusted_sender_ids={"@mindroom_general:localhost"},
        ) == ("Diagnosis follows\n\n⚠️ Worker startup failed for shell.run: intentional example.")

    def test_strip_matrix_rich_reply_fallback_removes_quoted_prefix(self) -> None:
        """Rich-reply denial reasons should keep only the user-authored reply body."""
        body = "> <@alice:localhost> Approval required\n> quoted details\n\nNo, too risky."

        assert strip_matrix_rich_reply_fallback(body) == "No, too risky."

    def test_strip_matrix_rich_reply_fallback_allows_empty_reply_body(self) -> None:
        """Quote-only rich replies should not preserve the Matrix fallback."""
        body = "> <@alice:localhost> Approval required\n> quoted details\n\n"

        assert strip_matrix_rich_reply_fallback(body) == ""

    def test_strip_matrix_rich_reply_fallback_leaves_plain_quotes_alone(self) -> None:
        """Quoted text without the Matrix blank separator is normal message content."""
        body = "> keep this quoted line\nNo Matrix rich-reply separator"

        assert strip_matrix_rich_reply_fallback(body) == body

    def test_visible_content_from_content_prefers_replacement_content(self) -> None:
        """Matrix edit content unwrapping should be shared across consumers."""
        content = {
            "body": "* old",
            "m.new_content": {"body": "new", "status": "expired"},
        }

        assert visible_content_from_content(content) == {"body": "new", "status": "expired"}

    def test_visible_body_from_event_source_ignores_removed_agent_sender_ids(self, tmp_path: Path) -> None:
        """Removed managed senders must not keep overriding canonical-body metadata."""
        config = bind_runtime_paths(
            Config(agents={"general": AgentConfig(display_name="General Agent")}),
            test_runtime_paths(tmp_path),
        )
        runtime_paths = runtime_paths_for(config)
        state = MatrixState.load(runtime_paths=runtime_paths)
        state.add_account("agent_removed", "mindroom_removed", "pw", domain="legacy.example.com")
        save_matrix_state(state, runtime_paths)

        event_source = {
            "sender": "@mindroom_removed:legacy.example.com",
            "content": {
                "msgtype": "m.text",
                "body": "hello\n\n⏳ Preparing isolated worker...",
                "io.mindroom.visible_body": "hello",
            },
        }

        assert (
            visible_body_from_event_source(
                event_source,
                "hello",
                trusted_sender_ids=_trusted_entity_sender_ids(config, runtime_paths),
            )
            == "hello\n\n⏳ Preparing isolated worker..."
        )

    def test_visible_body_from_event_source_trusts_persisted_runtime_usernames(self, tmp_path: Path) -> None:
        """Persisted current usernames should stay trusted on the current runtime domain."""
        config = bind_runtime_paths(
            Config(agents={"general": AgentConfig(display_name="General Agent")}),
            test_runtime_paths(tmp_path),
        )
        runtime_paths = runtime_paths_for(config)
        persist_entity_accounts(config, runtime_paths, usernames={"general": "mindroom_general_oldns"})
        state = MatrixState.load(runtime_paths=runtime_paths)
        state.add_account("agent_general", "mindroom_general_oldns", "pw", domain=config.get_domain(runtime_paths))
        save_matrix_state(state, runtime_paths)
        current_domain = config.get_domain(runtime_paths)

        event_source = {
            "sender": f"@mindroom_general_oldns:{current_domain}",
            "content": {
                "msgtype": "m.text",
                "body": "hello\n\n⏳ Preparing isolated worker...",
                "io.mindroom.visible_body": "hello",
            },
        }

        assert (
            visible_body_from_event_source(
                event_source,
                "hello",
                trusted_sender_ids=_trusted_entity_sender_ids(config, runtime_paths),
            )
            == "hello"
        )

    def test_visible_body_from_event_source_ignores_previous_persisted_sender_ids(self, tmp_path: Path) -> None:
        """Earlier persisted usernames must not stay trusted after a rename."""
        config = bind_runtime_paths(
            Config(agents={"general": AgentConfig(display_name="General Agent")}),
            test_runtime_paths(tmp_path),
        )
        runtime_paths = runtime_paths_for(config)
        persist_entity_accounts(config, runtime_paths, usernames={"general": "mindroom_general_v2"})
        state = MatrixState.load(runtime_paths=runtime_paths)
        state.add_account("agent_general", "mindroom_general_v1", "pw", domain="legacy.example.com")
        state.add_account("agent_general", "mindroom_general_v2", "pw", domain=config.get_domain(runtime_paths))
        save_matrix_state(state, runtime_paths)

        event_source = {
            "sender": f"@mindroom_general_v1:{config.get_domain(runtime_paths)}",
            "content": {
                "msgtype": "m.text",
                "body": "hello\n\n⏳ Preparing isolated worker...",
                "io.mindroom.visible_body": "hello",
            },
        }

        assert (
            visible_body_from_event_source(
                event_source,
                "hello",
                trusted_sender_ids=_trusted_entity_sender_ids(config, runtime_paths),
            )
            == "hello\n\n⏳ Preparing isolated worker..."
        )

    @pytest.mark.asyncio
    async def test_resolve_visible_event_source_trusts_runtime_sender_ids(self, tmp_path: Path) -> None:
        """High-level visible-source resolution should derive trust from runtime config."""
        config = bind_runtime_paths(
            Config(agents={"general": AgentConfig(display_name="General Agent")}),
            test_runtime_paths(tmp_path),
        )
        runtime_paths = runtime_paths_for(config)
        persist_entity_accounts(
            config,
            runtime_paths,
            usernames={"router": "mindroom_router", "general": "mindroom_general"},
        )
        current_domain = config.get_domain(runtime_paths)
        event_source = {
            "sender": f"@mindroom_general:{current_domain}",
            "content": {
                "msgtype": "m.text",
                "body": "hello\n\n⏳ Preparing isolated worker...",
                "io.mindroom.visible_body": "hello",
            },
        }

        resolved_source, visible_body = await resolve_visible_event_source(
            event_source,
            None,
            fallback_body="hello",
            config=config,
            runtime_paths=runtime_paths,
        )

        assert resolved_source == event_source
        assert visible_body == "hello"

    @pytest.mark.asyncio
    async def test_extract_visible_edit_body_trusts_runtime_sender_ids(self, tmp_path: Path) -> None:
        """High-level edit extraction should derive trusted visible-body rules from runtime config."""
        config = bind_runtime_paths(
            Config(agents={"general": AgentConfig(display_name="General Agent")}),
            test_runtime_paths(tmp_path),
        )
        runtime_paths = runtime_paths_for(config)
        persist_entity_accounts(
            config,
            runtime_paths,
            usernames={"router": "mindroom_router", "general": "mindroom_general"},
        )
        current_domain = config.get_domain(runtime_paths)

        body, content = await extract_visible_edit_body(
            {
                "sender": f"@mindroom_general:{current_domain}",
                "content": {
                    "msgtype": "m.text",
                    "body": "* Preview edit",
                    "m.new_content": {
                        "msgtype": "m.text",
                        "body": "hello\n\n⏳ Preparing isolated worker...",
                        "io.mindroom.visible_body": "hello",
                    },
                    "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
                },
            },
            None,
            config=config,
            runtime_paths=runtime_paths,
        )

        assert body == "hello"
        assert content == {
            "msgtype": "m.text",
            "body": "hello",
            "io.mindroom.visible_body": "hello",
        }

    @pytest.mark.asyncio
    async def test_thread_root_body_preview_drops_tool_markers(self, tmp_path: Path) -> None:
        """A thread root that is an agent reply previews its text, not its tool display markers."""
        config = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))
        body = "Checked.\n\n🔧 `shell` [1]\n\nAll good."
        trace = build_tool_trace_content([ToolTraceEntry(type="tool_call_completed", tool_name="shell")]) or {}
        event = _make_message_event(
            body=body,
            content={"msgtype": "m.text", "body": body, **trace},
            event_id="$thread-root",
            sender="@mindroom_general:localhost",
        )

        preview = await thread_root_body_preview(
            event,
            client=_make_client(),
            config=config,
            runtime_paths=runtime_paths_for(config),
        )

        assert "🔧" not in preview
        assert "All good." in preview

    @pytest.mark.asyncio
    async def test_thread_root_body_preview_uses_runtime_sender_ids_for_bundled_edits(
        self,
        tmp_path: Path,
    ) -> None:
        """Thread previews should resolve trusted bundled edits without raw trusted-sender plumbing."""
        config = bind_runtime_paths(
            Config(agents={"general": AgentConfig(display_name="General Agent")}),
            test_runtime_paths(tmp_path),
        )
        runtime_paths = runtime_paths_for(config)
        persist_entity_accounts(
            config,
            runtime_paths,
            usernames={"router": "mindroom_router", "general": "mindroom_general"},
        )
        current_domain = config.get_domain(runtime_paths)
        event = _make_message_event(
            body="Original root",
            content={"msgtype": "m.text", "body": "Original root"},
            event_id="$thread-root",
            sender="@user:example.com",
        )
        event.source["unsigned"] = {
            "m.relations": {
                "m.replace": {
                    "event_id": "$thread-root-edit",
                    "sender": f"@mindroom_general:{current_domain}",
                    "origin_server_ts": 2000,
                    "type": "m.room.message",
                    "content": {
                        "body": "* Edited body\n\n⏳ Preparing isolated worker...",
                        "msgtype": "m.text",
                        "m.new_content": {
                            "body": "Edited body\n\n⏳ Preparing isolated worker...",
                            "msgtype": "m.text",
                            "io.mindroom.visible_body": "Edited body",
                        },
                        "m.relates_to": {"rel_type": "m.replace", "event_id": "$thread-root"},
                    },
                },
            },
        }

        preview = await thread_root_body_preview(
            event,
            client=_make_client(),
            config=config,
            runtime_paths=runtime_paths,
        )

        assert preview == "Edited body"

    @pytest.mark.asyncio
    async def test_thread_root_body_preview_passes_precomputed_trusted_sender_ids_to_nested_helpers(
        self,
        tmp_path: Path,
    ) -> None:
        """Thread previews should reuse one caller-provided trust set through nested helpers."""
        config = bind_runtime_paths(
            Config(agents={"general": AgentConfig(display_name="General Agent")}),
            test_runtime_paths(tmp_path),
        )
        runtime_paths = runtime_paths_for(config)
        persist_entity_accounts(
            config,
            runtime_paths,
            usernames={"router": "mindroom_router", "general": "mindroom_general"},
        )
        event = _make_message_event(
            body="Original root",
            content={"msgtype": "m.text", "body": "Original root"},
            event_id="$thread-root",
            sender="@user:example.com",
        )
        client = _make_client()
        trusted_sender_ids = frozenset({"@mindroom_general:localhost"})

        with (
            patch(
                "mindroom.matrix.client_visible_messages._bundled_replacement_body",
                new=AsyncMock(return_value=None),
            ) as mock_bundled,
            patch(
                "mindroom.matrix.client_visible_messages.resolve_visible_event_source",
                new=AsyncMock(return_value=(event.source, "Resolved root")),
            ) as mock_resolve,
        ):
            preview = await thread_root_body_preview(
                event,
                client=client,
                config=config,
                runtime_paths=runtime_paths,
                trusted_sender_ids=trusted_sender_ids,
            )

        assert preview == "Resolved root"
        mock_bundled.assert_awaited_once_with(
            event.source,
            client=client,
            config=config,
            runtime_paths=runtime_paths,
            trusted_sender_ids=trusted_sender_ids,
            allows_timestamp=None,
        )
        mock_resolve.assert_awaited_once_with(
            event.source,
            client,
            fallback_body="Original root",
            config=config,
            runtime_paths=runtime_paths,
            trusted_sender_ids=trusted_sender_ids,
        )

    def test_message_preview_compacts_whitespace_and_truncates(self) -> None:
        """Shared preview compaction should live in the Matrix visible-message layer."""
        assert message_preview("  alpha   beta  \n gamma  ", max_length=12) == "alpha bet..."


class TestDownloadMxcText:
    """Tests for _download_mxc_text function."""

    @pytest.mark.asyncio
    async def test_invalid_mxc_url(self) -> None:
        """Test handling of invalid MXC URL."""
        client = _make_client()
        result = await _download_mxc_text(client, "http://not-mxc-url")
        assert result is None

    @pytest.mark.asyncio
    async def test_malformed_mxc_url(self) -> None:
        """Test handling of malformed MXC URL."""
        client = _make_client()
        result = await _download_mxc_text(client, "mxc://no-media-id")
        assert result is None

    @pytest.mark.asyncio
    async def test_successful_download(self) -> None:
        """Test successful text download."""
        client = _make_client()
        client.user_id = "@alice:localhost"
        response = MagicMock(spec=nio.DownloadResponse)
        response.body = b"Downloaded text content"
        client.download.return_value = response

        result = await _download_mxc_text(client, "mxc://server/media123")
        assert result == "Downloaded text content"
        client.download.assert_called_once_with(mxc="mxc://server/media123")
        assert await _download_mxc_text(client, "mxc://server/media123") == "Downloaded text content"
        assert client.download.await_count == 2

    @pytest.mark.asyncio
    async def test_successful_encrypted_download(self) -> None:
        """Encrypted sidecars should use the JWK key value emitted by nio."""
        plaintext = b"Downloaded encrypted text content"
        encrypted, file_info = crypto.attachments.encrypt_attachment(plaintext)
        client = _make_client()
        response = MagicMock(spec=nio.DownloadResponse)
        response.body = encrypted
        client.download.return_value = response

        assert await _download_mxc_text(client, "mxc://server/encrypted", file_info) == plaintext.decode()

    @pytest.mark.asyncio
    async def test_hydration_does_not_reuse_plaintext_across_calls(self) -> None:
        """Sidecar resolution keeps no durable memory of what it resolved.

        The resolved text belongs to the visible revision it is the body of,
        and the projection stores it there. A second copy here would need its
        own invalidation, and one that missed a redaction would serve deleted
        content.
        """
        client = _make_client()
        client.user_id = "@alice:localhost"
        first_response = MagicMock(spec=nio.DownloadResponse)
        first_response.body = b"first"
        second_response = MagicMock(spec=nio.DownloadResponse)
        second_response.body = b"second"
        client.download.side_effect = [first_response, second_response]

        assert await _download_mxc_text(client, "mxc://server/incomplete") == "first"
        assert await _download_mxc_text(client, "mxc://server/incomplete") == "second"
        assert client.download.await_count == 2

    @pytest.mark.asyncio
    async def test_download_failure(self) -> None:
        """Test handling of download failure."""
        client = _make_client()
        client.download.return_value = MagicMock(spec=nio.DownloadError)

        result = await _download_mxc_text(client, "mxc://server/media123")
        assert result is None

    @pytest.mark.asyncio
    async def test_download_rejects_plaintext_over_byte_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Oversized sidecar bytes should not be decoded."""
        monkeypatch.setattr(message_content_module, "MXC_TEXT_MAX_BYTES", 5)
        client = _make_client()
        response = MagicMock(spec=nio.DownloadResponse)
        response.body = b"123456"
        client.download.return_value = response

        assert await _download_mxc_text(client, "mxc://server/oversized") is None

    @pytest.mark.asyncio
    async def test_download_stops_reading_an_oversized_sidecar_at_the_byte_limit(self) -> None:
        """An oversized sidecar is abandoned once the cap is crossed, never held whole.

        nio's ``download`` reads the entire body into memory before anything can
        measure it, so any room member could point a sidecar at a file as large
        as the homeserver accepts and have every agent buffer all of it.
        """
        limit = message_content_module.MXC_TEXT_MAX_BYTES
        response = FakeMediaResponse(b"x" * (5 * limit))
        client = _make_client()
        client.send = AsyncMock(return_value=response)

        assert await _download_mxc_text(client, "mxc://server/huge") is None

        client.download.assert_not_awaited()
        assert response.streamed_bytes <= limit + 64 * 1024
        assert response.released

    @pytest.mark.asyncio
    async def test_download_rejects_encrypted_sidecar_over_byte_limit_before_decrypt(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Oversized encrypted sidecars should be rejected before decryption allocates plaintext."""
        monkeypatch.setattr(message_content_module, "MXC_TEXT_MAX_BYTES", 5)
        client = _make_client()
        response = MagicMock(spec=nio.DownloadResponse)
        response.body = b"123456"
        client.download.return_value = response
        file_info = {"key": {"k": "key"}, "hashes": {"sha256": "hash"}, "iv": "iv"}

        with patch("mindroom.matrix.message_content.decrypt_media_bytes") as mock_decrypt:
            result = await _download_mxc_text(client, "mxc://server/encrypted-oversized", file_info)

        assert result is None
        mock_decrypt.assert_not_called()


class TestCanonicalContentResolution:
    """Tests for sidecar-backed canonical content extraction."""

    @pytest.mark.asyncio
    async def test_extract_and_resolve_message_hydrates_v2_content_metadata(self) -> None:
        """Large-message v2 previews should resolve canonical content keys from the sidecar."""
        client = _make_client()
        response = MagicMock(spec=nio.DownloadResponse)
        response.body = b'{"body":"Full body","msgtype":"m.text","io.mindroom.tool_trace":{"version":1,"events":[{"tool":"shell"}]}}'
        client.download.return_value = response
        event = nio.RoomMessageText.from_dict(
            {
                "content": {
                    "msgtype": "m.file",
                    "body": "Preview...",
                    "info": {"mimetype": "application/json"},
                    "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
                    "io.mindroom.ai_run": {"version": 1, "run_id": "run-preview"},
                    "url": "mxc://server/file-json",
                },
                "event_id": "$event",
                "sender": "@agent:example.com",
                "origin_server_ts": 123,
                "type": "m.room.message",
                "room_id": "!room:example.com",
            },
        )

        result = await extract_and_resolve_message(event, client)

        assert result["body"] == "Full body"
        assert result["content"]["io.mindroom.tool_trace"] == {"version": 1, "events": [{"tool": "shell"}]}
        assert "io.mindroom.long_text" not in result["content"]

    @pytest.mark.asyncio
    async def test_extract_edit_body_hydrates_v2_sidecar_new_content(self) -> None:
        """Edit extraction should use canonical m.new_content from a v2 sidecar payload."""
        client = _make_client()
        response = MagicMock(spec=nio.DownloadResponse)
        response.body = (
            b'{"msgtype":"m.text","body":"* Full edit wrapper","m.new_content":{"body":"Full edit body","msgtype":"m.text",'
            b'"io.mindroom.tool_trace":{"version":1,"events":[{"tool":"web_search"}]}}}'
        )
        client.download.return_value = response
        event_source = {
            "content": {
                "body": "* Preview edit",
                "msgtype": "m.text",
                "m.new_content": {
                    "body": "Preview edit...",
                    "msgtype": "m.file",
                    "info": {"mimetype": "application/json"},
                    "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
                    "url": "mxc://server/edit-json",
                },
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
            },
        }

        body, resolved_content = await extract_edit_body(event_source, client)

        assert body == "Full edit body"
        assert resolved_content == {
            "body": "Full edit body",
            "msgtype": "m.text",
            "io.mindroom.tool_trace": {"version": 1, "events": [{"tool": "web_search"}]},
        }

    @pytest.mark.asyncio
    async def test_extract_edit_body_prefers_canonical_stream_body(self) -> None:
        """Edit extraction should drop transient warmup suffixes when canonical stream text is present."""
        event_source = {
            "sender": "@mindroom_general:localhost",
            "content": {
                "body": "* hello",
                "msgtype": "m.text",
                "m.new_content": {
                    "body": "hello\n\n⏳ Preparing isolated worker...",
                    "msgtype": "m.text",
                    "io.mindroom.visible_body": "hello",
                },
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
            },
        }

        body, resolved_content = await extract_edit_body(
            event_source,
            trusted_sender_ids={"@mindroom_general:localhost"},
        )

        assert body == "hello"
        assert resolved_content == {
            "body": "hello",
            "msgtype": "m.text",
            "io.mindroom.visible_body": "hello",
        }

    @pytest.mark.asyncio
    async def test_extract_edit_body_ignores_untrusted_visible_body(self) -> None:
        """Edit extraction should not trust canonical-body overrides from arbitrary room senders."""
        event_source = {
            "sender": "@alice:localhost",
            "content": {
                "body": "* hello",
                "msgtype": "m.text",
                "m.new_content": {
                    "body": "hello\n\n⏳ Preparing isolated worker...",
                    "msgtype": "m.text",
                    "io.mindroom.visible_body": "hello",
                },
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
            },
        }

        body, resolved_content = await extract_edit_body(
            event_source,
            trusted_sender_ids={"@mindroom_general:localhost"},
        )

        assert body == "hello\n\n⏳ Preparing isolated worker..."
        assert resolved_content == {
            "body": "hello\n\n⏳ Preparing isolated worker...",
            "msgtype": "m.text",
            "io.mindroom.visible_body": "hello",
        }

    @pytest.mark.asyncio
    async def test_extract_edit_body_preserves_explicit_empty_string_body(self) -> None:
        """Edit extraction should keep explicit empty-string bodies instead of dropping the edit."""
        event_source = {
            "sender": "@mindroom_general:localhost",
            "content": {
                "body": "* Preview edit",
                "msgtype": "m.text",
                "m.new_content": {
                    "body": "",
                    "msgtype": "m.text",
                },
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
            },
        }

        body, resolved_content = await extract_edit_body(
            event_source,
            trusted_sender_ids={"@mindroom_general:localhost"},
        )

        assert body == ""
        assert resolved_content == {
            "body": "",
            "msgtype": "m.text",
        }


class TestExtractAndResolveMessage:
    """Tests for extracted read/thread payload formatting."""

    @pytest.mark.asyncio
    async def test_text_message_includes_msgtype(self) -> None:
        """Plain text messages should preserve their Matrix msgtype."""
        event = nio.RoomMessageText.from_dict(
            {
                "type": "m.room.message",
                "event_id": "$text",
                "sender": "@alice:localhost",
                "origin_server_ts": 1,
                "content": {"msgtype": "m.text", "body": "hello"},
            },
        )

        result = await extract_and_resolve_message(event)

        assert result == {
            "sender": "@alice:localhost",
            "body": "hello",
            "timestamp": 1,
            "event_id": "$text",
            "content": {"msgtype": "m.text", "body": "hello"},
            "msgtype": "m.text",
        }

    @pytest.mark.asyncio
    async def test_notice_message_includes_msgtype(self) -> None:
        """Notices should expose msgtype so callers can distinguish them from text."""
        event = nio.RoomMessageNotice.from_dict(
            {
                "type": "m.room.message",
                "event_id": "$notice",
                "sender": "@mindroom:localhost",
                "origin_server_ts": 2,
                "content": {"msgtype": "m.notice", "body": "Compacted 12 messages"},
            },
        )

        result = await extract_and_resolve_message(event)

        assert result == {
            "sender": "@mindroom:localhost",
            "body": "Compacted 12 messages",
            "timestamp": 2,
            "event_id": "$notice",
            "content": {"msgtype": "m.notice", "body": "Compacted 12 messages"},
            "msgtype": "m.notice",
        }

    @pytest.mark.asyncio
    async def test_extract_and_resolve_message_prefers_canonical_body_for_trusted_edit_event(self) -> None:
        """Trusted local agent edit events should resolve to canonical body text."""
        event = nio.RoomMessageText.from_dict(
            {
                "type": "m.room.message",
                "event_id": "$edit",
                "sender": "@mindroom_general:localhost",
                "origin_server_ts": 3,
                "content": {
                    "msgtype": "m.text",
                    "body": "* hello",
                    "m.new_content": {
                        "msgtype": "m.text",
                        "body": "hello\n\n⏳ Preparing isolated worker...",
                        "io.mindroom.visible_body": "hello",
                        STREAM_STATUS_KEY: "streaming",
                    },
                    "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
                },
            },
        )

        result = await extract_and_resolve_message(
            event,
            trusted_sender_ids={"@mindroom_general:localhost"},
        )

        assert result["body"] == "hello"

    @pytest.mark.asyncio
    async def test_extract_and_resolve_message_ignores_spoofed_visible_body(self) -> None:
        """Arbitrary inbound events should not override the real body via visible_body."""
        event = nio.RoomMessageText.from_dict(
            {
                "type": "m.room.message",
                "event_id": "$spoof",
                "sender": "@alice:localhost",
                "origin_server_ts": 4,
                "content": {
                    "msgtype": "m.text",
                    "body": "benign body",
                    "io.mindroom.visible_body": "spoofed body",
                },
            },
        )

        result = await extract_and_resolve_message(
            event,
            trusted_sender_ids={"@mindroom_general:localhost"},
        )

        assert result["body"] == "benign body"
