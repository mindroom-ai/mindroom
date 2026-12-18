"""Media ingress and dispatch payload assembly: images, audio, files, and attachment merging."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, call, patch

import nio
import pytest

from mindroom.attachments.storage import _attachment_id_for_event, register_local_attachment
from mindroom.coalescing.batch import CoalescingKey, PreparedTurn, RequesterCoalescingOwner
from mindroom.coalescing.gate import CoalescingGate
from mindroom.constants import (
    ATTACHMENT_IDS_KEY,
    FORK_CONTENT_KEY,
    SOURCE_KIND_KEY,
)
from mindroom.conversation_resolver import MessageContext
from mindroom.dispatch_callback_outcome import TurnDispatchOutcome
from mindroom.dispatch_handoff import PreparedIngress
from mindroom.dispatch_source import (
    VOICE_SOURCE_KIND,
)
from mindroom.history.types import HistoryScope
from mindroom.hooks.enrichment import strip_enrichment_blocks
from mindroom.hooks.types import EnrichmentItem
from mindroom.inbound_turn_normalizer import (
    DispatchPayload,
    DispatchPayloadWithAttachmentsRequest,
    TextNormalizationRequest,
    _VoiceNormalizationResult,
)
from mindroom.ingress_validation import IngressValidator
from mindroom.llm.media import Image
from mindroom.matrix.thread_history_result import ThreadHistoryResult
from mindroom.message_target import MessageTarget
from mindroom.teams.formation import TeamResolution
from mindroom.thread_utils import AgentResponseDecision
from mindroom.turn_policy import PreparedDispatch
from mindroom.turn_record import TurnRecord
from mindroom.turn_store import ClaimContended, TurnClaim
from tests.bot_helpers import (
    AgentBotTestBase,
    _agent_response_handled_turn,
    _assert_ready_voice_text_fallback,
    _attachment_record_stub,
    _hook_envelope,
    _make_matrix_client_mock,
    _MediaKind,
    _payload_media_for_kind,
    _register_payload_image_attachment,
    _register_payload_media_attachment,
    _replace_turn_policy_deps,
    _room_file_event,
    _room_image_event,
    _visible_message,
    _wrap_extracted_collaborators,
    assert_no_turn_answered,
    assert_turn_answered,
    make_mock_agent_user,
    make_test_agent_bot,
)
from tests.runtime_fixture_helpers import runtime_paths_for
from tests.support.turn_deps import replace_turn_deps
from tests.support.turn_inputs import drain_coalescing
from tests.support.turn_mocks import install_generate_response_mock, make_visible_message

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.coalescing.cleanup import ReadyPendingEvent
    from mindroom.coalescing.ingress_lanes import LaneSlot, ReceiptLaneKey
    from mindroom.matrix.users import AgentMatrixUser


@pytest.fixture
def mock_agent_user() -> AgentMatrixUser:
    """Mock agent user for testing."""
    return make_mock_agent_user()


def _assert_ready_voice_claim_handoff(ready_event: ReadyPendingEvent | None, lane_claim: TurnClaim | None) -> None:
    """Assert voice ingress hands its source claim to the lane, which the ready task never touches."""
    _assert_ready_voice_text_fallback(ready_event)
    assert ready_event is not None
    assert ready_event.pending_event.claim is None
    assert lane_claim is not None
    assert lane_claim.source_event_ids == {"$voice_event"}
    lane_claim.release()


def _synced_room(own_user_id: str) -> nio.MatrixRoom:
    room = nio.MatrixRoom("!test:localhost", own_user_id)
    room.add_member(own_user_id, None, None)
    room.members_synced = True
    return room


class TestAgentBot(AgentBotTestBase):
    """Bot behavior tests moved verbatim from tests/test_multi_agent_bot.py."""

    @pytest.mark.asyncio
    async def test_agent_bot_on_image_message_forwards_image_to_generate_response(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Image messages should reach response generation with an images payload."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        _wrap_extracted_collaborators(bot)
        bot.client = AsyncMock()

        generate_response = AsyncMock(return_value="$response")
        install_generate_response_mock(bot, generate_response)

        room = _synced_room(bot.matrix_id.full_id)

        event = _room_image_event(sender="@user:localhost", event_id="$img_event", body="photo.jpg")
        event.source = {"content": {"body": "photo.jpg"}}  # no filename → body is filename

        image = MagicMock()
        image.content = b"image-bytes"
        image.mime_type = "image/jpeg"
        attachment_id = _attachment_id_for_event("$img_event")
        attachment_record = MagicMock()
        attachment_record.attachment_id = attachment_id

        with (
            patch("mindroom.turn_policy.TurnPolicy.can_reply_to_sender_in_room", return_value=True),
            patch(
                "mindroom.turn_policy.decide_team_formation",
                new_callable=MagicMock,
                return_value=TeamResolution.none(),
            ),
            patch("mindroom.turn_policy.decide_agent_response", return_value=AgentResponseDecision(True)),
            patch("mindroom.inbound_turn_normalizer.download_image", new_callable=AsyncMock, return_value=image),
            patch(
                "mindroom.inbound_turn_normalizer.register_matrix_media_attachment",
                new_callable=AsyncMock,
                return_value=attachment_record,
            ),
            patch(
                "mindroom.inbound_turn_normalizer.resolve_scoped_attachments",
                return_value=[_attachment_record_stub(attachment_id)],
            ),
            patch(
                "mindroom.inbound_turn_normalizer.attachment_records_to_media",
                return_value=([], [image], [], []),
            ),
        ):
            await bot._on_media_message(room, event)
            await drain_coalescing(bot)

        generate_response.assert_awaited_once()
        generate_kwargs = generate_response.await_args.kwargs
        response_target = generate_kwargs["response_envelope"].target
        assert response_target.room_id == "!test:localhost"
        assert "Attachments sent with the current message" not in generate_kwargs["prompt"]
        assert generate_kwargs["model_prompt"] is not None
        assert "Attachments sent with the current message" in generate_kwargs["model_prompt"]
        assert attachment_id in generate_kwargs["model_prompt"]
        assert response_target.reply_to_event_id == "$img_event"
        assert response_target.resolved_thread_id == "$img_event"
        assert generate_kwargs["thread_history"] == ()
        assert response_target.source_thread_id is None
        assert generate_kwargs["user_id"] == "@user:localhost"
        media = generate_kwargs["media"]
        assert list(media.images) == [image]
        assert list(media.audio) == []
        assert list(media.files) == []
        assert list(media.videos) == []
        assert generate_kwargs["attachment_ids"] == [attachment_id]
        expected_handled_turn = _agent_response_handled_turn(
            agent_name=mock_agent_user.agent_name,
            room_id=room.room_id,
            event_id="$img_event",
            requester_id="@user:localhost",
            source_event_prompts={"$img_event": "[Attached image]"},
            has_media=True,
        )
        expected_handled_turn = replace(
            expected_handled_turn,
            conversation_target=MessageTarget.resolve(
                room_id=room.room_id,
                thread_id=None,
                reply_to_event_id="$img_event",
            ).with_thread_root("$img_event"),
        )
        await assert_turn_answered(bot, expected_handled_turn)

    @pytest.mark.asyncio
    async def test_media_dispatch_resolves_thread_key_before_enqueue(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Image/file media dispatch should fix its conversation key before enqueueing dispatch."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        room = _synced_room(bot.matrix_id.full_id)
        event = self._make_handler_event("image", sender="@user:localhost", event_id="$img_event")
        bot._conversation_resolver.coalescing_thread_id = AsyncMock(return_value=None)
        bot._turn_ingress._precheck_dispatch_event = AsyncMock(return_value=True)
        bot._turn_ingress._enqueue_for_dispatch = AsyncMock()

        await bot._turn_ingress.handle_media_event(room, event)

        bot._conversation_resolver.coalescing_thread_id.assert_awaited_once_with(room, event)
        bot._turn_ingress._enqueue_for_dispatch.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_audio_dispatch_resolves_thread_key_before_admit_and_defers_stt(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Audio dispatch should reserve receive order, then admit under a resolved key."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        room = _synced_room(bot.matrix_id.full_id)
        event = self._make_handler_event("voice", sender="@user:localhost", event_id="$voice_event")
        call_order: list[str] = []
        admitted_ready_task: asyncio.Task[ReadyPendingEvent | None] | None = None
        admitted_claim: TurnClaim | None = None
        release_stt = asyncio.Event()

        async def record_thread_id(_room: object, _event: object) -> str:
            call_order.append("coalescing_thread")
            return "$thread_root"

        original_enter_lane = bot._coalescing_gate.enter_lane

        def record_enter_lane(
            lane_key: ReceiptLaneKey,
            *,
            receipt_time: float | None = None,
            submission_id: str | None = None,
        ) -> LaneSlot:
            call_order.append("reserve")
            return original_enter_lane(lane_key, receipt_time=receipt_time, submission_id=submission_id)

        def record_submit(
            slot: LaneSlot,
            *,
            key: CoalescingKey,
            source_event_id: str | None,
            ready_task: asyncio.Task[ReadyPendingEvent | None] | None = None,
            claim: TurnClaim | None = None,
            **_ignored: object,
        ) -> None:
            assert ready_task is not None
            nonlocal admitted_ready_task, admitted_claim
            call_order.append("admit")
            assert key == CoalescingKey("!test:localhost", "$thread_root", RequesterCoalescingOwner("@user:localhost"))
            assert source_event_id == "$voice_event"
            assert slot.released is False
            admitted_ready_task = ready_task
            admitted_claim = claim

        async def record_voice_normalization(*_args: object, **_kwargs: object) -> None:
            call_order.append("normalize")
            await release_stt.wait()

        bot._conversation_resolver.coalescing_thread_id = AsyncMock(side_effect=record_thread_id)
        bot._turn_ingress._precheck_dispatch_event = AsyncMock(return_value=True)
        bot._turn_ingress._enqueue_for_dispatch = AsyncMock()
        bot._coalescing_gate.enter_lane = MagicMock(side_effect=record_enter_lane)
        bot._coalescing_gate.submit_lane_slot = mock_submit = MagicMock(side_effect=record_submit)

        with patch(
            "mindroom.inbound_turn_normalizer.InboundTurnNormalizer.prepare_voice_event",
            new=AsyncMock(side_effect=record_voice_normalization),
        ):
            await bot._turn_ingress.handle_media_event(room, event)
            mock_submit.assert_called_once()
            assert call_order == ["reserve", "coalescing_thread", "admit"]
            assert admitted_ready_task is not None
            release_stt.set()
            ready_event = await admitted_ready_task
        admitted_slot = mock_submit.call_args.args[0]
        bot._coalescing_gate.release_lane_slot(admitted_slot)
        await asyncio.wait_for(admitted_slot.settled.wait(), timeout=1.0)
        _assert_ready_voice_claim_handoff(ready_event, admitted_claim)
        assert call_order == ["reserve", "coalescing_thread", "admit", "normalize"]
        bot._conversation_resolver.coalescing_thread_id.assert_awaited_once_with(
            room,
            event,
        )

    @pytest.mark.asyncio
    async def test_media_ingress_claims_source_before_async_thread_resolution(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A media replay cannot repeat thread resolution while the first delivery owns the turn."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        room = _synced_room(bot.matrix_id.full_id)
        event = _room_image_event(sender="@user:localhost", event_id="$image_event", body="photo.jpg")
        resolution_started = asyncio.Event()

        async def block_thread_resolution(*_args: object, **_kwargs: object) -> None:
            resolution_started.set()
            await asyncio.Event().wait()

        ingress = MagicMock(spec=IngressValidator, wraps=bot._ingress_validator)
        ingress.deps = bot._ingress_validator.deps
        ingress.precheck_event.return_value = True
        resolver = MagicMock(wraps=bot._conversation_resolver)
        resolver.coalescing_thread_id = AsyncMock(side_effect=block_thread_resolution)
        replace_turn_deps(bot, ingress=ingress, resolver=resolver)
        first = asyncio.create_task(bot._turn_ingress.handle_media_event(room, event))

        await resolution_started.wait()
        competing_claim = TurnRecord.create([event.event_id], completed=False)
        assert isinstance(await bot._turn_ingress.deps.turn_store.claim(competing_claim), ClaimContended)

        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

        claim = await bot._turn_ingress.deps.turn_store.claim(competing_claim)
        assert isinstance(claim, TurnClaim)
        claim.release()

    @pytest.mark.asyncio
    async def test_media_ingress_defers_to_a_competing_claim_without_resolving_media(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A redelivery a live owner holds defers at once, stays owned, and returns to the journal when that owner ends."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        room = _synced_room(bot.matrix_id.full_id)
        event = _room_image_event(sender="@user:localhost", event_id="$image_event", body="photo.jpg")

        ingress = MagicMock(spec=IngressValidator, wraps=bot._ingress_validator)
        ingress.deps = bot._ingress_validator.deps
        ingress.precheck_event.return_value = True
        resolver = MagicMock(wraps=bot._conversation_resolver)
        resolver.coalescing_thread_id = AsyncMock()
        retry_turn_sources = MagicMock()
        replace_turn_deps(bot, ingress=ingress, resolver=resolver, retry_dispatch_sources=retry_turn_sources)
        active_claim = await bot._turn_ingress.deps.turn_store.claim(
            TurnRecord.create([event.event_id], completed=False),
        )
        assert isinstance(active_claim, TurnClaim)

        assert await bot._turn_ingress.handle_media_event(room, event) is TurnDispatchOutcome.DEFERRED
        resolver.coalescing_thread_id.assert_not_awaited()
        assert bot._turn_ingress.deps.turn_store.has_live_turn_claim(event.event_id)
        retry_turn_sources.assert_not_called()
        active_claim.release()

        retry_turn_sources.assert_called_once_with(room.room_id, (event.event_id,))
        assert not bot._turn_ingress.deps.turn_store.has_live_turn_claim(event.event_id)

    @pytest.mark.asyncio
    async def test_media_ingress_leaves_source_claimable_when_lane_reservation_fails(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A lane reservation that fails comes before the claim, so the source stays retryable."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        room = _synced_room(bot.matrix_id.full_id)
        event = _room_image_event(sender="@user:localhost", event_id="$image_event", body="photo.jpg")
        competing_claim = TurnRecord.create([event.event_id], completed=False)

        ingress = MagicMock(spec=IngressValidator, wraps=bot._ingress_validator)
        ingress.deps = bot._ingress_validator.deps
        ingress.precheck_event.return_value = True
        gate = MagicMock(spec=CoalescingGate, wraps=bot._coalescing_gate)

        def reject_lane_reservation(*_args: object, **_kwargs: object) -> None:
            assert not bot._turn_store.has_live_turn_claim(event.event_id)
            msg = "lane unavailable"
            raise RuntimeError(msg)

        gate.enter_lane.side_effect = reject_lane_reservation
        replace_turn_deps(bot, ingress=ingress, coalescing_gate=gate)

        with pytest.raises(RuntimeError, match="lane unavailable"):
            await bot._turn_ingress.handle_media_event(room, event)

        claim = await bot._turn_ingress.deps.turn_store.claim(competing_claim)
        assert isinstance(claim, TurnClaim)
        claim.release()

    @pytest.mark.asyncio
    async def test_audio_dispatch_releases_receive_order_when_target_resolution_is_cancelled(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Cancelled pre-admission audio resolution must not leave gate work behind."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        room = _synced_room(bot.matrix_id.full_id)
        event = self._make_handler_event("voice", sender="@user:localhost", event_id="$voice_event")
        bot._turn_ingress._precheck_dispatch_event = AsyncMock(return_value=True)
        bot._turn_ingress.deps.resolver.coalescing_thread_id = AsyncMock(side_effect=asyncio.CancelledError)

        with pytest.raises(asyncio.CancelledError):
            await bot._turn_ingress.handle_media_event(room, event)

        await asyncio.wait_for(bot._coalescing_gate.drain_all(), timeout=1.0)
        assert bot._coalescing_gate.lanes.all_settled()

    @pytest.mark.asyncio
    async def test_text_reserves_receive_order_before_thread_lookup(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """An earlier text message must not be overtaken by a later voice message."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        room = MagicMock()
        room.room_id = "!test:localhost"
        text_event = self._make_handler_event("message", sender="@user:localhost", event_id="$typed")
        text_event.body = "typed first"
        text_event.source = {
            "event_id": "$typed",
            "sender": "@user:localhost",
            "origin_server_ts": 1234567890,
            "room_id": room.room_id,
            "type": "m.room.message",
            "content": {"msgtype": "m.text", "body": "typed first"},
        }
        voice_event = self._make_handler_event("voice", sender="@user:localhost", event_id="$voice")
        text_lookup_started = asyncio.Event()
        release_text_lookup = asyncio.Event()
        dispatches: list[list[str]] = []

        async def coalescing_thread_id(_room: nio.MatrixRoom, event: nio.Event) -> str | None:
            if event.event_id == "$typed":
                text_lookup_started.set()
                await release_text_lookup.wait()
            return "$thread-root"

        async def dispatch_batch(batch: PreparedTurn) -> None:
            dispatches.append(list(batch.handled_turn.source_event_ids))

        bot._coalescing_gate = CoalescingGate(
            dispatch_turn=dispatch_batch,
            debounce_seconds=lambda: 0.01,
            is_shutting_down=lambda: False,
        )
        replace_turn_deps(bot, coalescing_gate=bot._coalescing_gate)
        bot._turn_ingress.deps.resolver.coalescing_thread_id = AsyncMock(side_effect=coalescing_thread_id)
        prepare_voice = AsyncMock(
            return_value=_VoiceNormalizationResult(
                event=PreparedIngress(
                    sender="@user:localhost",
                    event_id="$voice",
                    body="voice second",
                    source={
                        "content": {
                            "body": "voice second",
                            "m.relates_to": {"rel_type": "m.thread", "event_id": "$thread-root"},
                            SOURCE_KIND_KEY: VOICE_SOURCE_KIND,
                        },
                    },
                    payload_trusted=True,
                ),
            ),
        )

        with (
            patch("mindroom.inbound_turn_normalizer.InboundTurnNormalizer.prepare_voice_event", new=prepare_voice),
            patch(
                "mindroom.inbound_turn_normalizer.InboundTurnNormalizer.resolve_text_event",
                new=AsyncMock(
                    return_value=PreparedIngress(
                        sender="@user:localhost",
                        event_id="$typed",
                        body="typed first",
                        source=text_event.source,
                        server_timestamp=1234567890,
                    ),
                ),
            ),
        ):
            text_task = asyncio.create_task(bot._turn_ingress.handle_text_event(room, text_event))
            # The later voice message arrives while the text's thread lookup blocks.
            await text_lookup_started.wait()
            await bot._turn_ingress.handle_media_event(room, voice_event)
            await asyncio.sleep(0.03)

            assert dispatches == []

            release_text_lookup.set()
            await text_task
            await bot._coalescing_gate.drain_all()

        assert dispatches == [["$typed", "$voice"]]

    @pytest.mark.asyncio
    async def test_media_reserves_receive_order_before_thread_lookup(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """An earlier non-audio media event must reserve before thread lookup can block."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        room = MagicMock()
        room.room_id = "!test:localhost"
        image_event = self._make_handler_event("image", sender="@user:localhost", event_id="$image")
        text_event = self._make_handler_event("message", sender="@user:localhost", event_id="$typed")
        text_event.body = "typed second"
        text_event.source = {
            "event_id": "$typed",
            "sender": "@user:localhost",
            "origin_server_ts": 1234567891,
            "room_id": room.room_id,
            "type": "m.room.message",
            "content": {"msgtype": "m.text", "body": "typed second"},
        }
        media_lookup_started = asyncio.Event()
        release_media_lookup = asyncio.Event()
        dispatches: list[list[str]] = []

        async def coalescing_thread_id(_room: nio.MatrixRoom, event: nio.Event) -> str | None:
            if event.event_id == "$image":
                media_lookup_started.set()
                await release_media_lookup.wait()
            return "$thread-root"

        async def dispatch_batch(batch: PreparedTurn) -> None:
            dispatches.append(list(batch.handled_turn.source_event_ids))

        bot._coalescing_gate = CoalescingGate(
            dispatch_turn=dispatch_batch,
            debounce_seconds=lambda: 0.01,
            is_shutting_down=lambda: False,
        )
        replace_turn_deps(bot, coalescing_gate=bot._coalescing_gate)
        bot._turn_ingress.deps.resolver.coalescing_thread_id = AsyncMock(side_effect=coalescing_thread_id)

        with (
            patch(
                "mindroom.inbound_turn_normalizer.InboundTurnNormalizer.resolve_text_event",
                new=AsyncMock(
                    return_value=PreparedIngress(
                        sender="@user:localhost",
                        event_id="$typed",
                        body="typed second",
                        source=text_event.source,
                        server_timestamp=1234567891,
                    ),
                ),
            ),
        ):
            media_task = asyncio.create_task(bot._turn_ingress.handle_media_event(room, image_event))
            # The later text arrives while the image's thread lookup blocks.
            await media_lookup_started.wait()
            await bot._turn_ingress.handle_text_event(room, text_event)
            await asyncio.sleep(0.03)

            assert dispatches == []

            release_media_lookup.set()
            await media_task
            await bot._coalescing_gate.drain_all()

        assert dispatches == [["$image", "$typed"]]

    @pytest.mark.asyncio
    async def test_file_sidecar_preview_reserves_receive_order_before_preview_normalization(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """An earlier file sidecar text preview must reserve before preview normalization can block."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        room = MagicMock()
        room.room_id = "!test:localhost"
        sidecar_event = self._make_handler_event("file", sender="@user:localhost", event_id="$sidecar")
        sidecar_event.source["content"]["io.mindroom.long_text"] = {
            "version": 2,
            "encoding": "matrix_event_content_json",
        }
        sidecar_event.source["content"]["info"] = {"mimetype": "application/json"}
        text_event = self._make_handler_event("message", sender="@user:localhost", event_id="$typed")
        text_event.body = "typed second"
        text_event.source = {
            "event_id": "$typed",
            "sender": "@user:localhost",
            "origin_server_ts": 1234567891,
            "room_id": room.room_id,
            "type": "m.room.message",
            "content": {"msgtype": "m.text", "body": "typed second"},
        }
        prepared_sidecar = PreparedIngress(
            sender="@user:localhost",
            event_id="$sidecar",
            body="sidecar first",
            source={
                "event_id": "$sidecar",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "room_id": room.room_id,
                "type": "m.room.message",
                "content": {"msgtype": "m.text", "body": "sidecar first"},
            },
            server_timestamp=1234567890,
        )
        preview_normalization_started = asyncio.Event()
        release_preview_normalization = asyncio.Event()
        dispatches: list[list[str]] = []

        typed = PreparedIngress(
            sender="@user:localhost",
            event_id="$typed",
            body="typed second",
            source=text_event.source,
            server_timestamp=1234567891,
        )

        async def resolve_text_event(request: TextNormalizationRequest) -> PreparedIngress:
            if request.event.event_id != sidecar_event.event_id:
                return typed
            preview_normalization_started.set()
            await release_preview_normalization.wait()
            return prepared_sidecar

        async def dispatch_batch(batch: PreparedTurn) -> None:
            dispatches.append(list(batch.handled_turn.source_event_ids))

        bot._coalescing_gate = CoalescingGate(
            dispatch_turn=dispatch_batch,
            debounce_seconds=lambda: 0.01,
            is_shutting_down=lambda: False,
        )
        replace_turn_deps(bot, coalescing_gate=bot._coalescing_gate)
        bot._turn_ingress.deps.resolver.coalescing_thread_id = AsyncMock(return_value="$thread-root")

        with patch(
            "mindroom.inbound_turn_normalizer.InboundTurnNormalizer.resolve_text_event",
            new=AsyncMock(side_effect=resolve_text_event),
        ):
            sidecar_task = asyncio.create_task(bot._turn_ingress.handle_media_event(room, sidecar_event))
            # The later text arrives while the sidecar's preview normalization blocks.
            await preview_normalization_started.wait()
            await bot._turn_ingress.handle_text_event(room, text_event)
            await asyncio.sleep(0.03)

            assert dispatches == []

            release_preview_normalization.set()
            await sidecar_task
            await bot._coalescing_gate.drain_all()

        assert dispatches == [["$sidecar", "$typed"]]

    @pytest.mark.asyncio
    async def test_media_message_merges_thread_history_attachment_ids(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Media turns should include attachment IDs already referenced in thread history."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        _wrap_extracted_collaborators(bot)
        bot.client = AsyncMock()

        history_attachment_id = "att_prev_image"
        current_attachment_id = _attachment_id_for_event("$img_event_history")

        routed_history = ThreadHistoryResult(
            [
                _visible_message(
                    sender="@user:localhost",
                    event_id="$routed_prev",
                    content={ATTACHMENT_IDS_KEY: [history_attachment_id]},
                ),
            ],
            is_full_history=True,
        )
        bot._conversation_resolver.extract_dispatch_context = AsyncMock(
            return_value=MessageContext(
                am_i_mentioned=False,
                is_thread=True,
                thread_id="$thread_root",
                thread_history=routed_history,
                mentioned_agents=[],
                has_non_agent_mentions=False,
            ),
        )
        generate_response = AsyncMock(return_value="$response")
        install_generate_response_mock(bot, generate_response)
        _replace_turn_policy_deps(bot, resolver=bot._conversation_resolver)

        room = _synced_room(bot.matrix_id.full_id)

        event = _room_image_event(sender="@user:localhost", event_id="$img_event_history", body="photo.png")
        event.source = {
            "content": {
                "body": "photo.png",
                "m.relates_to": {"rel_type": "m.thread", "event_id": "$thread_root"},
            },
        }

        image = MagicMock()
        image.content = b"\x89PNG\r\n\x1a\npayload"
        image.mime_type = "image/png"
        attachment_record = MagicMock()
        attachment_record.attachment_id = current_attachment_id

        with (
            patch("mindroom.turn_policy.TurnPolicy.can_reply_to_sender_in_room", return_value=True),
            patch(
                "mindroom.turn_policy.decide_team_formation",
                new_callable=MagicMock,
                return_value=TeamResolution.none(),
            ),
            patch("mindroom.turn_policy.decide_agent_response", return_value=AgentResponseDecision(True)),
            patch("mindroom.inbound_turn_normalizer.download_image", new_callable=AsyncMock, return_value=image),
            patch(
                "mindroom.inbound_turn_normalizer.register_matrix_media_attachment",
                new_callable=AsyncMock,
                return_value=attachment_record,
            ),
            patch(
                "mindroom.inbound_turn_normalizer.resolve_thread_attachment_ids",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch(
                "mindroom.inbound_turn_normalizer.resolve_scoped_attachments",
                return_value=[
                    _attachment_record_stub(current_attachment_id),
                    _attachment_record_stub(history_attachment_id),
                ],
            ) as mock_resolve_media,
            patch(
                "mindroom.inbound_turn_normalizer.attachment_records_to_media",
                return_value=([], [image], [], []),
            ) as mock_records_to_media,
        ):
            await bot._on_media_message(room, event)
            await drain_coalescing(bot)

        assert mock_resolve_media.call_args_list == [
            call(
                bot.storage_path,
                [current_attachment_id, history_attachment_id],
                room_id="!test:localhost",
                thread_id="$thread_root",
                parent_scopes=frozenset(),
            ),
        ]
        # Only current-turn records convert to inline media; history records
        # remain available by attachment ID.
        converted_records = mock_records_to_media.call_args.args[0]
        assert [record.attachment_id for record in converted_records] == [current_attachment_id]

        generate_response.assert_awaited_once()
        generate_kwargs = generate_response.await_args.kwargs
        assert generate_kwargs["attachment_ids"] == [current_attachment_id, history_attachment_id]
        assert current_attachment_id not in generate_kwargs["prompt"]
        assert history_attachment_id not in generate_kwargs["prompt"]
        assert generate_kwargs["model_prompt"] is not None
        model_prompt = generate_kwargs["model_prompt"]
        assert "Attachments sent with the current message" in model_prompt
        assert strip_enrichment_blocks(model_prompt) == ""
        assert current_attachment_id in model_prompt
        assert history_attachment_id not in model_prompt
        await assert_turn_answered(
            bot,
            _agent_response_handled_turn(
                agent_name=mock_agent_user.agent_name,
                room_id=room.room_id,
                event_id="$img_event_history",
                thread_id="$thread_root",
                requester_id="@user:localhost",
                source_event_prompts={"$img_event_history": "[Attached image]"},
                has_media=True,
            ),
        )

    @pytest.mark.parametrize("kind", ["audio", "image", "file", "video"])
    @pytest.mark.asyncio
    async def test_dispatch_payload_media_is_current_turn_only(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
        kind: _MediaKind,
    ) -> None:
        """Inline media carries only current-turn attachments while IDs stay thread/history-scoped."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        current_attachment_id = f"att_current_{kind}"
        thread_attachment_id = f"att_thread_{kind}"
        history_attachment_id = f"att_history_{kind}"
        same_content = b"same media bytes"
        current_path = _register_payload_media_attachment(
            bot.storage_path,
            kind=kind,
            attachment_id=current_attachment_id,
            filename=f"current-{kind}.bin",
            content=same_content,
        )
        _register_payload_media_attachment(
            bot.storage_path,
            kind=kind,
            attachment_id=thread_attachment_id,
            filename=f"thread-{kind}.bin",
            content=same_content,
        )
        _register_payload_media_attachment(
            bot.storage_path,
            kind=kind,
            attachment_id=history_attachment_id,
            filename=f"history-{kind}.bin",
            content=same_content,
        )
        thread_history = [
            _visible_message(
                sender="@user:localhost",
                event_id="$history",
                content={ATTACHMENT_IDS_KEY: [history_attachment_id]},
            ),
        ]

        with patch(
            "mindroom.inbound_turn_normalizer.resolve_thread_attachment_ids",
            new_callable=AsyncMock,
            return_value=[thread_attachment_id],
        ):
            payload = await bot._inbound_turn_normalizer.build_dispatch_payload_with_attachments(
                DispatchPayloadWithAttachmentsRequest(
                    room_id="!test:localhost",
                    prompt="describe this",
                    current_attachment_ids=[current_attachment_id],
                    thread_id="$thread",
                    media_thread_id="$thread",
                    thread_history=thread_history,
                ),
            )

        inline_media = _payload_media_for_kind(payload, kind)
        assert len(inline_media) == 1
        assert inline_media[0].id == current_attachment_id
        assert inline_media[0].filepath == current_path
        assert payload.attachment_ids == [current_attachment_id, thread_attachment_id, history_attachment_id]

    @pytest.mark.asyncio
    async def test_dispatch_payload_keeps_history_media_off_current_turn(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Thread and history attachments stay ID-only instead of joining the current turn."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        current_attachment_id = "att_current_image"
        thread_attachment_id = "att_thread_image"
        history_attachment_id = "att_history_image"
        current_path = _register_payload_image_attachment(
            bot.storage_path,
            attachment_id=current_attachment_id,
            filename="current.png",
        )
        _register_payload_image_attachment(
            bot.storage_path,
            attachment_id=thread_attachment_id,
            filename="thread.png",
        )
        _register_payload_image_attachment(
            bot.storage_path,
            attachment_id=history_attachment_id,
            filename="history.png",
        )
        thread_history = [
            _visible_message(
                sender="@user:localhost",
                event_id="$history",
                content={ATTACHMENT_IDS_KEY: [history_attachment_id]},
            ),
        ]

        with patch(
            "mindroom.inbound_turn_normalizer.resolve_thread_attachment_ids",
            new_callable=AsyncMock,
            return_value=[thread_attachment_id],
        ):
            payload = await bot._inbound_turn_normalizer.build_dispatch_payload_with_attachments(
                DispatchPayloadWithAttachmentsRequest(
                    room_id="!test:localhost",
                    prompt="describe these",
                    current_attachment_ids=[current_attachment_id],
                    thread_id="$thread",
                    media_thread_id="$thread",
                    thread_history=thread_history,
                ),
            )

        inline_image_paths = [image.filepath for image in payload.media.images]
        assert inline_image_paths == [current_path]
        assert payload.attachment_ids == [current_attachment_id, thread_attachment_id, history_attachment_id]

    @pytest.mark.asyncio
    async def test_dispatch_payload_takes_an_edited_thread_root_media_from_history(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """An edited root's original media is not added beside the edited revision's media."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        original_content = {"msgtype": "m.image", "body": "old.png", "url": "mxc://localhost/old"}
        bot.client.room_get_event = AsyncMock(
            return_value=nio.RoomGetEventResponse.from_dict(
                {
                    "event_id": "$thread",
                    "sender": "@user:localhost",
                    "origin_server_ts": 1000,
                    "type": "m.room.message",
                    "room_id": "!test:localhost",
                    "content": original_content,
                },
            ),
        )
        _register_payload_image_attachment(
            bot.storage_path,
            attachment_id=_attachment_id_for_event("$thread"),
            filename="old.png",
        )
        revision_attachment_id = _attachment_id_for_event("$root-edit")
        _register_payload_image_attachment(bot.storage_path, attachment_id=revision_attachment_id, filename="new.png")
        root = _visible_message(sender="@user:localhost", event_id="$thread", content=original_content)
        root.apply_edit(
            body="new.png",
            timestamp=1,
            latest_event_id="$root-edit",
            content={"msgtype": "m.image", "body": "new.png", "url": "mxc://localhost/new"},
        )

        payload = await bot._inbound_turn_normalizer.build_dispatch_payload_with_attachments(
            DispatchPayloadWithAttachmentsRequest(
                room_id="!test:localhost",
                prompt="describe this",
                current_attachment_ids=[],
                thread_id="$thread",
                media_thread_id="$thread",
                thread_history=[root],
            ),
        )

        assert payload.attachment_ids == [revision_attachment_id]

    @pytest.mark.asyncio
    async def test_dispatch_payload_inherits_a_fork_prefix_attachments_from_the_parent_thread(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A fork's turn can use what its parent's prefix carries, registered under the parent, and nothing else."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        _register_payload_image_attachment(
            bot.storage_path,
            attachment_id="att_parent",
            filename="parent.png",
            thread_id="$parent",
        )
        parent_image_id = _attachment_id_for_event("$parent-image")
        _register_payload_image_attachment(
            bot.storage_path,
            attachment_id=parent_image_id,
            filename="raw.png",
            thread_id="$parent",
        )
        _register_payload_image_attachment(
            bot.storage_path,
            attachment_id="att_other",
            filename="other.png",
            thread_id="$other",
        )
        image_content = {"msgtype": "m.image", "body": "raw.png", "url": "mxc://localhost/raw"}
        thread_history = [
            make_visible_message(event_id="$parent", body="question"),
            make_visible_message(event_id="$parent-image", thread_id="$parent", content=image_content),
            make_visible_message(
                event_id="$parent-answer",
                thread_id="$parent",
                content={"body": "answer", ATTACHMENT_IDS_KEY: ["att_parent", "att_other"]},
            ),
            make_visible_message(
                event_id="$thread",
                content={"body": "go on", FORK_CONTENT_KEY: {"thread_id": "$parent", "event_id": "$parent-answer"}},
            ),
        ]

        payload = await bot._inbound_turn_normalizer.build_dispatch_payload_with_attachments(
            DispatchPayloadWithAttachmentsRequest(
                room_id="!test:localhost",
                prompt="compare them",
                current_attachment_ids=[],
                thread_id="$thread",
                media_thread_id="$thread",
                thread_history=thread_history,
            ),
        )

        assert payload.attachment_ids == ["att_parent", parent_image_id]
        bot.client.download.assert_not_called()

    @pytest.mark.asyncio
    async def test_dispatch_payload_inherits_cross_room_fork_attachments_preserving_source_room_id(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Cross-room parent media registers under its true source room and excludes post-cut/unrelated IDs."""
        from mindroom.attachments.storage import load_attachment  # noqa: PLC0415

        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
        bot.client.download = AsyncMock(
            return_value=nio.MemoryDownloadResponse(
                body=png_bytes,
                content_type="image/png",
                filename="fresh.png",
            ),
        )
        _register_payload_image_attachment(
            bot.storage_path,
            attachment_id="att_src_existing",
            filename="existing.png",
            room_id="!source:localhost",
            thread_id="$parent",
        )
        _register_payload_image_attachment(
            bot.storage_path,
            attachment_id="att_src_after_cut",
            filename="secret-after-cut.png",
            room_id="!source:localhost",
            thread_id="$parent",
        )
        _register_payload_image_attachment(
            bot.storage_path,
            attachment_id="att_other_room",
            filename="other.png",
            room_id="!unrelated:localhost",
            thread_id="$other",
        )
        fresh_image_id = _attachment_id_for_event("$src-image")
        image_content = {"msgtype": "m.image", "body": "fresh.png", "url": "mxc://localhost/fresh"}
        thread_history = [
            make_visible_message(event_id="$parent", body="source question", room_id="!source:localhost"),
            make_visible_message(
                event_id="$src-image",
                thread_id="$parent",
                content=image_content,
                room_id="!source:localhost",
            ),
            make_visible_message(
                event_id="$src-answer",
                thread_id="$parent",
                content={"body": "source answer", ATTACHMENT_IDS_KEY: ["att_src_existing", "att_other_room"]},
                room_id="!source:localhost",
            ),
            make_visible_message(
                event_id="$thread",
                content={
                    "body": "continue in target",
                    ATTACHMENT_IDS_KEY: ["att_src_after_cut"],
                    FORK_CONTENT_KEY: {
                        "room_id": "!source:localhost",
                        "thread_id": "$parent",
                        "event_id": "$src-answer",
                    },
                },
            ),
        ]

        payload = await bot._inbound_turn_normalizer.build_dispatch_payload_with_attachments(
            DispatchPayloadWithAttachmentsRequest(
                room_id="!test:localhost",
                prompt="compare them",
                current_attachment_ids=["att_src_after_cut"],
                thread_id="$thread",
                media_thread_id="$thread",
                thread_history=thread_history,
            ),
        )

        assert payload.attachment_ids == ["att_src_existing", fresh_image_id]
        existing_record = load_attachment(bot.storage_path, "att_src_existing")
        fresh_record = load_attachment(bot.storage_path, fresh_image_id)
        assert existing_record is not None
        assert (existing_record.room_id, existing_record.thread_id) == ("!source:localhost", "$parent")
        assert fresh_record is not None
        assert (fresh_record.room_id, fresh_record.thread_id) == ("!source:localhost", "$parent")

    @pytest.mark.asyncio
    async def test_cross_room_fork_cut_at_parent_audio_before_transcript_echo_resolves_and_matches_annotations(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Cutting a fork at an m.audio event before its transcript echo includes the audio ID for both annotations and get_attachment."""
        from mindroom.attachments.storage import (  # noqa: PLC0415
            attachment_records_for_visible_message,
            register_audio_attachment,
        )
        from mindroom.custom_tools.attachments import AttachmentTools  # noqa: PLC0415
        from mindroom.matrix.thread_forks import fork_parent_scopes  # noqa: PLC0415
        from mindroom.tool_system.runtime_context import tool_runtime_context  # noqa: PLC0415
        from mindroom.tool_system.tool_function import ToolValue  # noqa: PLC0415
        from tests.authorization_helpers import make_test_tool_runtime_context  # noqa: PLC0415

        config = self._config_for_storage(tmp_path)
        paths = runtime_paths_for(config)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=paths)
        bot.client = _make_matrix_client_mock()

        in_cut_audio = await register_audio_attachment(
            bot.storage_path,
            event_id="$src-audio",
            audio_bytes=b"ID3 in-cut audio",
            mime_type="audio/mpeg",
            room_id="!source:localhost",
            thread_id="$parent",
            sender="@user:localhost",
            filename="voice.mp3",
        )
        post_cut_audio = await register_audio_attachment(
            bot.storage_path,
            event_id="$src-audio-after-cut",
            audio_bytes=b"ID3 post-cut audio",
            mime_type="audio/mpeg",
            room_id="!source:localhost",
            thread_id="$parent",
            sender="@user:localhost",
            filename="after.mp3",
        )
        assert in_cut_audio is not None
        assert post_cut_audio is not None

        audio_msg = make_visible_message(
            event_id="$src-audio",
            thread_id="$parent",
            content={"msgtype": "m.audio", "body": "voice.mp3", "url": "mxc://localhost/voice"},
            room_id="!source:localhost",
        )
        thread_history = [
            make_visible_message(event_id="$parent", body="source root", room_id="!source:localhost"),
            audio_msg,
            make_visible_message(
                event_id="$thread",
                content={
                    "body": "forked right at the voice message",
                    FORK_CONTENT_KEY: {
                        "room_id": "!source:localhost",
                        "thread_id": "$parent",
                        "event_id": "$src-audio",
                    },
                },
            ),
        ]

        payload = await bot._inbound_turn_normalizer.build_dispatch_payload_with_attachments(
            DispatchPayloadWithAttachmentsRequest(
                room_id="!test:localhost",
                prompt="transcribe that",
                current_attachment_ids=[post_cut_audio.attachment_id],
                thread_id="$thread",
                media_thread_id="$thread",
                thread_history=thread_history,
            ),
        )

        # Annotations and resolved turn attachment IDs agree on the exact in-cut audio ID and exclude post-cut audio.
        annotated = attachment_records_for_visible_message(
            bot.storage_path,
            audio_msg,
            room_id="!source:localhost",
        )
        assert [record.attachment_id for record in annotated] == [in_cut_audio.attachment_id]
        assert payload.attachment_ids == [in_cut_audio.attachment_id]

        # get_attachment(..., view=True) succeeds for the resolved in-cut audio attachment.
        scopes = fork_parent_scopes(thread_history, "$thread", room_id="!test:localhost")
        assert scopes == frozenset({("!source:localhost", "$parent")})
        tool_ctx = make_test_tool_runtime_context(
            agent_name=mock_agent_user.agent_name,
            target=MessageTarget.resolve("!test:localhost", "$thread", "$thread"),
            requester_id="@user:localhost",
            client=bot.client,
            config=config,
            runtime_paths=paths,
            relations=MagicMock(),
            conversation_reader=AsyncMock(),
            storage_path=bot.storage_path,
            attachment_ids=tuple(payload.attachment_ids),
            fork_parent_scopes=scopes,
        )
        with tool_runtime_context(tool_ctx):
            viewed = await AttachmentTools().attachment("get", attachment_id=in_cut_audio.attachment_id, view=True)
        assert isinstance(viewed, ToolValue)
        assert len(viewed.audios) == 1
        assert viewed.audios[0].content == b"ID3 in-cut audio"

    @pytest.mark.asyncio
    async def test_dispatch_payload_inline_media_empty_when_no_attachments(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Payloads without attachments should have empty inline media and no tool-visible IDs."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()

        payload = await bot._inbound_turn_normalizer.build_dispatch_payload_with_attachments(
            DispatchPayloadWithAttachmentsRequest(
                room_id="!test:localhost",
                prompt="check in",
                current_attachment_ids=[],
                thread_id=None,
                media_thread_id=None,
                thread_history=[],
            ),
        )

        assert payload.media.images == ()
        assert payload.media.audio == ()
        assert payload.media.files == ()
        assert payload.media.videos == ()
        assert payload.attachment_ids is None

    @pytest.mark.asyncio
    async def test_dispatch_payload_fallback_images_preserved(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Fallback images should still populate inline media when no current IDs resolve."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        fallback_image = Image(content=b"\x89PNG\r\n\x1a\nfallback", mime_type="image/png")

        payload = await bot._inbound_turn_normalizer.build_dispatch_payload_with_attachments(
            DispatchPayloadWithAttachmentsRequest(
                room_id="!test:localhost",
                prompt="describe fallback",
                current_attachment_ids=[],
                thread_id=None,
                media_thread_id=None,
                thread_history=[],
                fallback_images=[fallback_image],
            ),
        )

        assert list(payload.media.images) == [fallback_image]
        assert payload.media.audio == ()
        assert payload.media.files == ()
        assert payload.media.videos == ()
        assert payload.attachment_ids is None

    @pytest.mark.asyncio
    async def test_build_dispatch_payload_merges_fallback_images_with_registered_attachments(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Fallback image bytes should be appended instead of discarded when some registrations succeed."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        stored_image = Image(content=b"\x89PNG\r\n\x1a\nstored", mime_type="image/png")
        fallback_image = Image(content=b"\x89PNG\r\n\x1a\nfallback", mime_type="image/png")

        with (
            patch(
                "mindroom.inbound_turn_normalizer.resolve_thread_attachment_ids",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch(
                "mindroom.inbound_turn_normalizer.resolve_scoped_attachments",
                return_value=[_attachment_record_stub("att_image")],
            ),
            patch(
                "mindroom.inbound_turn_normalizer.attachment_records_to_media",
                return_value=([], [stored_image], [], []),
            ),
        ):
            payload = await bot._inbound_turn_normalizer.build_dispatch_payload_with_attachments(
                DispatchPayloadWithAttachmentsRequest(
                    room_id="!test:localhost",
                    prompt="describe this",
                    current_attachment_ids=["att_image"],
                    thread_id=None,
                    media_thread_id=None,
                    thread_history=[],
                    fallback_images=[fallback_image],
                ),
            )

        assert payload.attachment_ids == ["att_image"]
        assert payload.prompt == "describe this"
        assert payload.model_prompt is not None
        assert "Attachments sent with the current message" in payload.model_prompt
        assert "att_image" in payload.model_prompt
        assert list(payload.media.images) == [stored_image, fallback_image]

    @pytest.mark.asyncio
    async def test_build_dispatch_payload_with_attachments_keeps_raw_prompt_clean(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Attachment IDs should be isolated to model_prompt instead of mutating the raw user prompt."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        stored_image = Image(content=b"\x89PNG\r\n\x1a\nstored", mime_type="image/png")

        with (
            patch(
                "mindroom.inbound_turn_normalizer.resolve_thread_attachment_ids",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch(
                "mindroom.inbound_turn_normalizer.resolve_scoped_attachments",
                return_value=[_attachment_record_stub("att_image")],
            ),
            patch(
                "mindroom.inbound_turn_normalizer.attachment_records_to_media",
                return_value=([], [stored_image], [], []),
            ),
        ):
            payload = await bot._inbound_turn_normalizer.build_dispatch_payload_with_attachments(
                DispatchPayloadWithAttachmentsRequest(
                    room_id="!test:localhost",
                    prompt="describe this",
                    current_attachment_ids=["att_image"],
                    thread_id=None,
                    media_thread_id=None,
                    thread_history=[],
                ),
            )

        assert payload.prompt == "describe this"
        assert payload.model_prompt is not None
        assert "Attachments sent with the current message" in payload.model_prompt
        assert "att_image" in payload.model_prompt

    @pytest.mark.asyncio
    async def test_voice_transcript_payload_adds_hidden_audio_guidance(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Successful voice transcripts should explain that raw audio is optional."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        current_attachment_id = "att_current_audio"
        current_path = _register_payload_media_attachment(
            bot.storage_path,
            kind="audio",
            attachment_id=current_attachment_id,
            filename="voice.ogg",
            content=b"audio bytes",
            thread_id=None,
        )

        payload = await bot._inbound_turn_normalizer.build_dispatch_payload_with_attachments(
            DispatchPayloadWithAttachmentsRequest(
                room_id="!test:localhost",
                prompt="🎤 Please summarize the standup.",
                current_attachment_ids=[current_attachment_id],
                thread_id=None,
                media_thread_id=None,
                thread_history=[],
                raw_audio_fallback=False,
                voice_transcript=True,
            ),
        )

        assert payload.prompt == "🎤 Please summarize the standup."
        assert payload.model_prompt is not None
        assert "MindRoom already transcribed the current voice message." in payload.model_prompt
        assert current_attachment_id in payload.model_prompt
        assert "Only inspect or re-transcribe" in payload.model_prompt
        assert strip_enrichment_blocks(payload.model_prompt) == ""
        assert [audio.id for audio in payload.media.audio] == [current_attachment_id]
        assert payload.media.audio[0].filepath == current_path

    @pytest.mark.asyncio
    async def test_raw_voice_fallback_payload_does_not_claim_audio_was_transcribed(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Raw voice fallback should leave audio transcription up to the agent."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = _make_matrix_client_mock()
        current_attachment_id = "att_raw_audio"
        _register_payload_media_attachment(
            bot.storage_path,
            kind="audio",
            attachment_id=current_attachment_id,
            filename="voice.ogg",
            content=b"audio bytes",
            thread_id=None,
        )

        payload = await bot._inbound_turn_normalizer.build_dispatch_payload_with_attachments(
            DispatchPayloadWithAttachmentsRequest(
                room_id="!test:localhost",
                prompt="🎤 [Attached voice message]",
                current_attachment_ids=[current_attachment_id],
                thread_id=None,
                media_thread_id=None,
                thread_history=[],
                raw_audio_fallback=True,
                voice_transcript=False,
            ),
        )

        assert payload.model_prompt is not None
        assert "Attachments sent with the current message" in payload.model_prompt
        assert "MindRoom already transcribed the current voice message." not in payload.model_prompt
        assert strip_enrichment_blocks(payload.model_prompt) == ""

    @pytest.mark.asyncio
    async def test_message_enrichment_appends_to_existing_model_prompt(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Message enrichment should extend an existing model prompt rather than replacing it."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        dispatch = PreparedDispatch(
            requester_user_id="@user:localhost",
            context=MessageContext(
                am_i_mentioned=False,
                is_thread=False,
                thread_id=None,
                thread_history=[],
                mentioned_agents=[],
                has_non_agent_mentions=False,
                requires_model_history_refresh=False,
            ),
            target=(dispatch_target := MessageTarget.resolve("!test:localhost", None, "$event")),
            correlation_id="corr-1",
            envelope=_hook_envelope(body="hello", source_event_id="$event", target=dispatch_target),
        )
        registry_stub = MagicMock()
        registry_stub.has_hooks.return_value = True
        bot.orchestrator.hook_registry_state.registry = registry_stub

        with patch(
            "mindroom.hooks.ingress.emit_collect",
            new=AsyncMock(
                return_value=[EnrichmentItem(key="extra", text="hook enrichment", cache_policy="volatile")],
            ),
        ):
            prepared = await bot._ingress_hook_runner.apply_message_enrichment(
                dispatch,
                DispatchPayload(
                    prompt="hello",
                    model_prompt="Available attachment IDs: att_1. Use tool calls to inspect or process them.",
                    attachment_ids=["att_1"],
                ),
                target_entity_name=mock_agent_user.agent_name,
                target_member_names=None,
                turn_id="turn-1",
            )

        assert prepared.payload.prompt == "hello"
        assert prepared.payload.model_prompt is not None
        assert prepared.payload.model_prompt.startswith("Available attachment IDs: att_1")
        assert "hook enrichment" in prepared.payload.model_prompt

    @pytest.mark.asyncio
    async def test_agent_bot_on_image_message_leaves_event_retryable_when_terminal_error_cannot_be_sent(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Image download failure should not mark the event responded without a visible terminal error."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = AsyncMock()

        generate_response = AsyncMock()
        install_generate_response_mock(bot, generate_response)

        room = MagicMock()
        room.room_id = "!test:localhost"

        event = _room_image_event(sender="@user:localhost", event_id="$img_event_fail", body="please analyze")
        event.source = {"content": {"body": "please analyze"}}

        with (
            patch("mindroom.turn_policy.TurnPolicy.can_reply_to_sender_in_room", return_value=True),
            patch(
                "mindroom.turn_policy.decide_team_formation",
                new_callable=MagicMock,
                return_value=TeamResolution.none(),
            ),
            patch("mindroom.turn_policy.decide_agent_response", return_value=AgentResponseDecision(True)),
            patch("mindroom.inbound_turn_normalizer.download_image", new_callable=AsyncMock, return_value=None),
        ):
            await bot._on_media_message(room, event)
            await drain_coalescing(bot)

        generate_response.assert_not_called()
        await assert_no_turn_answered(bot)

    @pytest.mark.asyncio
    async def test_agent_bot_on_file_message_forwards_local_path_to_generate_response(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """File messages should reach response generation with a local media path in prompt."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = AsyncMock()

        generate_response = AsyncMock(return_value="$response")
        install_generate_response_mock(bot, generate_response)

        room = _synced_room(bot.matrix_id.full_id)

        event = _room_file_event(sender="@user:localhost", event_id="$file_event", body="report.pdf")
        event.url = "mxc://localhost/report"
        event.source = {"content": {"body": "report.pdf", "msgtype": "m.file"}}

        local_media_path = tmp_path / "incoming_media" / "file.pdf"
        local_media_path.parent.mkdir(parents=True, exist_ok=True)
        local_media_path.write_bytes(b"pdf")
        attachment_record = register_local_attachment(
            bot.storage_path,
            local_media_path,
            kind="file",
            attachment_id=_attachment_id_for_event("$file_event"),
            filename="report.pdf",
            mime_type="application/pdf",
            room_id=room.room_id,
            thread_id="$file_event",
            source_event_id="$file_event",
            sender="@user:localhost",
        )
        assert attachment_record is not None

        with (
            patch("mindroom.turn_policy.TurnPolicy.can_reply_to_sender_in_room", return_value=True),
            patch(
                "mindroom.turn_policy.decide_team_formation",
                new_callable=MagicMock,
                return_value=TeamResolution.none(),
            ),
            patch("mindroom.turn_policy.decide_agent_response", return_value=AgentResponseDecision(True)),
            patch(
                "mindroom.inbound_turn_normalizer.register_matrix_media_attachment",
                new_callable=AsyncMock,
                return_value=attachment_record,
            ),
        ):
            await bot._on_media_message(room, event)
            await drain_coalescing(bot)

        generate_response.assert_awaited_once()
        generate_kwargs = generate_response.await_args.kwargs
        attachment_id = _attachment_id_for_event("$file_event")
        response_target = generate_kwargs["response_envelope"].target
        assert response_target.room_id == "!test:localhost"
        assert response_target.reply_to_event_id == "$file_event"
        assert response_target.resolved_thread_id == "$file_event"
        assert generate_kwargs["thread_history"] == ()
        assert response_target.source_thread_id is None
        assert generate_kwargs["user_id"] == "@user:localhost"
        assert generate_kwargs["attachment_ids"] == [attachment_id]
        assert "Attachments sent with the current message" not in generate_kwargs["prompt"]
        assert generate_kwargs["model_prompt"] is not None
        assert "Attachments sent with the current message" in generate_kwargs["model_prompt"]
        assert attachment_id in generate_kwargs["model_prompt"]
        media = generate_kwargs["media"]
        assert len(media.files) == 1
        assert str(media.files[0].filepath) == str(attachment_record.local_path)
        assert list(media.videos) == []
        await assert_turn_answered(
            bot,
            replace(
                _agent_response_handled_turn(
                    agent_name=mock_agent_user.agent_name,
                    room_id=room.room_id,
                    event_id="$file_event",
                    requester_id="@user:localhost",
                    source_event_prompts={"$file_event": "[Attached file]"},
                    has_media=True,
                ),
                response_owner=mock_agent_user.agent_name,
                history_scope=HistoryScope(kind="agent", scope_id=mock_agent_user.agent_name),
                conversation_target=MessageTarget.resolve(
                    room_id=room.room_id,
                    thread_id=None,
                    reply_to_event_id="$file_event",
                ).with_thread_root("$file_event"),
            ),
        )

    @pytest.mark.asyncio
    async def test_agent_bot_on_file_message_leaves_event_retryable_when_terminal_error_cannot_be_sent(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """File persistence failure should not mark the event responded without a visible terminal error."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = AsyncMock()

        generate_response = AsyncMock()
        install_generate_response_mock(bot, generate_response)

        room = MagicMock()
        room.room_id = "!test:localhost"

        event = _room_file_event(sender="@user:localhost", event_id="$file_event_fail", body="report.pdf")
        event.url = "mxc://localhost/report"
        event.source = {"content": {"body": "report.pdf", "msgtype": "m.file"}}

        with (
            patch("mindroom.turn_policy.TurnPolicy.can_reply_to_sender_in_room", return_value=True),
            patch(
                "mindroom.turn_policy.decide_team_formation",
                new_callable=MagicMock,
                return_value=TeamResolution.none(),
            ),
            patch("mindroom.turn_policy.decide_agent_response", return_value=AgentResponseDecision(True)),
            patch(
                "mindroom.inbound_turn_normalizer.register_matrix_media_attachment",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            await bot._on_media_message(room, event)
            await drain_coalescing(bot)

        generate_response.assert_not_called()
        await assert_no_turn_answered(bot)
