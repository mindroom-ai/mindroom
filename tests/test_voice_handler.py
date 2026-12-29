"""Tests for voice message handling functionality."""

from __future__ import annotations

import asyncio
import base64
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import nio
import pytest
from structlog.testing import capture_logs

from mindroom.ai_policy import AIPolicyError, _reset_reported_blocks
from mindroom.attachments.media import attachment_records_to_media, resolve_scoped_attachments
from mindroom.attachments.storage import _attachment_id_for_event
from mindroom.authorization import classify_responder_candidates_from_cached_room
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.voice import VoiceConfig, VoiceSTTConfig, _VoiceLLMConfig
from mindroom.constants import (
    ATTACHMENT_IDS_KEY,
    MID_TURN_MODE_KEY,
    SUBMISSION_CONTENT_KEY,
    VOICE_PREFIX,
    VOICE_RAW_AUDIO_FALLBACK_KEY,
)
from mindroom.llm.errors import ProviderError
from mindroom.llm.media import Audio
from mindroom.matrix.room_membership import ensure_room_membership_synced
from mindroom.model_defaults import LOCAL_OPENAI_API_KEY_DEFAULT
from mindroom.model_selection import THREAD_MODEL_CONTENT_KEY
from mindroom.providers.openai.media import responses_audio_part
from mindroom.voice import handler as voice_handler
from tests.access_schema_support import (
    unresolved_membership_index,
    with_current_room_member_access,
    with_responder_access,
)
from tests.authorization_helpers import isolated_membership_index
from tests.fakes.scripted_model import Await, ScriptedModel, answer
from tests.identity_helpers import persist_actual_entity_accounts
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from collections.abc import Callable

TEST_VOICE_ACCOUNT_PASSWORD = "pw"  # noqa: S105


def _runtime_bound_config(config: Config) -> Config:
    """Return a runtime-bound config for voice handler tests."""
    bound = bind_runtime_paths(config, test_runtime_paths(Path(tempfile.mkdtemp())))
    _persist_voice_handler_accounts(bound)
    return bound


def _persist_voice_handler_accounts(config: Config) -> None:
    runtime_paths = runtime_paths_for(config)
    persist_actual_entity_accounts(config, runtime_paths, password=TEST_VOICE_ACCOUNT_PASSWORD)


def _recording_stt_client(response_text: str) -> tuple[Callable[..., httpx.AsyncClient], list[httpx.Request]]:
    """Return an HTTP client factory and its captured STT requests."""
    requests: list[httpx.Request] = []
    async_client_type = httpx.AsyncClient

    def handle_request(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"text": response_text})

    transport = httpx.MockTransport(handle_request)

    def client_factory(*, timeout: httpx.Timeout) -> httpx.AsyncClient:
        return async_client_type(transport=transport, timeout=timeout)

    return client_factory, requests


def _matrix_room(
    room_id: str,
    *,
    members: tuple[str, ...] = (),
    members_synced: bool = True,
) -> nio.MatrixRoom:
    room = nio.MatrixRoom(room_id=room_id, own_user_id="@mindroom_router:localhost")
    for member_id in members:
        room.add_member(member_id, None, None)
    room.members_synced = members_synced
    return room


async def _handle_voice_message(
    client: nio.AsyncClient,
    room: nio.MatrixRoom,
    event: nio.RoomMessageAudio | nio.RoomEncryptedAudio,
    config: Config,
    *,
    audio: Audio | None = None,
) -> str | None:
    """Run voice handling with the explicit runtime bound to the test config."""
    return await voice_handler._handle_voice_message(
        client,
        room,
        event,
        config,
        runtime_paths_for(config),
        isolated_membership_index(),
        audio=audio,
    )


async def _process_transcription(transcription: str, config: Config, **kwargs: object) -> str:
    """Run transcription processing with the explicit runtime bound to the test config."""
    return await voice_handler._process_transcription(
        transcription,
        config,
        runtime_paths_for(config),
        **kwargs,
    )


async def _prepare_voice_message(
    client: nio.AsyncClient,
    storage_path: Path,
    room: nio.MatrixRoom,
    event: nio.RoomMessageAudio | nio.RoomEncryptedAudio,
    config: Config,
    *,
    thread_id: str | None,
) -> voice_handler._PreparedVoiceMessage | None:
    """Prepare one voice message with the explicit runtime bound to the test config."""
    return await voice_handler.prepare_voice_message(
        client,
        storage_path,
        room,
        event,
        config,
        runtime_paths=runtime_paths_for(config),
        membership_index=isolated_membership_index(),
        thread_id=thread_id,
    )


class TestVoiceHandler:
    """Test voice message handler functionality."""

    def test_voice_handler_disabled_by_default(self) -> None:
        """Test that voice handler is disabled when not configured."""
        config = Config()
        assert not config.voice.enabled
        assert config.voice.visible_router_echo

    def test_voice_handler_enabled_with_config(self) -> None:
        """Test that voice handler is enabled when configured."""
        config = _runtime_bound_config(
            Config(
                voice=VoiceConfig(
                    enabled=True,
                    stt=VoiceSTTConfig(provider="openai", model="whisper-1"),
                    intelligence=_VoiceLLMConfig(model="default"),
                ),
            ),
        )
        assert config.voice.enabled
        assert config.voice.stt.provider == "openai"
        assert config.voice.stt.model == "whisper-1"
        assert config.voice.intelligence.model == "default"

    def test_voice_stt_keeps_model_default_for_partial_config(self) -> None:
        """Promoting the shared speech config does not break existing partial voice STT blocks."""
        config = VoiceConfig.model_validate({"stt": {"provider": "openai"}})

        assert config.stt.model == "gpt-transcribe"

    @pytest.mark.parametrize(
        ("matrix_mime_type", "expected_filename", "expected_mime_type"),
        [
            ("audio/mp4", "audio.m4a", "audio/mp4"),
            ("audio/m4a", "audio.m4a", "audio/m4a"),
            ("audio/x-m4a", "audio.m4a", "audio/x-m4a"),
            ("audio/mp3", "audio.mp3", "audio/mp3"),
            ("audio/webm", "audio.webm", "audio/webm"),
            ("audio/ogg; codecs=opus", "audio.ogg", "audio/ogg"),
            ("  AUDIO/WAV  ", "audio.wav", "audio/wav"),
        ],
    )
    def test_stt_upload_metadata_preserves_matrix_audio_mime_type(
        self,
        matrix_mime_type: str,
        expected_filename: str,
        expected_mime_type: str,
    ) -> None:
        """Matrix audio MIME types should be uploaded to STT with matching metadata."""
        filename, mime_type = voice_handler._stt_upload_filename_and_mime_type(matrix_mime_type)

        assert filename == expected_filename
        assert mime_type == expected_mime_type

    def test_stt_upload_metadata_defaults_to_ogg(self) -> None:
        """Missing Matrix MIME metadata should keep the legacy OGG upload shape."""
        filename, mime_type = voice_handler._stt_upload_filename_and_mime_type(None)

        assert filename == "audio.ogg"
        assert mime_type == "audio/ogg"

    def test_stt_upload_metadata_defaults_to_ogg_for_non_audio_mime_type(self) -> None:
        """Non-audio Matrix MIME metadata should keep the legacy OGG upload shape."""
        filename, mime_type = voice_handler._stt_upload_filename_and_mime_type("text/plain")

        assert filename == "audio.ogg"
        assert mime_type == "audio/ogg"

    def test_stt_upload_metadata_preserves_unknown_audio_mime_type(self) -> None:
        """Unknown audio MIME metadata should preserve the audio type with a generic extension."""
        filename, mime_type = voice_handler._stt_upload_filename_and_mime_type("audio/unknown")

        assert filename == "audio.bin"
        assert mime_type == "audio/unknown"

    @pytest.mark.asyncio
    async def test_transcribe_audio_uses_configured_stt_host_and_named_credential(self) -> None:
        """OpenAI proxy requests use their named credential and TLS verification."""
        config = _runtime_bound_config(
            Config(
                voice=VoiceConfig(
                    enabled=True,
                    stt=VoiceSTTConfig(
                        provider="openai_compatible",
                        host="https://stt.example.test/v1",
                        model="whisper-1",
                        credentials_service="openai-voice",
                        extra_kwargs={"language": "nl", "temperature": 0},
                    ),
                ),
            ),
        )
        client_init_kwargs: list[dict[str, object]] = []
        post_calls: list[dict[str, object]] = []

        class FakeResponse:
            status_code = 200

            def json(self) -> dict[str, str]:
                return {"text": " transcribed text "}

        class FakeAsyncClient:
            def __init__(self, **kwargs: object) -> None:
                client_init_kwargs.append(kwargs)

            async def __aenter__(self) -> FakeAsyncClient:
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

            async def post(
                self,
                url: str,
                *,
                headers: dict[str, str],
                files: dict[str, tuple[str, bytes, str]],
                data: dict[str, str],
            ) -> FakeResponse:
                post_calls.append(
                    {
                        "url": url,
                        "headers": headers,
                        "files": files,
                        "data": data,
                    },
                )
                return FakeResponse()

        with (
            patch("mindroom.voice.handler.httpx.AsyncClient", FakeAsyncClient),
            patch("mindroom.credentials.sync.get_api_key_for_service", return_value="openai-provider-key") as get_key,
        ):
            transcription = await voice_handler._transcribe_audio(
                b"audio-bytes",
                config,
                runtime_paths_for(config),
                mime_type="audio/ogg",
            )

        assert transcription == "transcribed text"
        get_key.assert_called_once_with("openai-voice", runtime_paths_for(config))
        assert len(client_init_kwargs) == 1
        assert client_init_kwargs[0].get("verify", True) is not False
        assert post_calls == [
            {
                "url": "https://stt.example.test/v1/audio/transcriptions",
                "headers": {"Authorization": "Bearer openai-provider-key"},
                "files": {"file": ("audio.ogg", b"audio-bytes", "audio/ogg")},
                "data": {"model": "whisper-1", "language": "nl", "temperature": 0},
            },
        ]

    @pytest.mark.asyncio
    async def test_transcribe_audio_uses_placeholder_for_keyless_openai_compatible_host(self) -> None:
        """Keyless custom STT requests should use the non-secret local placeholder."""
        config = _runtime_bound_config(
            Config(
                voice=VoiceConfig(
                    enabled=True,
                    stt=VoiceSTTConfig(
                        provider="openai_compatible",
                        host="http://localhost:10301",
                        model="large-v3",
                    ),
                ),
            ),
        )
        client_factory, requests = _recording_stt_client("local transcript")
        with (
            patch("mindroom.voice.handler.httpx.AsyncClient", side_effect=client_factory),
            patch("mindroom.credentials.sync.get_api_key_for_service", return_value=None) as get_key,
        ):
            transcription = await voice_handler._transcribe_audio(
                b"audio-bytes",
                config,
                runtime_paths_for(config),
            )

        assert transcription == "local transcript"
        get_key.assert_not_called()
        assert len(requests) == 1
        assert str(requests[0].url) == "http://localhost:10301/v1/audio/transcriptions"
        assert requests[0].headers["Authorization"] == f"Bearer {LOCAL_OPENAI_API_KEY_DEFAULT}"

    @pytest.mark.asyncio
    async def test_transcribe_audio_rejects_keyless_cloud_openai(self) -> None:
        """Cloud OpenAI STT should not send a request without resolved credentials."""
        config = _runtime_bound_config(
            Config(
                voice=VoiceConfig(
                    enabled=True,
                    stt=VoiceSTTConfig(provider="openai", model="gpt-transcribe"),
                ),
            ),
        )

        with (
            patch("mindroom.voice.handler.httpx.AsyncClient") as async_client,
            patch("mindroom.credentials.sync.get_api_key_for_service", return_value=None) as get_key,
        ):
            transcription = await voice_handler._transcribe_audio(
                b"audio-bytes",
                config,
                runtime_paths_for(config),
            )

        assert transcription is None
        get_key.assert_called_once_with("openai", runtime_paths_for(config))
        async_client.assert_not_called()

    @pytest.mark.asyncio
    async def test_transcribe_audio_preserves_explicit_custom_api_key(self) -> None:
        """Custom STT requests should preserve an explicitly configured API key."""
        config = _runtime_bound_config(
            Config(
                voice=VoiceConfig(
                    enabled=True,
                    stt=VoiceSTTConfig(
                        provider="openai_compatible",
                        host="https://stt.example.test",
                        model="large-v3",
                        api_key="configured-test-placeholder",
                    ),
                ),
            ),
        )
        client_factory, requests = _recording_stt_client("custom transcript")
        with (
            patch("mindroom.voice.handler.httpx.AsyncClient", side_effect=client_factory),
            patch("mindroom.credentials.sync.get_api_key_for_service") as get_key,
        ):
            transcription = await voice_handler._transcribe_audio(
                b"audio-bytes",
                config,
                runtime_paths_for(config),
            )

        assert transcription == "custom transcript"
        get_key.assert_not_called()
        assert len(requests) == 1
        assert requests[0].headers["Authorization"] == "Bearer configured-test-placeholder"

    def test_sanitize_unavailable_mentions_uses_exact_aliases(self) -> None:
        """Voice mention sanitizing should match exact Matrix mention aliases."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "foo": AgentConfig(display_name="Foo"),
                    "mindroom_foo": AgentConfig(display_name="Prefixed Foo"),
                },
            ),
        )

        sanitized = voice_handler._sanitize_unavailable_mentions(
            "@mindroom_foo help @mindroom_mindroom_foo",
            allowed_entities={"foo"},
            config=config,
            runtime_paths=runtime_paths_for(config),
        )

        assert sanitized == "mindroom_foo help @mindroom_mindroom_foo"

    @pytest.mark.asyncio
    async def test_voice_handler_ignores_when_disabled(self) -> None:
        """Test that voice handler does nothing when disabled."""
        config = _runtime_bound_config(Config())

        # Mock objects
        client = AsyncMock()
        room = MagicMock()
        event = MagicMock()

        # Should return immediately without processing
        await _handle_voice_message(client, room, event, config)

        # Verify no processing occurred
        client.download.assert_not_called()

    @pytest.mark.asyncio
    async def test_process_transcription_basic(self) -> None:
        """Test basic transcription processing."""
        from mindroom.config.agent import AgentConfig, TeamConfig  # noqa: PLC0415

        config = _runtime_bound_config(
            Config(
                voice=VoiceConfig(enabled=True),
                agents={
                    "research": AgentConfig(display_name="ResearchAgent", role="Research agent"),
                    "code": AgentConfig(display_name="CodeAgent", role="Code agent"),
                },
                teams={
                    "dev_team": TeamConfig(
                        display_name="Development Team",
                        role="Dev team",
                        agents=["code"],
                    ),
                },
            ),
        )

        # Mock the AI model
        with patch("mindroom.voice.handler._process_transcription") as mock_process:
            mock_process.return_value = "@research help me with this"

            result = await _process_transcription("research help me with this", config)
            assert "@research" in result

    @pytest.mark.asyncio
    async def test_voice_handler_uses_room_scoped_entities_for_transcription(self) -> None:
        """Test voice transcription prompt is scoped to entities present in the room."""
        config = _runtime_bound_config(
            Config(
                voice=VoiceConfig(enabled=True),
                agents={
                    "openclaw": AgentConfig(display_name="OpenClaw Agent", role="OpenClaw role"),
                    "code": AgentConfig(display_name="Code Agent", role="Coding role"),
                },
            ),
        )

        client = AsyncMock()
        domain = config.get_domain(runtime_paths_for(config))
        room = _matrix_room(
            "!voice:localhost",
            members=(
                f"@actual_openclaw:{domain}",
                f"@actual_router:{domain}",
                "@alice:example.com",
            ),
        )
        event = MagicMock(spec=nio.RoomMessageAudio)
        event.event_id = "$voice"
        event.sender = "@alice:example.com"
        event.body = "voice.ogg"
        event.source = {"content": {"body": "voice.ogg"}}

        with (
            patch(
                "mindroom.voice.handler._download_audio",
                new=AsyncMock(return_value=Audio(content=b"audio", mime_type="audio/ogg")),
            ),
            patch("mindroom.voice.handler._transcribe_audio", return_value="help me") as mock_transcribe,
            patch("mindroom.voice.handler._process_transcription", new_callable=AsyncMock) as mock_process,
        ):
            mock_process.return_value = "@openclaw help me"
            result = await _handle_voice_message(client, room, event, config)

        assert result == "🎤 @openclaw help me"
        mock_transcribe.assert_awaited_once()
        assert mock_transcribe.await_args.kwargs["mime_type"] == "audio/ogg"
        assert mock_process.await_count == 1
        assert mock_process.await_args.kwargs["available_agent_names"] == ["openclaw"]
        assert mock_process.await_args.kwargs["available_team_names"] == []

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("enforce_turn_authorization")
    @pytest.mark.parametrize(
        ("entities", "blocked", "pending_grant"),
        [
            pytest.param(("private", "helper"), "models.default", False, id="mixed-room"),
            pytest.param(("helper",), None, False, id="unrestricted-room"),
            pytest.param(("private",), "voice.stt", False, id="cloud-stt"),
            pytest.param(("team",), "models.default", False, id="restricted-team"),
            pytest.param(("private",), "voice.stt", True, id="pending-grant-cloud-stt"),
            pytest.param(("private",), "models.default", True, id="pending-grant-cloud-normalizer"),
        ],
    )
    async def test_inbound_voice_uses_available_entities_ai_policy(
        self,
        entities: tuple[str, ...],
        blocked: str | None,
        pending_grant: bool,
    ) -> None:
        """Run local STT, but never send audio or text to a destination outside the room's zone."""
        sender = "@alice:example.com"
        stt = (
            VoiceSTTConfig(api_key="test-speech-key")
            if blocked == "voice.stt"
            else VoiceSTTConfig(provider="openai_compatible", host="http://localhost:10301", tags=["local"])
        )
        config = _runtime_bound_config(
            Config.model_validate(
                {
                    "administrators": [] if pending_grant else [sender],
                    "rooms": {"grant": {}},
                    "agents": {
                        "helper": {"display_name": "Helper"},
                        "private": {"display_name": "Private", "allow_ai_tags": ["local"]},
                    },
                    "teams": {"team": {"display_name": "Team", "role": "Help", "agents": ["helper", "private"]}},
                    "voice": VoiceConfig(enabled=True, stt=stt),
                },
            ),
        )
        paths = runtime_paths_for(config)
        domain = config.get_domain(paths)
        room = _matrix_room("!voice:localhost", members=(sender, *(f"@actual_{name}:{domain}" for name in entities)))
        if pending_grant:
            with_responder_access(config, "private", members_of_rooms=["grant"])
        memberships = unresolved_membership_index(config)
        if pending_grant:
            permissions = classify_responder_candidates_from_cached_room(room, sender, config, paths, memberships)
            assert not permissions.allowed
            assert [candidate.full_id for candidate in permissions.pending] == [f"@actual_private:{domain}"]
        event = MagicMock(spec=nio.RoomMessageAudio, sender=sender)
        audio = Audio(content=b"audio", mime_type="audio/ogg")
        args = (AsyncMock(), room, event, config, paths, memberships, audio)
        raw_transcript = "@private raw transcript" if pending_grant else "raw transcript"
        stt_client, requests = _recording_stt_client(raw_transcript)
        normalizer = ScriptedModel([answer("Normalized transcript.")])
        _reset_reported_blocks()
        with (
            patch("mindroom.voice.handler.httpx.AsyncClient", side_effect=stt_client),
            patch("mindroom.providers.registry._build_adapter", return_value=normalizer),
            capture_logs() as logs,
        ):
            if blocked == "voice.stt":
                with pytest.raises(AIPolicyError, match=r"voice\.stt.*speech"):
                    await voice_handler._handle_voice_message(*args)
            else:
                transcript = raw_transcript.removeprefix("@") if blocked else "Normalized transcript."
                result = await voice_handler._handle_voice_message(*args)
                assert result == f"{VOICE_PREFIX}{transcript}"

        assert len(requests) == (0 if blocked == "voice.stt" else 1)
        assert len(normalizer.requests) == (0 if blocked else 1)
        blocked_destinations = [log["destination"] for log in logs if log["event"] == "ai_policy_blocked"]
        assert blocked_destinations == ([blocked] if blocked else [])

    @pytest.mark.asyncio
    async def test_voice_handler_reuses_failed_boundary_membership_snapshot(self) -> None:
        """Voice normalization must not retry a failed membership refresh from the same turn."""
        config = _runtime_bound_config(Config(voice=VoiceConfig(enabled=True)))
        client = AsyncMock()
        client.joined_members.side_effect = TimeoutError("membership lookup timed out")
        room = _matrix_room(
            "!voice:localhost",
            members=("@mindroom_router:localhost", "@alice:example.com"),
            members_synced=False,
        )
        event = MagicMock(spec=nio.RoomMessageAudio)
        event.event_id = "$voice"
        event.sender = "@alice:example.com"
        event.body = "voice.ogg"
        event.source = {"content": {"body": "voice.ogg"}}

        assert not await ensure_room_membership_synced(client, room, sender_id=event.sender)

        with (
            patch("mindroom.voice.handler._transcribe_audio", return_value="hello"),
            patch("mindroom.voice.handler._process_transcription", return_value="hello"),
        ):
            result = await _handle_voice_message(
                client,
                room,
                event,
                config,
                audio=Audio(content=b"audio", mime_type="audio/ogg"),
            )

        assert result == "🎤 hello"
        assert client.joined_members.await_count == 1

    @pytest.mark.asyncio
    async def test_download_audio_unencrypted(self) -> None:
        """Test downloading unencrypted audio messages."""
        _runtime_bound_config(Config(voice=VoiceConfig(enabled=True)))  # Just to verify it works, not used in test

        # Mock client and event
        client = AsyncMock()
        event = MagicMock(spec=nio.RoomMessageAudio)

        with (
            patch(
                "mindroom.voice.handler.download_media_bytes",
                new=AsyncMock(return_value=b"audio_data"),
            ) as mock_download,
            patch("mindroom.voice.handler.media_mime_type", return_value="audio/ogg"),
        ):
            result = await voice_handler._download_audio(client, event)

        assert result is not None
        assert result.content == b"audio_data"
        assert result.mime_type == "audio/ogg"
        mock_download.assert_awaited_once_with(client, event)

    @pytest.mark.asyncio
    async def test_download_audio_encrypted(self) -> None:
        """Test downloading and decrypting encrypted audio messages."""
        _runtime_bound_config(Config(voice=VoiceConfig(enabled=True)))  # Just to verify it works, not used in test

        # Mock client and encrypted event
        client = AsyncMock()
        event = MagicMock(spec=nio.RoomEncryptedAudio)

        with (
            patch(
                "mindroom.voice.handler.download_media_bytes",
                new=AsyncMock(return_value=b"decrypted_audio_data"),
            ) as mock_download,
            patch("mindroom.voice.handler.media_mime_type", return_value="audio/mpeg"),
        ):
            result = await voice_handler._download_audio(client, event)

        assert result is not None
        assert result.content == b"decrypted_audio_data"
        assert result.mime_type == "audio/mpeg"
        mock_download.assert_awaited_once_with(client, event)

    @pytest.mark.asyncio
    async def test_download_audio_returns_none_when_media_cap_rejects_payload(self) -> None:
        """Voice downloads should inherit Matrix media byte caps from the shared helper."""
        client = AsyncMock()
        event = MagicMock(spec=nio.RoomMessageAudio)

        with patch("mindroom.voice.handler.download_media_bytes", new=AsyncMock(return_value=None)) as mock_download:
            result = await voice_handler._download_audio(client, event)

        assert result is None
        mock_download.assert_awaited_once_with(client, event)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw_fallback", [False, True], ids=["normalize", "raw-fallback"])
    async def test_captioned_voice_preserves_filename_for_responses_audio(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        raw_fallback: bool,
    ) -> None:
        """Both voice ingress paths retain the original audio and send its filename-derived wire MIME."""
        paths = test_runtime_paths(tmp_path)
        config = bind_runtime_paths(Config(), paths)
        room = _matrix_room("!voice:example.com")
        event = nio.Event.parse_event(
            {
                "type": "m.room.message",
                "event_id": "$mp3:example.com",
                "sender": "@alice:example.com",
                "origin_server_ts": 1_000,
                "content": {
                    "msgtype": "m.audio",
                    "body": "Please summarize",
                    "filename": "recording.mp3",
                    "url": "mxc://example.com/recording",
                    "info": {"mimetype": "application/octet-stream"},
                },
            },
        )
        assert isinstance(event, nio.RoomMessageAudio)
        original = b"ID3 test recording"
        monkeypatch.setattr(voice_handler, "download_media_bytes", AsyncMock(return_value=original))
        prepare = (
            voice_handler.prepare_raw_voice_fallback_message if raw_fallback else voice_handler.prepare_voice_message
        )
        thread_id = "$thread:example.com"
        prepared = await prepare(
            AsyncMock(),
            tmp_path,
            room,
            event,
            config,
            runtime_paths=paths,
            thread_id=thread_id,
            membership_index=isolated_membership_index(),
        )

        assert prepared is not None
        assert prepared.text == f"{VOICE_PREFIX}Please summarize"
        attachment_ids = prepared.source["content"][ATTACHMENT_IDS_KEY]
        assert attachment_ids == [_attachment_id_for_event(event.event_id)]
        records = resolve_scoped_attachments(tmp_path, attachment_ids, room_id=room.room_id, thread_id=thread_id)
        (record,) = records
        assert record.filename == "recording.mp3"
        assert record.mime_type == "application/octet-stream"
        assert record.local_path.read_bytes() == original
        audio, _, _, _ = attachment_records_to_media(records)
        (clip,) = audio
        assert clip.id == record.attachment_id
        assert responses_audio_part(clip, provider="openai") == {
            "type": "input_audio",
            "audio_url": f"data:audio/mpeg;base64,{base64.b64encode(original).decode()}",
        }

    @pytest.mark.asyncio
    async def test_prepare_voice_message_clears_inflight_task_after_failed_download(self, tmp_path: Path) -> None:
        """Failed normalization should not leave stale in-flight task entries behind."""
        config = _runtime_bound_config(with_current_room_member_access(Config(authorization={})))
        client = AsyncMock()
        room = _matrix_room("!test:server", members=("@alice:example.com",))
        event = MagicMock(spec=nio.RoomMessageAudio)
        event.event_id = "$voice123"
        event.sender = "@alice:example.com"
        event.body = "voice.ogg"
        event.source = {"content": {"body": "voice.ogg"}}

        voice_handler._voice_normalization_cache.clear()
        voice_handler._voice_normalization_tasks.clear()
        cache_key = voice_handler._voice_cache_key(tmp_path, room.room_id, event.event_id, None)

        with patch("mindroom.voice.handler._download_audio", new=AsyncMock(return_value=None)):
            prepared = await _prepare_voice_message(
                client,
                tmp_path,
                room,
                event,
                config,
                thread_id=None,
            )

        assert prepared is None
        assert cache_key not in voice_handler._voice_normalization_tasks
        assert cache_key not in voice_handler._voice_normalization_cache

    @pytest.mark.asyncio
    async def test_prepare_voice_message_cancellation_does_not_cancel_shared_normalization(
        self,
        tmp_path: Path,
    ) -> None:
        """Canceling one waiter should not cancel the shared normalization task for others."""
        config = _runtime_bound_config(with_current_room_member_access(Config(authorization={})))
        client = AsyncMock()
        room = _matrix_room("!test:server", members=("@alice:example.com",))
        event = MagicMock(spec=nio.RoomMessageAudio)
        event.event_id = "$voice123"
        event.sender = "@alice:example.com"
        event.body = "voice.ogg"
        event.source = {"content": {"body": "voice.ogg"}}

        voice_handler._voice_normalization_cache.clear()
        voice_handler._voice_normalization_tasks.clear()
        cache_key = voice_handler._voice_cache_key(tmp_path, room.room_id, event.event_id, None)
        started = asyncio.Event()
        release = asyncio.Event()
        compute_calls = 0

        async def fake_compute(
            *_args: object,
            **_kwargs: object,
        ) -> voice_handler._NormalizedVoiceMessage:
            nonlocal compute_calls
            compute_calls += 1
            started.set()
            await release.wait()
            return voice_handler._NormalizedVoiceMessage(
                attachment_id="att-123",
                transcribed_message="🎤 hello",
            )

        with patch("mindroom.voice.handler._compute_normalized_voice_message", side_effect=fake_compute):
            first_waiter = asyncio.create_task(
                _prepare_voice_message(
                    client,
                    tmp_path,
                    room,
                    event,
                    config,
                    thread_id=None,
                ),
            )
            await started.wait()

            second_waiter = asyncio.create_task(
                _prepare_voice_message(
                    client,
                    tmp_path,
                    room,
                    event,
                    config,
                    thread_id=None,
                ),
            )
            await asyncio.sleep(0)

            first_waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first_waiter

            release.set()
            prepared = await second_waiter

        assert prepared is not None
        assert prepared.text == "🎤 hello"
        assert prepared.source["content"][ATTACHMENT_IDS_KEY] == ["att-123"]
        assert compute_calls == 1
        assert cache_key in voice_handler._voice_normalization_cache
        assert cache_key not in voice_handler._voice_normalization_tasks

    @pytest.mark.asyncio
    async def test_process_transcription_returns_raw_transcription_when_normalizer_llm_hangs(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A hung normalizer LLM call must fail open to the raw transcription."""
        config = _runtime_bound_config(
            Config(
                voice=VoiceConfig(enabled=True),
                agents={"code": AgentConfig(display_name="CodeAgent", role="Code agent")},
            ),
        )
        monkeypatch.setattr(voice_handler, "_VOICE_NORMALIZER_LLM_TIMEOUT_SECONDS", 0.05, raising=False)
        request_started = asyncio.Event()

        async def hang() -> None:
            request_started.set()
            await asyncio.Event().wait()

        install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(hang)]])})
        result = await asyncio.wait_for(
            _process_transcription("turn on the lights", config),
            timeout=2.0,
        )

        assert request_started.is_set()
        assert result == "turn on the lights"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure_stage", ["model", "run", "timeout", "empty"])
    @pytest.mark.parametrize("unavailable_mention", [False, True])
    async def test_cleanup_failure_preserves_recognized_transcript(
        self,
        failure_stage: str,
        unavailable_mention: bool,
    ) -> None:
        """Cleanup fallback retains recognized speech and room-scoped mention filtering."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "helper": AgentConfig(display_name="Helper", role="Help"),
                    "private": AgentConfig(display_name="Private", role="Help privately"),
                },
                voice=VoiceConfig(enabled=True),
            ),
        )
        transcript = "Please remind me about tomorrow's appointment."
        if unavailable_mention:
            transcript = "@helper please ask @private about tomorrow's appointment."
        expected = transcript.replace("@private", "private")

        async def fail() -> None:
            if failure_stage == "timeout":
                raise TimeoutError
            message = "cleanup provider failed"
            raise ProviderError(message, provider="Synthetic")

        model = ScriptedModel([answer("") if failure_stage == "empty" else [Await(fail)]])
        with patch(
            "mindroom.providers.registry.build_model_provider",
            side_effect=RuntimeError("cleanup model unavailable") if failure_stage == "model" else None,
            return_value=model,
        ):
            result = await _process_transcription(
                transcript,
                config,
                available_agent_names=["helper"],
                available_team_names=[],
            )

        assert result == expected

    @pytest.mark.asyncio
    async def test_cleanup_cancellation_propagates(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Cancellation remains control flow instead of becoming a transcript fallback."""
        config = _runtime_bound_config(Config(voice=VoiceConfig(enabled=True)))

        async def cancel() -> None:
            raise asyncio.CancelledError

        install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(cancel)]])})
        with pytest.raises(asyncio.CancelledError):
            await _process_transcription("recognized speech", config)

    @pytest.mark.asyncio
    async def test_normalize_voice_message_fails_when_normalization_hangs(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """A hung download must fail the shared normalization task instead of wedging waiters."""
        config = _runtime_bound_config(Config(voice=VoiceConfig(enabled=True)))
        monkeypatch.setattr(voice_handler, "_VOICE_NORMALIZATION_TOTAL_TIMEOUT_SECONDS", 0.05, raising=False)
        client = AsyncMock()
        room = _matrix_room("!test:server", members=("@alice:example.com",))
        event = MagicMock(spec=nio.RoomMessageAudio)
        event.event_id = "$hung_voice"
        event.sender = "@alice:example.com"
        event.body = "voice.ogg"
        event.source = {"content": {"body": "voice.ogg"}}

        voice_handler._voice_normalization_cache.clear()
        voice_handler._voice_normalization_tasks.clear()

        async def hung_download(*_args: object, **_kwargs: object) -> None:
            await asyncio.Event().wait()

        try:
            with patch("mindroom.voice.handler._download_audio", side_effect=hung_download):
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(
                        voice_handler._normalize_voice_message(
                            client,
                            tmp_path,
                            room,
                            event,
                            config,
                            runtime_paths_for(config),
                            isolated_membership_index(),
                            thread_id=None,
                        ),
                        timeout=2.0,
                    )
                await asyncio.sleep(0.01)
                assert voice_handler._voice_normalization_tasks == {}
        finally:
            for task in voice_handler._voice_normalization_tasks.values():
                task.cancel()
            voice_handler._voice_normalization_tasks.clear()

    @pytest.mark.asyncio
    async def test_prepare_raw_voice_fallback_message_times_out_hung_download(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """A hung fallback download must degrade to text instead of wedging the ingress lane."""
        config = _runtime_bound_config(Config(voice=VoiceConfig(enabled=True)))
        monkeypatch.setattr(voice_handler, "_VOICE_NORMALIZATION_TOTAL_TIMEOUT_SECONDS", 0.05, raising=False)
        client = AsyncMock()
        room = _matrix_room("!test:server", members=("@alice:example.com",))
        event = MagicMock(spec=nio.RoomMessageAudio)
        event.event_id = "$hung_fallback"
        event.sender = "@alice:example.com"
        event.body = "voice.ogg"
        event.server_timestamp = 1_000
        event.source = {"content": {"body": "voice.ogg", "msgtype": "m.audio"}}
        download_started = asyncio.Event()

        async def hung_download(*_args: object, **_kwargs: object) -> None:
            download_started.set()
            await asyncio.Event().wait()

        with patch("mindroom.voice.handler._download_audio", side_effect=hung_download):
            prepared = await asyncio.wait_for(
                voice_handler.prepare_raw_voice_fallback_message(
                    client,
                    tmp_path,
                    room,
                    event,
                    config,
                    runtime_paths=runtime_paths_for(config),
                    thread_id=None,
                    membership_index=isolated_membership_index(),
                ),
                timeout=2.0,
            )

        assert download_started.is_set()
        assert prepared.source["content"][VOICE_RAW_AUDIO_FALLBACK_KEY] is True
        assert ATTACHMENT_IDS_KEY not in prepared.source["content"]

    @pytest.mark.parametrize("is_edit", [False, True])
    def test_build_prepared_voice_message_keeps_composer_metadata(self, is_edit: bool) -> None:
        """Keep a voice pick only for the original event, even when dispatch rewrites its relation."""
        config = _runtime_bound_config(Config(voice=VoiceConfig(enabled=True)))
        marker = {"id": "upload-1", "more": True}
        event = MagicMock(spec=nio.RoomMessageAudio)
        event.event_id = "$marked_voice"
        event.sender = "@alice:example.com"
        pick = {
            "version": 1,
            "runtime_user_id": "@mindroom_helper:example.com",
            "runtime_device_id": "DEVICE",
            "model": "large",
        }
        event.source = {
            "content": {
                "body": "voice.ogg",
                "msgtype": "m.audio",
                SUBMISSION_CONTENT_KEY: marker,
                MID_TURN_MODE_KEY: "steer",
                THREAD_MODEL_CONTENT_KEY: pick,
            },
        }
        if is_edit:
            event.source["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": "$original"}

        prepared = voice_handler._build_prepared_voice_message(
            event,
            config,
            runtime_paths_for(config),
            text="🎤 hello",
            attachment_id=None,
            thread_id="$root" if is_edit else None,
            raw_audio_fallback=False,
        )

        assert prepared.source["content"][SUBMISSION_CONTENT_KEY] == marker
        assert prepared.source["content"][MID_TURN_MODE_KEY] == "steer"
        if is_edit:
            assert THREAD_MODEL_CONTENT_KEY not in prepared.source["content"]
        else:
            assert prepared.source["content"][THREAD_MODEL_CONTENT_KEY] == pick
