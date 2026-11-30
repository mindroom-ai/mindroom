"""Tests for the config, Matrix state, and policy core of room model locks."""

from __future__ import annotations

import asyncio
from contextvars import Context
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import nio
import pytest
from structlog.testing import capture_logs

from mindroom import room_model_policy as policy
from mindroom import room_settings
from mindroom.config.calls import CascadedCallProfile
from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.matrix.event_types import ROOM_SETTINGS_EVENT_TYPE
from mindroom.matrix.state import update_matrix_state
from tests.conftest import test_runtime_paths
from tests.room_settings_helpers import RoomStateHomeserver, read_model_lock

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

ROOM = "!private:localhost"
OTHER = "!other:localhost"
ALIAS = "#private:localhost"
STATE = (ROOM_SETTINGS_EVENT_TYPE, "allowed_models")
MODELS = {
    "default": {"provider": "openai", "id": "cloud"},
    "local": {"provider": "llama_cpp", "id": "local", "host": "http://local.invalid/v1"},
    "trusted": {"provider": "codex", "id": "test", "reasoning": {"levels": ["low", "high"], "default": "low"}},
}


@pytest.fixture
def paths(tmp_path: Path) -> RuntimePaths:
    """An isolated runtime, including the room-setting cache."""
    return test_runtime_paths(tmp_path)


def _config(paths: RuntimePaths, **fields: object) -> Config:
    return validate_config_with_runtime({"models": MODELS, "rooms": {"private": {}}, **fields}, paths)


def _observe(paths: RuntimePaths, content: object, *, room_id: str = ROOM, state_key: str = "allowed_models") -> None:
    room_settings.observe_room_settings_event(
        paths,
        room_id,
        {"type": ROOM_SETTINGS_EVENT_TYPE, "state_key": state_key, "content": content},
    )


def _record_room(paths: RuntimePaths, *, alias: str = ALIAS) -> None:
    update_matrix_state(paths, lambda state: state.add_room("private", ROOM, alias, "Private"))


@pytest.mark.parametrize("room", ["private", ALIAS, ROOM])
def test_room_allowed_models_accepts_configured_base_aliases(paths: RuntimePaths, room: str) -> None:
    """Both room defaults can select an allowed model with a reasoning level."""
    config = _config(
        paths,
        room_allowed_models={room: ["local", "trusted"]},
        room_models={room: "trusted@high"},
        room_thread_summary_models={room: "trusted@low"},
    )
    assert config.room_allowed_models == {room: ["local", "trusted"]}
    assert config.model_json_schema()["properties"]["room_allowed_models"]["x-mindroom"] == {
        "key_reference": "room",
        "reference": "model",
    }


@pytest.mark.parametrize(
    ("values", "message"),
    [([], "non-empty"), (["local", "local"], "duplicate"), (["missing"], "unknown"), (["trusted@high"], "base model")],
)
def test_room_allowed_models_rejects_invalid_alias_lists(paths: RuntimePaths, values: list[str], message: str) -> None:
    """An invalid ceiling is rejected rather than weakened."""
    with pytest.raises(ValueError, match=rf"room_allowed_models.*{message}"):
        _config(paths, room_allowed_models={ROOM: values})


def test_room_allowed_models_keys_must_name_rooms(paths: RuntimePaths) -> None:
    """Unmanaged aliases that don't resolve are errors, like room_models."""
    with pytest.raises(ValueError, match=r"room_allowed_models -> #unknown:localhost"):
        _config(paths, room_allowed_models={"#unknown:localhost": ["local"]})


@pytest.mark.parametrize(
    ("first", "second", "recorded"),
    [("private", ALIAS, False), ("private", ROOM, True), (ALIAS, ROOM, True)],
)
def test_room_allowed_models_rejects_duplicate_room_identity(
    paths: RuntimePaths,
    first: str,
    second: str,
    *,
    recorded: bool,
) -> None:
    """Equivalent keys do not become competing ceilings, even when the lists agree."""
    if recorded:
        _record_room(paths)
    with pytest.raises(ValueError, match=r"room_allowed_models.*same room"):
        _config(paths, room_allowed_models={first: ["local"], second: ["local"]})


@pytest.mark.parametrize("field", ["room_models", "room_thread_summary_models"])
@pytest.mark.parametrize(("lock_key", "model_key"), [(ROOM, ROOM), ("private", ALIAS), (ALIAS, ROOM)])
def test_room_model_preferences_must_respect_ceiling(
    paths: RuntimePaths,
    field: str,
    lock_key: str,
    model_key: str,
) -> None:
    """Defaults are validated against the same room even when spelled differently."""
    _record_room(paths)
    with pytest.raises(ValueError, match=rf"{field}.*trusted@high.*outside.*room_allowed_models"):
        _config(paths, room_allowed_models={lock_key: ["local"]}, **{field: {model_key: "trusted@high"}})


def _service_config(paths: RuntimePaths, provider: str, opt_in: dict[str, bool]) -> Config:
    probability = provider in {"typesafe", "openai_decisions"}
    reranker: dict[str, object] = {"provider": provider, **opt_in}
    if not probability:
        reranker["model"] = "reranking-test-model"
    speech = {"provider": "openai_compatible", "model": "speech", "host": "http://local.invalid", **opt_in}
    return _config(
        paths,
        memory={
            "embedder": {
                "provider": "sentence_transformers" if provider == "sentence_transformers" else "openai",
                **opt_in,
            },
        },
        reranker=reranker,
        judgments={"default": {"provider": provider if probability else "typesafe", **opt_in}},
        voice={"stt": speech},
        calls={"profiles": {"call": {"backend": "cascaded", "stt": speech, "tts": speech}}},
    )


@pytest.mark.parametrize("provider", ["cohere", "sentence_transformers", "vertex_ai", "typesafe", "openai_decisions"])
@pytest.mark.parametrize("opted_in", [False, True])
def test_global_services_require_explicit_opt_in(paths: RuntimePaths, provider: str, *, opted_in: bool) -> None:
    """Cloud and local backends require opt-in; even opted-in services abstain in fail-closed rooms."""
    config = _service_config(paths, provider, {"allow_in_locked_rooms": True} if opted_in else {})
    call = config.calls.profiles["call"]
    judgment = config.judgments["default"]
    assert isinstance(call, CascadedCallProfile)
    assert config.reranker is not None
    assert not isinstance(judgment, LLMJudgmentConfig)
    for service in (config.memory.embedder, config.reranker, judgment, config.voice.stt, call.stt, call.tts):
        assert service.allow_in_locked_rooms is opted_in

    for room_policy, expected in [
        (None, True),
        (policy.RoomModelPolicy(ROOM, ("local",)), opted_in),
        (policy.RoomModelPolicy(ROOM, ()), False),
    ]:
        assert policy.policy_allows_embedder(config, room_policy) is expected
        assert policy.policy_allows_reranker(config, room_policy) is expected
        assert policy.policy_allows_stt(config, room_policy) is expected
        assert policy.policy_allows_speech_service(call.stt, room_policy) is expected
        assert policy.policy_allows_speech_service(call.tts, room_policy) is expected
        assert policy.policy_allows_judgment(judgment, room_policy) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "expected", "malformed"),
    [
        ({"value": ["local", "trusted"]}, ("local", "trusted"), False),
        (None, None, False),  # 404
        ({}, None, False),
        ({"value": []}, None, True),
        ({"value": "str"}, None, True),
        ({"value": ["trusted@high"]}, None, True),
        ({"value": ["local", "local"]}, None, True),
        ({"value": [" "]}, None, True),
        ({"value": ["local", 1]}, None, True),
        ({"other": "local"}, None, True),
    ],
)
async def test_allowed_models_caches_distinct_states(
    paths: RuntimePaths,
    content: dict[str, object] | None,
    expected: tuple[str, ...] | None,
    *,
    malformed: bool,
) -> None:
    """Only confirmed absence or an empty event clears the list; malformed state closes the policy."""
    homeserver = RoomStateHomeserver()
    if content is not None:
        homeserver.events[STATE] = content
    client = homeserver.client()
    state = room_settings.AllowedModelsState(expected, malformed, False)

    assert await read_model_lock(client, paths, ROOM) == state
    assert await read_model_lock(client, paths, ROOM) == state
    assert client.room_get_state_event.await_count == 1
    assert room_settings.cached_allowed_models_state(paths, ROOM) == state
    resolved = policy.resolve_room_model_policy(_config(paths), paths, ROOM)
    if malformed:
        assert resolved.is_fail_closed
        assert "Malformed" in resolved.fail_closed_reason
    elif expected is None:
        assert resolved is None
    else:
        assert resolved.allowed_models == expected


def test_effective_policy_retains_active_order_and_intersects_other_rooms(paths: RuntimePaths) -> None:
    """One lookup narrows active scope and preserves fail-closed target state."""
    config = _config(paths, room_allowed_models={OTHER: ["local", "trusted"]})
    active = policy.RoomModelPolicy(ROOM, ("trusted", "default", "local"))
    with policy.room_model_policy_scope(active):
        assert policy.effective_room_policy(config, paths, None, OTHER) == policy.RoomModelPolicy(
            ROOM,
            ("trusted", "local"),
        )
        _observe(paths, {"value": []}, room_id=OTHER)
        effective = policy.effective_room_policy(config, paths, OTHER)
        assert effective is not None
        assert effective.is_fail_closed


@pytest.mark.asyncio
@pytest.mark.parametrize("has_room_cache", [False, True], ids=["missing-cache", "departed"])
async def test_room_policy_does_not_observe_without_joined_room(paths: RuntimePaths, *, has_room_cache: bool) -> None:
    """A client without known membership cannot establish an unlocked policy in the shared cache."""
    config = _config(paths)
    homeserver = RoomStateHomeserver()
    homeserver.events[STATE] = {}
    client = homeserver.client()
    if has_room_cache:
        client.rooms = {}
    else:
        del client.rooms
    authorize = AsyncMock(return_value=True)

    lock = await policy.refresh_room_model_policy(config, paths, ROOM, client)
    assert lock is not None
    assert lock.is_fail_closed
    assert await policy.authorize_room_read(config, paths, ROOM, client=client, authorize_requester=authorize) is None
    client.room_get_state_event.assert_not_awaited()
    authorize.assert_not_awaited()
    assert not room_settings.allowed_models_state_recent(paths, ROOM)


@pytest.mark.asyncio
async def test_recent_unlock_is_not_verified_after_forced_read_failure(paths: RuntimePaths) -> None:
    """A recent copy alone cannot authorize a read after its observer failed to verify the unlock."""
    client = RoomStateHomeserver().client()
    client.rooms = {ROOM: nio.MatrixRoom(ROOM, "@observer:localhost")}
    assert await policy.refresh_joined_room_model_lock(paths, ROOM, client) is True

    client.room_get_state_event.side_effect = TimeoutError
    assert await policy.refresh_joined_room_model_lock(paths, ROOM, client, force=True) is False
    assert await policy.refresh_joined_room_model_lock(paths, ROOM, client) is False
    authorize = AsyncMock(return_value=True)
    assert (
        await policy.authorize_room_read(_config(paths), paths, ROOM, client=client, authorize_requester=authorize)
        is None
    )
    authorize.assert_not_awaited()


def _unavailable() -> nio.RoomGetStateEventError:
    error = nio.RoomGetStateEventError("Unavailable", "M_UNKNOWN", room_id=ROOM)
    error.http_status = 503
    return error


@pytest.mark.asyncio
async def test_cold_read_failure_is_closed_but_live_lock_applies_at_once(paths: RuntimePaths) -> None:
    """A live event is observed even though its cache entry still needs a confirmation read."""
    client = AsyncMock()
    client.room_get_state_event.return_value = _unavailable()
    config = _config(paths)
    assert await read_model_lock(client, paths, ROOM) == (None, False, True)
    assert policy.resolve_room_model_policy(config, paths, ROOM).is_fail_closed

    _observe(paths, {"value": ["local"]})
    assert room_settings.cached_allowed_models_state(paths, ROOM) == (("local",), False, False)
    assert policy.resolve_room_model_policy(config, paths, ROOM).allowed_models == ("local",)
    assert await read_model_lock(client, paths, ROOM) == (("local",), False, False)

    client.room_get_state_event.return_value = nio.RoomGetStateEventResponse({}, *STATE, ROOM)
    assert await read_model_lock(client, paths, ROOM, force=True) == (None, False, False)
    assert policy.resolve_room_model_policy(config, paths, ROOM) is None


@pytest.mark.asyncio
async def test_older_refresh_cannot_hide_a_live_lock(paths: RuntimePaths) -> None:
    """Refresh returns the newer cache copy, not an older read that reported an unlock."""
    started, release = asyncio.Event(), asyncio.Event()

    async def read(*_args: object) -> nio.RoomGetStateEventError:
        started.set()
        await release.wait()
        return nio.RoomGetStateEventError("Absent", "M_NOT_FOUND", room_id=ROOM)

    client = AsyncMock()
    client.room_get_state_event.side_effect = read
    pending = asyncio.create_task(read_model_lock(client, paths, ROOM))
    await started.wait()
    _observe(paths, {"value": ["local"]})
    release.set()
    assert await pending == (("local",), False, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("values", [None, ["local"]])
async def test_expired_state_with_failed_refresh_is_unverified(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    values: list[str] | None,
) -> None:
    """A failed refresh must not keep authorizing a room based on expired state, even a previously verified lock."""
    homeserver = RoomStateHomeserver()
    homeserver.events[STATE] = {} if values is None else {"value": values}
    client = homeserver.client()
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(room_settings, "time", Mock(monotonic=clock))
    await room_settings.refresh_room_settings(client, paths, ROOM, put_state=None)
    assert room_settings.cached_allowed_models_state(paths, ROOM).values == (tuple(values) if values else None)

    client.room_get_state_event.side_effect = asyncio.TimeoutError
    assert not (await read_model_lock(client, paths, ROOM, force=True)).read_failed_unverified
    clock.return_value = room_settings._REREAD_AFTER_SECONDS + 1
    assert (await read_model_lock(client, paths, ROOM)).read_failed_unverified
    assert policy.resolve_room_model_policy(_config(paths), paths, ROOM).is_fail_closed


@pytest.mark.asyncio
async def test_writes_encode_allowed_models_as_json_arrays(paths: RuntimePaths) -> None:
    """The state payload is an array when locked, and empty when cleared."""
    homeserver = RoomStateHomeserver()
    client = homeserver.client()
    for values, content in [(("local", "trusted"), {"value": ["local", "trusted"]}), (None, {})]:
        assert await room_settings.write_room_setting(room_settings.ALLOWED_MODELS, client, paths, ROOM, values)
        assert homeserver.events[STATE] == content
        assert room_settings.cached_allowed_models_state(paths, ROOM) == (values, False, False)


def test_resolve_policy_combines_yaml_ceiling_and_matrix_in_matrix_order(paths: RuntimePaths) -> None:
    """YAML ceilings resolve through persisted aliases; Matrix controls order, never permission beyond YAML."""
    _record_room(paths)
    config = _config(paths, room_allowed_models={ALIAS: ["local", "trusted"]})
    assert policy.resolve_room_model_policy(config, paths, ROOM).allowed_models == ("local", "trusted")
    _observe(paths, {"value": ["trusted", "default", "local"]})
    locked = policy.resolve_room_model_policy(config, paths, ROOM)
    assert locked.allowed_models == ("trusted", "local")
    assert locked.allows_model("trusted@high")
    assert not locked.allows_model("default")
    _observe(paths, {"value": ["default"]})
    assert policy.resolve_room_model_policy(config, paths, ROOM).is_fail_closed


def test_generated_alias_ceiling_still_matches_room_with_different_persisted_alias(paths: RuntimePaths) -> None:
    """A generated alias recognized by the config must not silently lose its ceiling at runtime."""
    _record_room(paths, alias="#different:localhost")
    config = _config(paths, room_allowed_models={ALIAS: ["local"]})
    assert policy.resolve_room_model_policy(config, paths, ROOM).allowed_models == ("local",)


def test_resolve_policy_warns_once_per_stale_alias_and_never_unlocks(paths: RuntimePaths) -> None:
    """A removed alias cannot widen permissions or convert a lock into an unlocked room."""
    config = _config(paths)
    _observe(paths, {"value": ["removed", "local"]})
    with capture_logs() as logs:
        for _ in range(2):
            assert policy.resolve_room_model_policy(config, paths, ROOM).allowed_models == ("local",)
        _observe(paths, {"value": ["removed"]})
        assert policy.resolve_room_model_policy(config, paths, ROOM).is_fail_closed
    assert [log["model"] for log in logs if log["log_level"] == "warning"] == ["removed"]


def test_redirect_uses_room_default_before_list_order(paths: RuntimePaths) -> None:
    """Use the room default if allowed, including its level; otherwise use the first allowed alias."""
    config = _config(paths, room_models={ROOM: "trusted@high"})
    locked = policy.RoomModelPolicy(ROOM, ("local", "trusted"))
    assert policy.redirect_model_for_policy(config, paths, ROOM, locked) == "trusted@high"
    _observe(paths, {"value": "trusted@low"}, state_key="model")
    assert policy.redirect_model_for_policy(config, paths, ROOM, locked) == "trusted@low"
    _observe(paths, {"value": "default"}, state_key="model")
    assert policy.redirect_model_for_policy(config, paths, ROOM, locked) == "local"
    assert policy.redirect_model_for_policy(config, paths, None, locked) == "local"
    with pytest.raises(policy.RoomModelPolicyViolation):
        policy.redirect_model_for_policy(
            config,
            paths,
            ROOM,
            policy.RoomModelPolicy(ROOM, (), "lock state unavailable"),
        )


def test_origin_room_policies_intersect_and_resolve_live(paths: RuntimePaths) -> None:
    """Room origins carry live restrictions, including changes after a handoff was created."""
    config = _config(paths)
    origins = (ROOM, OTHER)
    assert policy.resolve_origin_rooms_policy(config, paths, origins) is None
    _observe(paths, {"value": ["trusted", "local", "default"]})
    _observe(paths, {"value": ["local", "trusted"]}, room_id=OTHER)
    assert policy.resolve_origin_rooms_policy(config, paths, origins).allowed_models == ("trusted", "local")
    _observe(paths, {"value": ["default"]})
    assert policy.resolve_origin_rooms_policy(config, paths, origins).is_fail_closed
    _observe(paths, {"value": []}, room_id=OTHER)
    assert "Malformed" in policy.resolve_origin_rooms_policy(config, paths, origins).fail_closed_reason


@pytest.mark.parametrize(
    ("narrower", "broader", "expected"),
    [
        (None, None, True),
        (None, ("local",), False),
        (("local",), None, True),
        (("local",), ("local", "trusted"), True),
        (("trusted", "local"), ("local", "trusted"), True),
        (("local", "trusted"), ("local",), False),
        (("local",), ("trusted",), False),
        ((), ("local",), False),
        (("local",), (), False),
        ((), (), False),
        ((), None, False),
    ],
)
def test_policy_subset_truth_table(
    narrower: tuple[str, ...] | None,
    broader: tuple[str, ...] | None,
    *,
    expected: bool,
) -> None:
    """An unlocked scope has no restrictions; a fail-closed scope is not a usable subset or superset."""
    left = None if narrower is None else policy.RoomModelPolicy(ROOM, narrower)
    right = None if broader is None else policy.RoomModelPolicy(OTHER, broader)
    assert policy.policy_is_subset_of(left, right) is expected


def test_policy_scopes_only_narrow_and_restore_on_exit() -> None:
    """Nesting cannot clear or widen a lock, and exiting a scope restores the previous lock."""
    outer = policy.RoomModelPolicy(ROOM, ("local", "trusted"))
    inner = policy.RoomModelPolicy(OTHER, ("trusted", "default"))
    assert policy.current_room_model_policy() is policy.PolicyScopeState.UNSCOPED
    assert policy.active_lock_policy() is None
    with policy.room_model_policy_scope(None):
        assert policy.current_room_model_policy() is policy.PolicyScopeState.UNLOCKED
        with policy.room_model_policy_scope(outer), policy.room_model_policy_scope(None):
            assert policy.active_lock_policy() == outer
            with policy.room_model_policy_scope(inner):
                assert policy.active_lock_policy().allowed_models == ("trusted",)
                policy.enforce_active_model_allowed("trusted@high", subsystem="test")
                with pytest.raises(policy.RoomModelPolicyViolation, match=r"test.*local"):
                    policy.enforce_active_model_allowed("local", subsystem="test")
            assert policy.active_lock_policy() == outer
        assert policy.current_room_model_policy() is policy.PolicyScopeState.UNLOCKED
    assert policy.current_room_model_policy() is policy.PolicyScopeState.UNSCOPED


def test_strict_outbound_scope_detects_lost_context() -> None:
    """A detached Context drops the room's policy, not the canary that detects the missing policy."""
    with policy.strict_outbound_ai_scope():
        with pytest.raises(policy.RoomModelPolicyViolation, match="Unscoped"):
            policy.active_lock_policy()
        with policy.room_model_policy_scope(None):
            assert policy.active_lock_policy() is None
            with pytest.raises(policy.RoomModelPolicyViolation, match="Unscoped"):
                Context().run(policy.active_lock_policy)
        with policy.strict_outbound_ai_scope(False):
            assert policy.active_lock_policy() is None
    assert policy.active_lock_policy() is None


def test_llm_judgment_permission_uses_model_alias_not_service_flag() -> None:
    """A disallowed LLM judgment abstains rather than switching to an allowed model."""
    judge = LLMJudgmentConfig(provider="llm", model="trusted@high")
    assert policy.policy_allows_judgment(judge, None)
    assert policy.policy_allows_judgment(judge, policy.RoomModelPolicy(ROOM, ("trusted",)))
    assert not policy.policy_allows_judgment(judge, policy.RoomModelPolicy(ROOM, ("local",)))
    assert not policy.policy_allows_judgment(judge, policy.RoomModelPolicy(ROOM, ("trusted",), "must stop"))
