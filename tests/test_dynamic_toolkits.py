"""Tests for deferred tool configuration and the toolkits an agent's turns may build."""

from __future__ import annotations

import json
import re
import weakref
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import pytest
from pydantic import ValidationError

from mindroom.agent_loop.build import prompt_for_turn
from mindroom.agent_loop.tools import PreparedTools, toolkit_instructions
from mindroom.agents import create_agent
from mindroom.config import resolution
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.models import _DEFER_PROHIBITED_CONTROL_TOOLS, EffectiveToolConfig, ToolConfigEntry
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import RuntimePaths, resolve_runtime_paths
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.custom_tools import update_awareness
from mindroom.custom_tools.dynamic_tools import DynamicToolsToolkit
from mindroom.delegation.state import SubagentPersona
from mindroom.llm.messages import system_text
from mindroom.llm.provider import ToolSpec
from mindroom.llm.tool_search import resolve_call_tool_calls
from mindroom.mcp.toolkit import MindRoomMCPToolkit
from mindroom.providers.gemini import wire as gemini_wire
from mindroom.tool_system import toolkit_builder
from mindroom.tool_system.agent_tools import resolve_agent_tools, room_turn_offers, turn_keeps_room_tools
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.dynamic_toolkits import DeferredToolkit, defer_toolkit, search_definition_projection
from mindroom.tool_system.invocation import ToolCallContext, parse_tool_arguments, run_tool_call
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.tool_function import OUTPUT_PATH_ARGUMENT
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.agent_loop.helpers import context as loop_context
from tests.agent_tool_helpers import call_entrypoint, offered_function, source_toolkit, toolkit_offers
from tests.desktop_roster_helpers import disconnect_test_computer, seed_desktop_document
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.common import gc_paused
from tests.support.plugins import register_test_tool
from tests.test_generated_agents import _created, _load, _personal, _with_template
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.agent_loop.spec import RunContext
    from mindroom.agent_modes import AgentMode
    from mindroom.config.models import ToolDeferMode
    from mindroom.tool_system.tool_function import AdaptedToolkit


_CANVAS_EXAMPLE_BULLET = (
    "- When explaining something users could better understand by experimenting, "
    "embed interactive examples directly alongside the explanation using `show_canvas`."
)


def _runtime_paths(tmp_path: Path, **env: str) -> RuntimePaths:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    return resolve_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "mindroom_data",
        process_env={
            "MATRIX_HOMESERVER": "http://localhost:8008",
            "MINDROOM_NAMESPACE": "",
            # Agent Keys is off unless a test sets the broker port.
            "MINDROOM_EGRESS_BROKER_PORT": "off",
            **env,
        },
    )


def _base_config_data() -> dict[str, object]:
    return {
        "defaults": {"tools": []},
        "agents": {
            "code": {
                "display_name": "Code",
                "role": "Write code",
            },
        },
        "models": {
            "default": {
                "provider": "openai",
                "id": "gpt-4o-mini",
            },
        },
    }


def _validated_config(tmp_path: Path, raw: dict[str, object], **env: str) -> Config:
    runtime_paths = _runtime_paths(tmp_path, **env)
    config = validate_config_with_runtime(raw, runtime_paths)
    persist_entity_accounts(config, runtime_paths)
    return config


def _tool_payload(result: str) -> dict[str, object]:
    return json.loads(result)


def _build_prompt(build: AgentBuild) -> str:
    return system_text(prompt_for_turn(build))


def _toolkit_names(build: AgentBuild) -> set[str]:
    return {toolkit.name for toolkit in build.spec.toolkits}


def _toolkit(build: AgentBuild, name: str) -> AdaptedToolkit:
    return next(toolkit for toolkit in build.spec.toolkits if toolkit.name == name)


def _function_names(build: AgentBuild) -> set[str]:
    return {function.name for toolkit in build.spec.toolkits for function in toolkit.functions}


def _native_deferred_names(build: AgentBuild) -> frozenset[str]:
    """The functions native tool search sends marked deferred; portable search sends none of them."""
    deferred = build.request_template.deferred_tools
    return frozenset() if deferred.portable else deferred.names


def _portable_deferred_names(build: AgentBuild) -> frozenset[str]:
    """The functions portable tool search keeps off the request behind tool_search and call_tool."""
    deferred = build.request_template.deferred_tools
    return deferred.names if deferred.portable else frozenset()


async def _search(build: AgentBuild, query: str) -> dict[str, object]:
    return _tool_payload(cast("str", await call_entrypoint(offered_function(build, "tool_search"), query=query)))


def _private_identity(requester_id: str) -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name="code",
        requester_id=requester_id,
        room_id="!shared:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id="shared-session",
    )


def test_openai_compatible_context_hides_desktop(tmp_path: Path) -> None:
    """Non-Matrix callers cannot access the Matrix-bound Desktop tool."""
    identity = ToolExecutionIdentity(
        channel="openai_compat",
        agent_name="code",
        requester_id="api-user",
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
        session_id="api-session",
    )
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = ["calculator", "desktop"]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    candidates = resolve_agent_tools(config, "code", builtin_tool_registry()).candidates(
        room_tools=turn_keeps_room_tools(identity),
    )

    assert [entry.name for entry in candidates] == ["calculator"]


def _install_update_awareness_status(monkeypatch: pytest.MonkeyPatch) -> str:
    status = update_awareness._MindRoomReleaseStatus(
        current_version="1.0.0",
        latest_version="2.0.0",
        update_available=True,
        release_check_succeeded=True,
    )
    monkeypatch.setattr(update_awareness, "_mindroom_release_status", lambda _runtime_paths: status)
    return "<mindroom_update_awareness>"


def _runtime_tool_configs(
    *,
    agent_name: str,
    config: Config,
    deferred_tools: list[str],
    portable_search: bool,
) -> list[EffectiveToolConfig]:
    return list(
        resolve_agent_tools(config, agent_name, builtin_tool_registry()).candidates(
            deferred=deferred_tools,
            portable_search=portable_search,
        ),
    )


def test_config_accepts_inline_deferred_tool_flags(tmp_path: Path) -> None:
    """Inline tool entries should carry deferred tool flags and preserve overrides."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        "shell",
        {"file": {"defer": True, "initial": True, "enable_delete_file": True}},
        {"name": "searxng", "defer": True, "overrides": {"fixed_max_results": 10}},
    ]

    config = _validated_config(tmp_path, raw)

    entries = config.agents["code"].tools
    assert [(entry.name, entry.defer, entry.initial) for entry in entries] == [
        ("shell", False, False),
        ("filesystem", True, True),
        ("searxng", True, False),
    ]
    assert entries[1].overrides == {"enable_delete_file": True}
    assert entries[2].overrides == {"fixed_max_results": 10}
    assert config.authored_model_dump()["agents"]["code"]["tools"] == [
        "shell",
        {"filesystem": {"enable_delete_file": True, "defer": True, "initial": True}},
        {"searxng": {"fixed_max_results": 10, "defer": True}},
    ]


def test_code_mode_deferral_round_trips_without_injecting_tool_search(tmp_path: Path) -> None:
    """The alias is canonicalized and the exact mode survives resolution, serialization and revalidation."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{"file": {"defer": "code_mode", "enable_delete_file": True}}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    dumped = config.authored_model_dump()
    assert dumped["agents"]["code"]["tools"] == [{"filesystem": {"defer": "code_mode", "enable_delete_file": True}}]
    round_tripped = _validated_config(tmp_path, dumped)
    tools = resolve_agent_tools(round_tripped, "code", builtin_tool_registry())
    assert tools.candidates(deferred=[], portable_search=True) == ()
    (entry,) = tools.candidates(portable_search=True)
    assert (entry.name, entry.defer) == ("filesystem", "code_mode")
    assert entry.tool_config_overrides == {"enable_delete_file": True}


def test_code_mode_deferral_rejects_initial_and_self_deferral() -> None:
    """Only boolean deferral supports initial and Code Mode cannot hide its own entrypoint."""
    with pytest.raises(ValidationError, match="initial=true requires defer=true"):
        ToolConfigEntry(name="calculator", defer="code_mode", initial=True)
    with pytest.raises(ValidationError, match="'code_mode' cannot use defer='code_mode'"):
        ToolConfigEntry(name="code_mode", defer="code_mode")
    assert ToolConfigEntry(name="code_mode", defer=True).defer is True


def test_config_rejects_invalid_lazy_flag_locations(tmp_path: Path) -> None:
    """Lazy flags should be valid only on per-agent deferred tool entries."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{"shell": {"initial": True}}]  # type: ignore[index]
    with pytest.raises(ValueError, match="initial=true requires defer=true"):
        _validated_config(tmp_path, raw)

    for lazy_flags in ({"defer": True}, {"defer": False}, {"defer": "code_mode"}, {"initial": False}):
        raw = _base_config_data()
        raw["defaults"] = {"tools": [{"shell": lazy_flags}]}
        with pytest.raises(ValueError, match=r"defaults\.tools does not support defer or initial flags: shell"):
            _validated_config(tmp_path, raw)


@pytest.mark.parametrize("lazy_flag", ["defer", "initial"])
def test_config_rejects_lazy_flags_inside_named_tool_overrides(tmp_path: Path, lazy_flag: str) -> None:
    """Lazy-loading control flags belong at tool-entry level, not inside overrides."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{"name": "shell", "overrides": {lazy_flag: True}}]  # type: ignore[index]

    with pytest.raises(
        ValueError,
        match=rf"Tool control flags must be declared at the tool-entry level, not inside overrides: {lazy_flag}",
    ):
        _validated_config(tmp_path, raw)


_PRESET_MESSAGE = (
    "'openclaw_compat' is a preset and cannot be deferred; defer/initial are only valid on individual tools."
)


def _only_validation_error(raw: dict[str, object]) -> tuple[tuple[str | int, ...], str]:
    with pytest.raises(ValidationError) as exc_info:
        Config.model_validate(raw)
    [error] = exc_info.value.errors()
    return tuple(error["loc"]), error["msg"]


@pytest.mark.parametrize("tool_name", ["triggers", "external_trigger_manager"])
@pytest.mark.parametrize("flags", [{"defer": True}, {"defer": True, "initial": True}])
def test_config_allows_deferred_triggers_and_alias(tool_name: str, flags: dict[str, bool]) -> None:
    """Opt-in triggers toolkit and its external_trigger_manager alias support deferral."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{tool_name: flags}]  # type: ignore[index]

    config = Config.model_validate(raw)
    entries = config.agents["code"].tools
    assert len(entries) == 1
    assert entries[0].name == "triggers"
    assert entries[0].defer is True
    assert entries[0].initial is flags.get("initial", False)


@pytest.mark.parametrize("tool_name", sorted(_DEFER_PROHIBITED_CONTROL_TOOLS))
def test_config_rejects_deferred_control_plane_tools(tool_name: str) -> None:
    """Control-plane tools are injected by runtime policy and cannot be lazy-loading units."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{tool_name: {"defer": True}}]  # type: ignore[index]

    assert _only_validation_error(raw) == (
        ("agents", "code", "tools", 0),
        f"Value error, '{tool_name}' is a control-plane tool and cannot be deferred; "
        "defer/initial are only valid on runtime tools.",
    )


@pytest.mark.parametrize(
    "lazy_flags",
    [
        {"defer": True},
        {"initial": True},
        {"defer": "true"},
        {"defer": 1},
        {"defer": False},
        {"initial": False},
    ],
)
def test_config_rejects_deferred_tool_presets(lazy_flags: dict[str, object]) -> None:
    """Presets are bundles and must not be deferred units, so even a false flag is rejected before initial's own rule."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = ["shell", {"openclaw_compat": lazy_flags}]  # type: ignore[index]

    assert _only_validation_error(raw) == (("agents", "code", "tools", 1), f"Value error, {_PRESET_MESSAGE}")


def test_config_rejects_default_tool_preset_lazy_flag_presence() -> None:
    """Preset lazy-flag presence is rejected in defaults with the preset's own message."""
    raw = _base_config_data()
    raw["defaults"] = {"tools": [{"openclaw_compat": {"defer": False}}]}

    assert _only_validation_error(raw) == (("defaults", "tools", 0), f"Value error, {_PRESET_MESSAGE}")


def test_tool_entries_that_cannot_be_deferred_reject_lazy_flags_however_they_are_built() -> None:
    """The entry owns the rule, so a constructed entry or a standalone agent is held to it too."""
    with pytest.raises(ValidationError, match=re.escape(_PRESET_MESSAGE)):
        ToolConfigEntry(name="openclaw_compat", defer=True)
    with pytest.raises(ValidationError, match="'delegate' is a control-plane tool and cannot be deferred"):
        AgentConfig(display_name="Code", tools=[{"delegate": {"initial": False}}])
    # skill_manage is allowed to opt into lazy loading.
    assert ToolConfigEntry.model_validate({"skill_manage": {"defer": True}}).defer is True


def test_effective_tool_configs_keep_defer_initial_and_authored_order(tmp_path: Path) -> None:
    """Effective configs should keep lazy flags after default and agent merges."""
    raw = _base_config_data()
    raw["defaults"] = {"tools": ["shell", "sleep"]}
    raw["agents"]["code"]["tools"] = [{"shell": {"defer": True, "initial": True}}]  # type: ignore[index]

    config = _validated_config(tmp_path, raw)

    entries = config.resolve_agent("code").tools.authored
    assert [(entry.name, entry.defer, entry.initial, entry.authored_order) for entry in entries] == [
        ("shell", True, True, 0),
        ("sleep", False, False, 1),
    ]


def test_initial_deferred_tools_attach_under_a_restricted_selection_with_implied_tools(tmp_path: Path) -> None:
    """Initial deferred tools attach even when a selection names no deferred tool, with their implied tools."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{"matrix_message": {"defer": True, "initial": True}}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    candidates = resolve_agent_tools(config, "code", builtin_tool_registry()).candidates(deferred=[])

    assert [entry.name for entry in candidates] == ["matrix_message", "attachments", "matrix_room"]


def test_unrestricted_selection_attaches_every_deferred_tool(tmp_path: Path) -> None:
    """Without a selection every authored deferred tool is attached, and the search toolkit only on request."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = ["sleep", {"shell": {"defer": True}}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    agent_tools = resolve_agent_tools(config, "code", builtin_tool_registry())
    plain = agent_tools.candidates()
    searchable = agent_tools.candidates(portable_search=True)

    assert [entry.name for entry in plain] == ["sleep", "shell"]
    assert [entry.name for entry in searchable] == ["sleep", "shell", "dynamic_tools"]


def test_eager_preset_expansion_preserves_default_concrete_tool_overrides(tmp_path: Path) -> None:
    """Concrete default tool overrides should own preset-expanded children."""
    raw = _base_config_data()
    raw["defaults"] = {"tools": [{"shell": {"shell_path_prepend": "/run/wrappers/bin"}}]}
    raw["agents"]["code"]["tools"] = ["openclaw_compat"]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    runtime_configs = _runtime_tool_configs(
        agent_name="code",
        config=config,
        deferred_tools=[],
        portable_search=False,
    )
    overrides_by_name = {entry.name: entry.tool_config_overrides for entry in runtime_configs}

    assert overrides_by_name["shell"] == {"shell_path_prepend": "/run/wrappers/bin"}
    assert overrides_by_name["filesystem"] == {}


def test_attached_deferred_concrete_tool_preserves_override_over_preset_child(tmp_path: Path) -> None:
    """Concrete deferred tool entries should own preset-expanded children once attached."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        "openclaw_compat",
        {"shell": {"defer": True, "extra_env_passthrough": "FOO_*"}},
    ]
    config = _validated_config(tmp_path, raw)

    unattached_configs = _runtime_tool_configs(
        agent_name="code",
        config=config,
        deferred_tools=[],
        portable_search=False,
    )
    attached_configs = _runtime_tool_configs(
        agent_name="code",
        config=config,
        deferred_tools=["shell"],
        portable_search=False,
    )
    unattached_names = [entry.name for entry in unattached_configs]
    attached_overrides_by_name = {entry.name: entry.tool_config_overrides for entry in attached_configs}

    assert "openclaw_compat" in unattached_names
    assert "shell" not in unattached_names
    assert attached_overrides_by_name["shell"] == {"extra_env_passthrough": "FOO_*"}


def test_attached_parent_keeps_implied_child_when_child_is_separately_deferred(tmp_path: Path) -> None:
    """An attached deferred parent should expose its expanded children even if one child is separately unattached."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        {"matrix_message": {"defer": True}},
        {"attachments": {"defer": True}},
    ]
    config = _validated_config(tmp_path, raw)

    unattached_names = [
        entry.name
        for entry in _runtime_tool_configs(
            agent_name="code",
            config=config,
            deferred_tools=[],
            portable_search=False,
        )
    ]
    attached_names = [
        entry.name
        for entry in _runtime_tool_configs(
            agent_name="code",
            config=config,
            deferred_tools=["matrix_message"],
            portable_search=False,
        )
    ]

    assert unattached_names == []
    assert attached_names == ["matrix_message", "attachments", "matrix_room"]


@pytest.mark.parametrize(
    "tools",
    [
        ["openclaw_compat", {"matrix_message": {"defer": True}}],
        [{"matrix_message": {"defer": True}}, "openclaw_compat"],
    ],
)
def test_deferred_concrete_tool_gates_implied_children_over_preset_in_any_order(
    tmp_path: Path,
    tools: list[object],
) -> None:
    """A deferred concrete tool should own its full implied expansion over eager preset children."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = tools  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    unattached_names = [
        entry.name
        for entry in _runtime_tool_configs(
            agent_name="code",
            config=config,
            deferred_tools=[],
            portable_search=False,
        )
    ]
    attached_names = [
        entry.name
        for entry in _runtime_tool_configs(
            agent_name="code",
            config=config,
            deferred_tools=["matrix_message"],
            portable_search=False,
        )
    ]

    assert "matrix_message" not in unattached_names
    assert "attachments" not in unattached_names
    assert "matrix_room" not in unattached_names
    assert "matrix_message" in attached_names
    assert "attachments" in attached_names
    assert "matrix_room" in attached_names


def test_runtime_selection_hides_unattached_deferred_tools(tmp_path: Path) -> None:
    """Runtime tool selection should expose only eager and attached deferred tools."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = ["sleep", {"shell": {"defer": True}}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    unattached_names = [
        entry.name
        for entry in _runtime_tool_configs(
            agent_name="code",
            config=config,
            deferred_tools=[],
            portable_search=True,
        )
    ]
    attached_names = [
        entry.name
        for entry in _runtime_tool_configs(
            agent_name="code",
            config=config,
            deferred_tools=["shell"],
            portable_search=True,
        )
    ]

    assert unattached_names == ["sleep", "dynamic_tools"]
    assert attached_names == ["sleep", "shell", "dynamic_tools"]


@pytest.mark.asyncio
@pytest.mark.parametrize("private", [False, True])
async def test_deferred_desktop_uses_only_requester_agent_credentials(tmp_path: Path, private: bool) -> None:
    """Normal and private agents reload only the active requester's Desktop identity."""
    raw = _base_config_data()
    if private:
        raw["agents"]["code"]["private"] = {"per": "user_agent"}  # type: ignore[index]
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        "calculator",
        {"desktop": {"defer": True}},
    ]
    config = _validated_config(tmp_path, raw)
    runtime_paths = _runtime_paths(tmp_path)
    alice_identity = _private_identity("@alice:example.org")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    shared_identity = {
        "device_user_id": "@shared-desktop:example.org",
        "device_id": "SHARED",
        "device_ed25519": "shared-fingerprint",
    }
    credentials_manager.shared_manager().save_credentials("desktop", shared_identity)

    alice_agent = create_agent(
        "code",
        config,
        runtime_paths,
        execution_identity=alice_identity,
        knowledge=None,
        model=turn_model(config, runtime_paths, "code"),
        plugins=config_plugins(config, runtime_paths),
    )

    assert "calculator" in _toolkit_names(alice_agent)
    assert {"desktop_read", "desktop_control"} <= _portable_deferred_names(alice_agent)
    alice_desktop = cast("Any", source_toolkit(offered_function(alice_agent, "desktop_read")))
    result = await alice_desktop.desktop_read("status")
    assert _tool_payload(result.content)["status"] == "setup_required"

    seed_desktop_document(
        credentials_manager,
        {
            "device_user_id": "@alice-desktop:example.org",
            "device_id": "ALICE",
            "device_ed25519": "alice-fingerprint",
        },
        requester_id="@alice:example.org",
        agent_name="code",
    )

    paired = alice_desktop._current_configuration()
    assert len(paired.devices) == 1
    assert paired.devices[0].pin.user_id == "@alice-desktop:example.org"

    seed_desktop_document(
        credentials_manager,
        {
            "device_user_id": "@alice-rotated:example.org",
            "device_id": "ROTATED",
            "device_ed25519": "rotated-fingerprint",
        },
        requester_id="@alice:example.org",
        agent_name="code",
    )
    rotated = alice_desktop._current_configuration()
    assert len(rotated.devices) == 1
    assert rotated.devices[0].pin.user_id == "@alice-rotated:example.org"

    disconnect_test_computer(
        credentials_manager,
        requester_id="@alice:example.org",
        agent_name="code",
    )
    assert alice_desktop._current_configuration().devices == ()


@pytest.mark.asyncio
async def test_native_tool_search_keeps_unconfigured_desktop_safe(tmp_path: Path) -> None:
    """Native deferred Desktop keeps one stable schema and fails closed until paired."""
    raw = _base_config_data()
    raw["models"]["claude"] = {"provider": "anthropic", "id": "claude-opus-5"}  # type: ignore[index]
    raw["agents"]["code"].update(  # type: ignore[union-attr,index]
        {
            "model": "claude",
            "private": {"per": "user_agent"},
            "tools": [{"desktop": {"defer": True}}],
        },
    )
    config = _validated_config(tmp_path, raw)
    runtime_paths = _runtime_paths(tmp_path)
    identity = _private_identity("@alice:example.org")

    unpaired = create_agent(
        "code",
        config,
        runtime_paths,
        execution_identity=identity,
        knowledge=None,
        model=turn_model(config, runtime_paths, "code"),
        plugins=config_plugins(config, runtime_paths),
    )
    unpaired_desktop = cast("Any", source_toolkit(offered_function(unpaired, "desktop_read")))
    result = await unpaired_desktop.desktop_read("status")
    assert _tool_payload(result.content)["status"] == "setup_required"
    assert {"desktop_read", "desktop_control"} <= _native_deferred_names(unpaired)

    seed_desktop_document(
        get_runtime_credentials_manager(runtime_paths),
        {
            "device_user_id": "@alice-desktop:example.org",
            "device_id": "ALICE",
            "device_ed25519": "alice-fingerprint",
        },
        requester_id="@alice:example.org",
        agent_name="code",
    )
    paired = create_agent(
        "code",
        config,
        runtime_paths,
        execution_identity=identity,
        knowledge=None,
        model=turn_model(config, runtime_paths, "code"),
        plugins=config_plugins(config, runtime_paths),
    )
    paired_desktop = cast("Any", source_toolkit(offered_function(paired, "desktop_read")))
    paired_configuration = paired_desktop._current_configuration()
    assert len(paired_configuration.devices) == 1
    assert paired_configuration.devices[0].pin.user_id == "@alice-desktop:example.org"
    assert {"desktop_read", "desktop_control"} <= _native_deferred_names(paired)


def _egress_broker_env(*, broker_on: bool) -> dict[str, str]:
    return {"MINDROOM_EGRESS_BROKER_PORT": "8768" if broker_on else "off"}


@pytest.mark.asyncio
@pytest.mark.parametrize("broker_on", [False, True])
async def test_deferred_egress_credentials_is_discoverable_only_while_the_broker_is_on(
    tmp_path: Path,
    *,
    broker_on: bool,
) -> None:
    """With the broker off the deferred egress tool is neither attached nor searchable."""
    env = _egress_broker_env(broker_on=broker_on)
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        {"egress_credentials": {"defer": True}},
        {"sleep": {"defer": True}},
    ]
    config = _validated_config(tmp_path, raw, **env)

    agent = create_agent(
        "code",
        config,
        _runtime_paths(tmp_path, **env),
        execution_identity=None,
        knowledge=None,
        model=turn_model(config, _runtime_paths(tmp_path, **env), "code"),
        plugins=config_plugins(config, _runtime_paths(tmp_path, **env)),
    )

    searched = await _search(agent, "egress")
    assert ({match["toolkit"] for match in searched["matches"]} == {"egress_credentials"}) is broker_on
    assert ("egress_credentials" in _toolkit_names(agent)) is broker_on


def _code_agent(config: Config, tmp_path: Path, **options: Any) -> AgentBuild:  # noqa: ANN401
    """Build agent ``code`` for no identity or knowledge, on its model with the published plugins."""
    runtime_paths = _runtime_paths(tmp_path)
    return create_agent(
        "code",
        config,
        runtime_paths,
        execution_identity=None,
        knowledge=None,
        model=turn_model(config, runtime_paths, "code"),
        plugins=config_plugins(config, runtime_paths),
        **options,
    )


def test_a_lone_deferred_egress_credentials_tool_gives_no_dynamic_tools_while_the_broker_is_off(
    tmp_path: Path,
) -> None:
    """An agent whose only deferred tool is unavailable gets no empty search toolkit."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{"egress_credentials": {"defer": True}}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)

    assert "dynamic_tools" not in _toolkit_names(agent)
    assert _portable_deferred_names(agent) == frozenset()


@pytest.mark.parametrize("native_tool_search", [False, True])
@pytest.mark.parametrize("broker_on", [False, True])
def test_deferred_prompt_names_egress_credentials_only_while_the_broker_is_on(
    tmp_path: Path,
    *,
    native_tool_search: bool,
    broker_on: bool,
) -> None:
    """The deferred-tool prompt, manager-backed or native, leaves out the egress tool with the broker off."""
    env = _egress_broker_env(broker_on=broker_on)
    raw = _base_config_data()
    if native_tool_search:
        raw["models"]["claude"] = {"provider": "anthropic", "id": "claude-opus-5"}  # type: ignore[index]
        raw["agents"]["code"]["model"] = "claude"  # type: ignore[index]
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        {"egress_credentials": {"defer": True}},
        {"sleep": {"defer": True}},
    ]
    config = _validated_config(tmp_path, raw, **env)

    agent = create_agent(
        "code",
        config,
        _runtime_paths(tmp_path, **env),
        execution_identity=None,
        knowledge=None,
        model=turn_model(config, _runtime_paths(tmp_path, **env), "code"),
        plugins=config_plugins(config, _runtime_paths(tmp_path, **env)),
    )

    prompt = _build_prompt(agent)
    assert ("egress_credentials" in prompt) is broker_on
    assert "sleep" in prompt


@pytest.mark.parametrize("broker_on", [False, True])
def test_an_eager_egress_credentials_tool_is_attached_only_while_the_broker_is_on(
    tmp_path: Path,
    *,
    broker_on: bool,
) -> None:
    """The broker switch also decides the eager entry."""
    env = _egress_broker_env(broker_on=broker_on)
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = ["egress_credentials", "sleep"]  # type: ignore[index]
    config = _validated_config(tmp_path, raw, **env)

    agent = create_agent(
        "code",
        config,
        _runtime_paths(tmp_path, **env),
        execution_identity=None,
        knowledge=None,
        model=turn_model(config, _runtime_paths(tmp_path, **env), "code"),
        plugins=config_plugins(config, _runtime_paths(tmp_path, **env)),
    )

    assert ("egress_credentials" in _toolkit_names(agent)) is broker_on


def test_deferred_scope_validation_builds_authored_tools_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding the deferred entries an agent's scope cannot run builds its authored entries once, not once per entry."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        {name: {"defer": True}} for name in ["homeassistant", "shell", "file", "calculator", "sleep"]
    ]
    config = _validated_config(tmp_path, raw)
    config.agents["code"].worker_scope = "user"
    original = resolution.authored_tool_entries
    builds = 0

    def count_builds(config: Config, agent_name: str) -> tuple[EffectiveToolConfig, ...]:
        nonlocal builds
        builds += 1
        return original(config, agent_name)

    monkeypatch.setattr(resolution, "authored_tool_entries", count_builds)

    assert config.resolve_agent("code").tools.scope_incompatible == {"homeassistant": ("homeassistant",)}
    assert builds == 1


def test_scope_incompatible_deferred_tools_reject_at_config_and_runtime(tmp_path: Path) -> None:
    """Scope-incompatible deferred tools should be rejected before schema exposure."""
    raw = _base_config_data()
    raw["agents"]["code"].update(  # type: ignore[union-attr]
        {
            "worker_scope": "user",
            "tools": [{"homeassistant": {"defer": True}}],
        },
    )
    with pytest.raises(
        ValueError,
        match=r"code -> deferred tool 'homeassistant' -> homeassistant \(worker_scope=user\)",
    ) as exc_info:
        _validated_config(tmp_path, raw)
    assert "code -> homeassistant (worker_scope=user)" not in str(exc_info.value)

    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{"homeassistant": {"defer": True}}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)
    config.agents["code"].worker_scope = "user"

    candidates = resolve_agent_tools(config, "code", builtin_tool_registry()).candidates()

    assert "homeassistant" not in {entry.name for entry in candidates}


@pytest.mark.parametrize("defer", [False, True, "code_mode"])
def test_matrix_metadata_injection_follows_configured_matrix_message(tmp_path: Path, defer: ToolDeferMode) -> None:
    """Matrix targeting context also matters for code-only matrix_message calls."""
    raw = _base_config_data()
    assert not room_turn_offers(_validated_config(tmp_path, raw), "code", "matrix_message")

    raw["agents"]["code"]["tools"] = [{"matrix_message": {"defer": defer}}]  # type: ignore[index]

    assert room_turn_offers(_validated_config(tmp_path, raw), "code", "matrix_message")


def test_openclaw_compat_implies_matrix_messaging_tool(tmp_path: Path) -> None:
    """openclaw_compat should imply matrix_message availability without explicit config."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = ["openclaw_compat"]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    assert room_turn_offers(config, "code", "matrix_message")


def test_native_tool_search_attaches_deferred_toolkits_and_skips_portable_tool_search(tmp_path: Path) -> None:
    """Claude-native tool search attaches all deferred toolkits and drops the manager machinery."""
    raw = _base_config_data()
    raw["models"]["claude"] = {"provider": "anthropic", "id": "claude-opus-5"}  # type: ignore[index]
    raw["agents"]["code"]["model"] = "claude"  # type: ignore[index]
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        {"sleep": {"defer": True}},
        {"calculator": {"defer": True, "initial": True}},
        {"website": {"defer": "code_mode"}},
    ]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)

    function_names = _function_names(agent)
    assert "sleep" in function_names
    assert "calculate" in function_names
    assert "website_read_url" in agent.spec.functions
    assert "website_read_url" not in agent.spec.model_functions
    # Lookup defers alongside sleep; the initial calculator stays eager.
    assert _native_deferred_names(agent) == frozenset({"sleep", "read_tool_output"})
    assert "tool_search" not in function_names
    assert not any(block.startswith("## Deferred Tools\n") for block in agent.prompt.instructions)

    eager = _code_agent(config, tmp_path, eager_deferred_tools=True)
    assert "website_read_url" in eager.spec.functions
    assert "website_read_url" not in eager.spec.model_functions
    assert "website_read_url" not in _native_deferred_names(eager)


@pytest.mark.parametrize(
    ("provider", "model_id"),
    [
        ("anthropic", "claude-opus-5"),
        ("openai", "gpt-6-astra"),
    ],
)
def test_native_tool_search_prompt_lists_deferred_capability_domains(
    tmp_path: Path,
    provider: str,
    model_id: str,
) -> None:
    """Native tool search should tell the model which capability domains it can discover."""
    raw = _base_config_data()
    raw["models"]["native"] = {"provider": provider, "id": model_id}  # type: ignore[index]
    raw["agents"]["code"]["model"] = "native"  # type: ignore[index]
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        {"sleep": {"defer": True}},
        {"calculator": {"defer": True, "initial": True}},
    ]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)

    discovery_block = next(
        block for block in agent.prompt.instructions if block.startswith("## Deferred Tool Discovery")
    )
    assert discovery_block in _build_prompt(agent)
    assert "Deferred capability domains available through native tool search: sleep." in discovery_block
    assert "search the deferred tool catalog before concluding that the capability is unavailable" in discovery_block
    assert "calculator" not in discovery_block


@pytest.mark.parametrize(
    ("provider", "model_id"),
    [
        ("anthropic", "claude-opus-5"),
        ("openai", "gpt-6-astra"),
    ],
)
@pytest.mark.parametrize("collide_all", [False, True], ids=["partial-collision", "full-collision"])
def test_native_tool_search_does_not_defer_eager_local_collision_survivor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model_id: str,
    *,
    collide_all: bool,
) -> None:
    """Final MCP collision projection must preserve the surviving local tool's eager ownership."""
    raw = _base_config_data()
    raw["models"]["native"] = {"provider": provider, "id": model_id}  # type: ignore[index]
    raw["agents"]["code"]["model"] = "native"  # type: ignore[index]
    raw["agents"]["code"]["tools"] = ["sleep", {"mcp_demo": {"defer": True}}]  # type: ignore[index]
    raw["mcp_servers"] = {
        "demo": {
            "transport": "streamable-http",
            "url": "https://mcp.example.test/mcp",
            "auth": {
                "type": "oauth",
                "discovery": "manual",
                "authorization_url": "https://auth.example.test/authorize",
                "token_url": "https://auth.example.test/token",
            },
        },
    }
    config = _validated_config(tmp_path, raw)
    runtime_paths = _runtime_paths(tmp_path)

    def fake_build_agent_toolkit(tool_name: str, **_kwargs: object) -> Toolkit:
        if tool_name == "mcp_demo":
            return MindRoomMCPToolkit(
                server_id="demo",
                manager=None,
                catalog=None,
                server_config=config.mcp_servers["demo"],
                runtime_paths=runtime_paths,
                credentials_manager=get_runtime_credentials_manager(runtime_paths),
            )
        local = Toolkit(name="local")
        colliding_names = (
            {"demo_call_tool", "demo_connection_status", "demo_list_tools"} if collide_all else {"demo_list_tools"}
        )
        for function_name in colliding_names:
            local.functions[function_name] = lambda: "local"
        return local

    monkeypatch.setattr("mindroom.tool_system.toolkit_builder.build_agent_toolkit", fake_build_agent_toolkit)

    agent = create_agent(
        "code",
        config,
        runtime_paths,
        execution_identity=None,
        knowledge=None,
        model=turn_model(config, runtime_paths, "code"),
        plugins=config_plugins(config, runtime_paths),
    )

    expected_deferred_names = (
        frozenset() if collide_all else frozenset({"demo_call_tool", "demo_connection_status", "read_tool_output"})
    )
    assert _native_deferred_names(agent) == expected_deferred_names
    assert "demo_list_tools" in {function.name for function in _toolkit(agent, "local").functions}
    discovery_blocks = [block for block in agent.prompt.instructions if block.startswith("## Deferred Tool Discovery")]
    assert bool(discovery_blocks) is not collide_all
    if discovery_blocks:
        assert "mcp_demo" in discovery_blocks[0]


@pytest.mark.parametrize("blank_description", ["", " \t\n "], ids=["empty", "whitespace-only"])
def test_code_mode_only_catalog_normalizes_metadata_descriptions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    blank_description: str,
) -> None:
    """MCP summaries become one line, while toolkits without a description get a bare bullet."""
    metadata = builtin_tool_registry().entries["calculator"]
    register_test_tool(monkeypatch, replace(metadata, description=blank_description))
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        "code_mode",
        {"calculator": {"defer": "code_mode"}},
        {"mcp_demo": {"defer": "code_mode"}},
    ]
    raw["mcp_servers"] = {
        "demo": {
            "transport": "streamable-http",
            "url": "https://mcp.example.test/mcp",
            "summary": "  Search   and\n\tread notes.  ",
            "auth": {"type": "oauth"},
        },
    }
    agent = _code_agent(_validated_config(tmp_path, raw), tmp_path)

    assert (
        "Discover and call these toolkits only through `code_mode` (use `search_tools()` and `describe_tool()`):\n"
        "- calculator [calculate]\n"
        "- mcp_demo [demo_connection_status, demo_list_tools, demo_call_tool] - Search and read notes."
    ) in _build_prompt(agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_mode", ["standard", "minimal"])
async def test_deferred_discovery_releases_its_turn_graph(tmp_path: Path, agent_mode: AgentMode) -> None:
    """Portable search and lazy CLI materialization work after assembly without retaining its graph."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{"calculator": {"defer": True}}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)
    paths = _runtime_paths(tmp_path)

    with gc_paused():
        build = create_agent(
            "code",
            config,
            paths,
            execution_identity=None,
            knowledge=None,
            model=turn_model(config, paths, "code"),
            plugins=config_plugins(config, paths),
            agent_mode=agent_mode,
        )
        if agent_mode == "standard":
            # Observe the turn's adapted callable, not the toolkit's own cycle of bound methods.
            released = weakref.ref(offered_function(build, "tool_search").entrypoint)
            assert [match["name"] for match in (await _search(build, "calculate"))["matches"]] == ["calculate"]
        else:
            [deferred] = build.surface.deferred
            released = weakref.ref(deferred.materialize)
            assert "calculate" not in build.spec.functions
            assert [fn.name for fn in (await deferred.materialize()).functions] == ["calculate"]
            del deferred
        del build
        assert released() is None


@pytest.mark.asyncio
async def test_tool_search_lists_only_the_deferred_mcp_functions_the_run_offers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deferred MCP function a local function's name hides leaves the run and the search, not the MCP toolkit."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = ["sleep", {"mcp_demo": {"defer": True}}]  # type: ignore[index]
    raw["mcp_servers"] = {
        "demo": {
            "transport": "streamable-http",
            "url": "https://mcp.example.test/mcp",
            "auth": {
                "type": "oauth",
                "discovery": "manual",
                "authorization_url": "https://auth.example.test/authorize",
                "token_url": "https://auth.example.test/token",
            },
        },
    }
    config = _validated_config(tmp_path, raw)
    runtime_paths = _runtime_paths(tmp_path)
    built: dict[str, Toolkit] = {}
    build_agent_toolkit = toolkit_builder.build_agent_toolkit

    def fake_build_agent_toolkit(tool_name: str, **kwargs: Any) -> Toolkit | None:  # noqa: ANN401
        if tool_name == "mcp_demo":
            built[tool_name] = MindRoomMCPToolkit(
                server_id="demo",
                manager=None,
                catalog=None,
                server_config=config.mcp_servers["demo"],
                runtime_paths=runtime_paths,
                credentials_manager=get_runtime_credentials_manager(runtime_paths),
            )
            return built[tool_name]
        if tool_name == "sleep":
            local = Toolkit(name="local")
            local.functions["demo_list_tools"] = lambda: "local"
            return local
        return build_agent_toolkit(tool_name, **kwargs)

    monkeypatch.setattr("mindroom.tool_system.toolkit_builder.build_agent_toolkit", fake_build_agent_toolkit)

    agent = create_agent(
        "code",
        config,
        runtime_paths,
        execution_identity=None,
        knowledge=None,
        model=turn_model(config, runtime_paths, "code"),
        plugins=config_plugins(config, runtime_paths),
    )

    expected = frozenset({"demo_call_tool", "demo_connection_status", "read_tool_output"})
    assert _portable_deferred_names(agent) == expected
    listed = (await _search(agent, ""))["functions"]
    assert sorted(item["name"] for item in listed) == ["demo_call_tool", "demo_connection_status", "read_tool_output"]
    assert "demo_list_tools" in built["mcp_demo"].functions


@pytest.mark.parametrize(
    ("provider", "model_id"),
    [("anthropic", "claude-opus-5"), ("codex", "gpt-6-astra"), ("openai", "gpt-6-astra")],
)
def test_native_tool_search_keeps_deferred_toolkit_instructions_in_the_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model_id: str,
) -> None:
    """Native search expands only definitions, so a deferred toolkit's instructions stay in the prompt, once."""
    instruction_marker = _install_update_awareness_status(monkeypatch)
    raw = _base_config_data()
    raw["models"]["native"] = {"provider": provider, "id": model_id}  # type: ignore[index]
    raw["agents"]["code"]["model"] = "native"  # type: ignore[index]
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        {"update_awareness": {"defer": True}},
        {"chat_ui": {"defer": True, "enable_show_canvas": True, "include_tools": ["show_canvas"]}},
    ]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)

    assert _native_deferred_names(agent) == {"get_mindroom_update_status", "read_tool_output", "show_canvas"}
    prompt = _build_prompt(agent)
    assert prompt.count(instruction_marker) == prompt.count(_CANVAS_EXAMPLE_BULLET) == 1
    (function,) = _toolkit(agent, "update_awareness").functions
    assert instruction_marker not in (function.description or "")


def test_defer_toolkit_splits_instructions_between_portable_and_native_search() -> None:
    """Portable search moves toolkit instructions to tool_search; native search keeps them for the prompt."""

    def deferred_tool() -> str:
        """Do the deferred thing."""
        return "deferred"

    toolkit = Toolkit(name="deferred", tools=[deferred_tool], instructions="DEFERRED_TOOLKIT_INSTRUCTIONS")
    adapted = adapt_toolkit(toolkit)

    portable_deferral, portable_deferred = defer_toolkit("deferred", "", adapted, portable_search=True)
    assert portable_deferral.instructions == "DEFERRED_TOOLKIT_INSTRUCTIONS"
    assert portable_deferred.instructions is None

    native_deferral, native_deferred = defer_toolkit("deferred", "", adapted, portable_search=False)
    assert native_deferral.instructions is None
    assert native_deferred.instructions == "DEFERRED_TOOLKIT_INSTRUCTIONS"
    assert [function.description for function in native_deferred.functions] == ["Do the deferred thing."]


def test_instruction_suppression_uses_deferred_toolkit_identity() -> None:
    """A name collision must not suppress instructions from an active toolkit."""

    def active_tool() -> str:
        return "active"

    def deferred_tool() -> str:
        return "deferred"

    active_toolkit_marker = "ACTIVE_TOOLKIT_INSTRUCTIONS"
    active_toolkit = Toolkit(name="active", instructions=active_toolkit_marker)
    active_toolkit.functions["shared_tool"] = active_tool
    deferred_toolkit = Toolkit(name="deferred", instructions="DEFERRED_TOOLKIT_INSTRUCTIONS")
    deferred_toolkit.functions["shared_tool"] = deferred_tool
    _deferral, deferred = defer_toolkit("deferred", "", adapt_toolkit(deferred_toolkit), portable_search=True)

    assert toolkit_instructions((adapt_toolkit(active_toolkit), deferred)) == (active_toolkit_marker,)


def test_native_tool_search_keeps_initial_toolkit_instructions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An initial deferred toolkit should keep its instructions inline."""
    instruction_marker = _install_update_awareness_status(monkeypatch)
    raw = _base_config_data()
    raw["models"]["claude"] = {"provider": "anthropic", "id": "claude-opus-5"}  # type: ignore[index]
    raw["agents"]["code"]["model"] = "claude"  # type: ignore[index]
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        {"update_awareness": {"defer": True, "initial": True}},
    ]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)
    instructions = _toolkit(agent, "update_awareness").instructions

    assert instructions is not None
    assert instruction_marker in instructions
    assert instruction_marker in _build_prompt(agent)
    assert _native_deferred_names(agent) == frozenset()


def test_native_tool_search_drops_toolkit_emptied_by_include_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Final assembly should discard a toolkit with no provider-visible functions."""
    instruction_marker = _install_update_awareness_status(monkeypatch)
    raw = _base_config_data()
    raw["models"]["claude"] = {"provider": "anthropic", "id": "claude-opus-5"}  # type: ignore[index]
    raw["agents"]["code"]["model"] = "claude"  # type: ignore[index]
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        {"update_awareness": {"defer": True, "include_tools": []}},
    ]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)

    assert "update_awareness" not in _toolkit_names(agent)
    assert instruction_marker not in _build_prompt(agent)
    assert _native_deferred_names(agent) == frozenset()


@pytest.mark.asyncio
async def test_portable_tool_search_returns_rendered_toolkit_instructions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deferred toolkit's instructions leave the system prompt and arrive with its search results."""
    instruction_marker = _install_update_awareness_status(monkeypatch)
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{"update_awareness": {"defer": True}}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)

    assert instruction_marker not in _build_prompt(agent)
    payload = await _search(agent, "update_awareness")
    assert instruction_marker in payload["instructions"]["update_awareness"]
    # Portable search shows them beside the definitions, so the descriptions do not repeat them.
    assert all(
        instruction_marker not in (function.description or "")
        for function in _toolkit(agent, "update_awareness").functions
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("code_mode", ["eager", "filtered", "deferred"])
async def test_tool_search_suggests_code_mode_only_when_eager(tmp_path: Path, code_mode: str) -> None:
    """A filtered or deferred Code Mode function must not be recommended as an alternative."""
    raw = _base_config_data()
    code_tool = {"code_mode": {"defer": True}} if code_mode == "deferred" else "code_mode"
    raw["agents"]["code"]["tools"] = [code_tool, {"calculator": {"defer": True}}]  # type: ignore[index]
    agent = _code_agent(
        _validated_config(tmp_path, raw),
        tmp_path,
        tool_function_filter=lambda function: code_mode != "filtered" or function.name != "code_mode",
    )

    assert ("code_mode" in _function_names(agent)) is (code_mode != "filtered")
    assert ("code_mode" in _portable_deferred_names(agent)) is (code_mode == "deferred")
    usage = str((await _search(agent, "calculator"))["usage"])
    assert ("Code Mode-compatible tools, prefer one code_mode snippet" in usage) is (code_mode == "eager")
    assert ("use search_tools(query) inside the snippet" in usage) is (code_mode == "eager")


@pytest.mark.parametrize(
    ("tool_entry", "excluded"),
    [
        ("chat_ui", ("show_canvas", "read_canvas_state")),
        ({"chat_ui": {"enable_show_canvas": True}}, ()),
        ({"chat_ui": {"enable_show_canvas": True, "exclude_tools": ["open_ui"]}}, ("open_ui",)),
        ({"chat_ui": {"enable_show_canvas": True, "exclude_tools": ["read_canvas_state"]}}, ("read_canvas_state",)),
    ],
)
def test_chat_ui_instructions_map_only_the_enabled_functions(
    tmp_path: Path,
    tool_entry: object,
    excluded: tuple[str, ...],
) -> None:
    """The agent's prompt names what each chat_ui function works on, and nothing it cannot call.

    Canvases are opt-in, so a plain chat_ui entry neither has show_canvas nor describes it.
    """
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [tool_entry]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)
    prompt = _build_prompt(agent)

    assert "chat_ui only affects MindRoom Chat" in prompt
    for name in builtin_tool_registry().entries["chat_ui"].function_names:
        assert f"\n- {name}(" not in prompt
    assert prompt.count(_CANVAS_EXAMPLE_BULLET) == ("show_canvas" not in excluded)
    assert ("Use read_canvas_state" in prompt) == ("read_canvas_state" not in excluded)
    has_website_hint = not {"show_canvas", "open_ui"}.intersection(excluded)
    assert ("first call shows the Computer panel if available" in prompt) is has_website_hint
    if has_website_hint:
        assert f"{_CANVAS_EXAMPLE_BULLET}\n- To show a real website," in prompt


@pytest.mark.parametrize(
    ("options", "named"),
    [
        ({"enable_show_canvas": True}, False),
        ({"enable_canvas_libraries": True}, False),
        ({"enable_show_canvas": True, "enable_canvas_libraries": True}, True),
        ({"enable_show_canvas": True, "enable_canvas_libraries": True, "exclude_tools": ["show_canvas"]}, False),
    ],
)
def test_chat_ui_names_the_canvas_library_source_only_for_an_agent_with_canvases(
    tmp_path: Path,
    options: dict[str, object],
    named: bool,
) -> None:
    """Pages that load libraries break where Chat blocks them, so the source is opt-in like canvases."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{"chat_ui": options}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)
    prompt = _build_prompt(agent)

    assert ("https://cdn.jsdelivr.net/npm/" in prompt) is named


def test_chat_ui_remote_assets_replace_the_library_hint(tmp_path: Path) -> None:
    """Remote assets include the library source, so the agent is not told that no other source works."""
    raw = _base_config_data()
    options = {"enable_show_canvas": True, "enable_canvas_libraries": True, "enable_canvas_remote_assets": True}
    raw["agents"]["code"]["tools"] = [{"chat_ui": options}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    prompt = _build_prompt(_code_agent(config, tmp_path))

    assert "from any https: address" in prompt
    assert "no other source works" not in prompt


@pytest.mark.parametrize(
    ("options", "named"),
    [
        ({"enable_show_canvas": True}, False),
        ({"enable_canvas_remote_assets": True}, False),
        ({"enable_show_canvas": True, "enable_canvas_remote_assets": True}, True),
        ({"enable_show_canvas": True, "enable_canvas_remote_assets": True, "exclude_tools": ["show_canvas"]}, False),
    ],
)
def test_chat_ui_names_remote_assets_only_for_an_agent_with_canvases(
    tmp_path: Path,
    options: dict[str, object],
    named: bool,
) -> None:
    """Remote asset guidance needs both the deployment opt-in and an offered show_canvas."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{"chat_ui": options}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)
    prompt = _build_prompt(agent)

    hint = (
        "Canvas pages may load images, styles, fonts, media, and scripts from any https: address "
        "(e.g. real site assets); data fetches, workers, and nested frames stay blocked."
    )
    assert (hint in prompt) is named
    assert ("from any https: address" in prompt) is named
    if "exclude_tools" in options:
        assert _CANVAS_EXAMPLE_BULLET not in prompt


@pytest.mark.asyncio
async def test_tool_search_avoids_chat_ui_browser_false_positives_and_finds_screenshot(tmp_path: Path) -> None:
    """Tool search ranks browser tools first and does not mistake canvases for websites."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        {"chat_ui": {"enable_show_canvas": True, "defer": True}},
        {"browser": {"defer": True}},
    ]
    config = _validated_config(tmp_path, raw)
    agent = _code_agent(config, tmp_path)

    browser_matches = [m["name"] for m in cast("list[dict[str, str]]", (await _search(agent, "browser"))["matches"])]
    assert set(browser_matches[:2]) == {"browser_read", "browser_control"}
    assert {"find_ui", "show_canvas", "read_canvas_state"}.isdisjoint(browser_matches)

    screenshot_matches = [
        m["name"] for m in cast("list[dict[str, str]]", (await _search(agent, "screenshot"))["matches"])
    ]
    assert screenshot_matches[0] == "browser_read"

    logs_matches = [m["name"] for m in cast("list[dict[str, str]]", (await _search(agent, "logs"))["matches"])]
    assert logs_matches[0] == "browser_read"

    for noisy_word in ("jobs", "messages", "copy", "account"):
        names = [m["name"] for m in cast("list[dict[str, str]]", (await _search(agent, noisy_word))["matches"])]
        assert "show_canvas" not in names

    help_matches = (await _search(agent, "how does MindRoom Chat work"))["matches"]
    assert help_matches[0]["name"] == "find_ui"

    assert _CANVAS_EXAMPLE_BULLET not in _build_prompt(agent)
    assert (await _search(agent, "show_canvas"))["instructions"]["chat_ui"].count(_CANVAS_EXAMPLE_BULLET) == 1


@pytest.mark.asyncio
async def test_tool_search_distinguishes_nearby_intents(tmp_path: Path) -> None:
    """Natural-language queries find the intended tool against real read and control siblings."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{name: {"defer": True}} for name in ("browser", "desktop", "triggers")]  # type: ignore[index]
    agent = _code_agent(_validated_config(tmp_path, raw), tmp_path)
    queries = {
        "List the tabs and console logs in the worker browser": "browser_read",
        "Inspect the active app window on my paired desktop": "desktop_read",
        "List my configured triggers and recent firings": "triggers_read",
        "Watch for new messages in this room": "triggers_write",
    }
    assert set(queries.values()) | {"browser_control", "desktop_control"} <= _portable_deferred_names(agent)
    for query, expected in queries.items():
        matches = cast("list[dict[str, str]]", (await _search(agent, query))["matches"])
        assert matches, query
        assert matches[0]["name"] == expected, query


@pytest.mark.parametrize(
    ("filter_name", "retired"),
    [("exclude_tools", "open_panel"), ("include_tools", "open_settings")],
)
def test_retired_chat_ui_filter_names_require_open_ui(tmp_path: Path, filter_name: str, retired: str) -> None:
    """Authored filters must name open_ui rather than retired functions."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{"chat_ui": {filter_name: [retired]}}]  # type: ignore[index]
    with pytest.raises(ConfigRuntimeValidationError, match=rf"{retired}.*open_ui"):
        _validated_config(tmp_path, raw)


def test_retired_chat_ui_approval_requires_equivalent_open_ui_policy(tmp_path: Path) -> None:
    """A legacy rule must not stop gating the equivalent tool after retirement."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = ["chat_ui"]  # type: ignore[index]
    rules = [{"match": "open_settings", "action": "require_approval"}]
    raw["tool_approval"] = {"rules": rules}
    with pytest.raises(ConfigRuntimeValidationError, match=r"open_settings.*open_ui"):
        _validated_config(tmp_path, raw)

    rules.extend({"match": name, "action": "require_approval"} for name in ("open_panel", "open_ui"))
    config = _validated_config(tmp_path, raw)
    assert [rule.match for rule in config.tool_approval.rules] == ["open_settings", "open_panel", "open_ui"]


@pytest.mark.parametrize(
    ("match", "argument", "value", "retired", "destination"),
    [
        ("open_*", "panel", "computer", "open_panel", "room/panel/computer"),
        ("open_*", "section", "account", "open_settings", "settings/account"),
        (["open_panel", "open_ui"], "panel", "computer", "open_panel", "room/panel/computer"),
    ],
    ids=["wildcard-panel", "wildcard-section", "list-panel"],
)
def test_retired_chat_ui_approval_arguments_require_destination(
    tmp_path: Path,
    match: str | list[str],
    argument: str,
    value: str,
    retired: str,
    destination: str,
) -> None:
    """A shared name match does not preserve approval filters on retired arguments."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = ["chat_ui"]  # type: ignore[index]
    raw["tool_approval"] = {
        "rules": [
            {"match": "find_ui", "action": "auto_approve"},
            {"match": match, "arguments": {argument: value}, "action": "require_approval"},
        ],
    }
    with pytest.raises(
        ConfigRuntimeValidationError,
        match=rf"tool_approval\.rules\[1\].*{retired}.*{argument}.*open_ui.*"
        + re.escape(f"arguments: {{destination: {destination}}}"),
    ):
        _validated_config(tmp_path, raw)


@pytest.mark.parametrize("destination", ["room/panel/computer", "settings/account"])
def test_chat_ui_approval_accepts_destination_and_unrelated_panel_filters(tmp_path: Path, destination: str) -> None:
    """Destination rules work, and filters that cannot target the old built-ins remain valid."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = ["chat_ui"]  # type: ignore[index]
    raw["tool_approval"] = {
        "rules": [
            {"match": "open_ui", "arguments": {"destination": destination}, "action": "require_approval"},
            {"match": ["open_ui", "plugin_panel"], "arguments": {"panel": "computer"}, "action": "require_approval"},
            {
                "match": "open_*",
                "arguments": {"panel": "computer"},
                "mcp_read_only": True,
                "action": "require_approval",
            },
        ],
    }
    rule, *_ = _validated_config(tmp_path, raw).tool_approval.rules
    assert rule.fixed_arguments_match({"destination": destination}) == "full"


def test_excluding_a_disabled_chat_ui_function_keeps_the_toolkit(tmp_path: Path) -> None:
    """An operator may exclude show_canvas defensively; that must not drop the other chat_ui functions."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{"chat_ui": {"exclude_tools": ["show_canvas"]}}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)

    assert sorted(function.name for function in _toolkit(agent, "chat_ui").functions) == [
        "find_ui",
        "open_ui",
    ]


@pytest.mark.parametrize(
    ("options", "available"),
    [
        ({"include_tools": ["find_ui"]}, "find_ui"),
        ({"include_tools": ["open_ui"]}, "open_ui"),
        ({"enable_show_canvas": True, "include_tools": ["show_canvas"]}, "show_canvas"),
    ],
)
def test_chat_ui_instructions_never_point_at_a_missing_function(
    tmp_path: Path,
    options: dict[str, object],
    available: str,
) -> None:
    """With one function left, neither the map nor the function's own description names another."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{"chat_ui": options}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)
    instructions = _toolkit(agent, "chat_ui").instructions
    description = offered_function(agent, available).description

    assert instructions is not None
    assert description is not None
    for name in set(builtin_tool_registry().entries["chat_ui"].function_names) - {available}:
        assert name not in instructions
        assert name not in description
    assert "a canvas cannot." not in instructions
    prompt = _build_prompt(agent)
    assert "chat_ui only affects MindRoom Chat" in prompt
    assert prompt.count(_CANVAS_EXAMPLE_BULLET) == (available == "show_canvas")


@pytest.mark.parametrize("narrowed_by", ["function_filter", "persona", "approval"])
def test_chat_ui_instructions_name_only_the_functions_a_narrowed_agent_is_offered(
    tmp_path: Path,
    narrowed_by: str,
) -> None:
    """The persona list, the function filter, and approval hiding drop dynamic hints for omitted functions."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        {"chat_ui": {"enable_show_canvas": True, "enable_canvas_libraries": True}},
    ]
    if narrowed_by == "approval":
        raw["tool_approval"] = {
            "rules": [
                {"match": "show_canvas", "action": "require_approval"},
                {"match": "read_canvas_state", "action": "require_approval"},
            ],
        }
    config = _validated_config(tmp_path, raw)
    narrowing: dict[str, Any] = {
        "function_filter": {"tool_function_filter": lambda function: function.name == "open_ui"},
        "persona": {
            "persona": SubagentPersona(
                source_kind="inline",
                source_name="",
                system_prompt="You open settings.",
                tools=("chat_ui.open_ui",),
            ),
        },
        "approval": {},
    }[narrowed_by]

    agent = _code_agent(config, tmp_path, **narrowing)
    chat_ui = _toolkit(agent, "chat_ui")

    expected = ["find_ui", "open_ui"] if narrowed_by == "approval" else ["open_ui"]
    assert [function.name for function in chat_ui.functions] == expected
    for text in (_build_prompt(agent), chat_ui.guidance or ""):
        assert "chat_ui only affects MindRoom Chat" in text
        assert ("Use find_ui before answering how MindRoom Chat works" in text) == ("find_ui" in expected)
        assert "a canvas cannot." not in text
        assert "https://cdn.jsdelivr.net/npm/" not in text
        assert _CANVAS_EXAMPLE_BULLET not in text


@pytest.mark.parametrize(("provider", "model_id"), [("codex", "gpt-6-astra"), ("openai", "gpt-6-astra")])
def test_openai_native_tool_search_attaches_deferred_toolkits_and_skips_portable_tool_search(
    tmp_path: Path,
    provider: str,
    model_id: str,
) -> None:
    """OpenAI-native tool search attaches all deferred toolkits and drops the manager machinery."""
    raw = _base_config_data()
    raw["models"]["native_gpt"] = {"provider": provider, "id": model_id}  # type: ignore[index]
    raw["agents"]["code"]["model"] = "native_gpt"  # type: ignore[index]
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        {"sleep": {"defer": True}},
        {"calculator": {"defer": True, "initial": True}},
    ]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)

    function_names = _function_names(agent)
    assert "sleep" in function_names
    assert "calculate" in function_names
    # Lookup defers alongside sleep; the initial calculator stays eager.
    assert _native_deferred_names(agent) == frozenset({"sleep", "read_tool_output"})
    assert "tool_search" not in function_names
    assert not any(block.startswith("## Deferred Tools\n") for block in agent.prompt.instructions)


@pytest.mark.parametrize(
    ("api", "base_url"),
    [("chat_completions", None), ("responses", "http://localhost:9292/v1")],
)
def test_explicit_openai_api_uses_portable_tool_search_when_native_is_unavailable(
    tmp_path: Path,
    api: str,
    base_url: str | None,
) -> None:
    """Chat and Responses proxies must not lose deferred tools to hosted-only search."""
    raw = _base_config_data()
    raw["models"]["gpt"] = {  # type: ignore[index]
        "provider": "openai",
        "id": "gpt-6-astra",
        "api": api,
        "extra_kwargs": {"base_url": base_url},
    }
    raw["agents"]["code"]["model"] = "gpt"  # type: ignore[index]
    raw["agents"]["code"]["tools"] = [{"sleep": {"defer": True}}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)

    assert _portable_deferred_names(agent) == frozenset({"sleep", "read_tool_output"})


def test_codex_deferred_browser_uses_non_reserved_function_name(tmp_path: Path) -> None:
    """The deferred browser function must not collide with Codex's reserved browser namespace."""
    raw = _base_config_data()
    raw["models"]["codex"] = {"provider": "codex", "id": "gpt-6-astra"}  # type: ignore[index]
    raw["agents"]["code"]["model"] = "codex"  # type: ignore[index]
    raw["agents"]["code"]["tools"] = [{"browser": {"defer": True}}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)

    function_names = _function_names(agent)
    assert "browser_read" in function_names
    assert "browser_control" in function_names
    assert "browser" not in function_names
    assert _native_deferred_names(agent) == frozenset({"browser_read", "browser_control", "read_tool_output"})


def test_immutable_tool_schema_eagerly_materializes_every_deferred_tool(tmp_path: Path) -> None:
    """Voice-style immutable schemas send every deferred tool eagerly instead of through tool search."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        {"sleep": {"defer": True}},
        {"calculator": {"defer": True, "initial": True}},
    ]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path, eager_deferred_tools=True)

    function_names = _function_names(agent)
    assert "sleep" in function_names
    assert "calculate" in function_names
    assert agent.request_template.deferred_tools.names == frozenset()
    assert "tool_search" not in function_names
    assert not any(block.startswith("## Deferred Tools\n") for block in agent.prompt.instructions)


def test_eager_tool_filter_drops_fully_filtered_deferred_toolkit(tmp_path: Path) -> None:
    """Eager deferred tools cannot advertise a toolkit with no callable functions."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{"sleep": {"defer": True}}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path, eager_deferred_tools=True, tool_function_filter=lambda _function: False)

    function_names = _function_names(agent)
    assert "sleep" not in function_names
    assert "tool_search" not in function_names
    assert not any(block.startswith("## Deferred Tools\n") for block in agent.prompt.instructions)


@pytest.mark.parametrize(
    ("provider", "model_id", "extra_kwargs"),
    [
        ("openai", "gpt-4o-mini", None),
        ("openai", "gpt-6-astra", {"base_url": "http://localhost:9292/v1"}),
        ("codex", "gpt-4.1", None),
        ("anthropic", "claude-opus-4-1", None),
    ],
)
def test_unsupported_models_use_portable_tool_search(
    tmp_path: Path,
    provider: str,
    model_id: str,
    extra_kwargs: dict[str, object] | None,
) -> None:
    """Models without native search register deferred tools but send only tool_search and call_tool for them."""
    raw = _base_config_data()
    raw["models"]["default"] = {"provider": provider, "id": model_id, "extra_kwargs": extra_kwargs}  # type: ignore[index]
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        {"sleep": {"defer": True}},
        {"calculator": {"defer": True, "initial": True}},
    ]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)

    function_names = _function_names(agent)
    assert {"sleep", "calculate", "tool_search", "call_tool"} <= function_names
    assert "load_tool" not in function_names
    # The initial calculator stays eager; only sleep and lookup are hidden behind call_tool.
    assert _portable_deferred_names(agent) == frozenset({"sleep", "read_tool_output"})
    catalog = next(block for block in agent.prompt.instructions if block.startswith("## Deferred Tools\n"))
    assert f"sleep - {builtin_tool_registry().entries['sleep'].description}" in catalog
    assert "calculator" not in catalog
    assert "call_tool(name, arguments)" in catalog
    assert catalog in _build_prompt(agent)


@pytest.mark.asyncio
async def test_browser_catalog_points_at_the_deferred_chat_ui_panel(tmp_path: Path) -> None:
    """The deferred catalog and search expose Chat destinations without coupling them to browser tools."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [  # type: ignore[index]
        {"browser": {"defer": True}},
        {"chat_ui": {"defer": True}},
    ]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)

    catalog = next(block for block in agent.prompt.instructions if block.startswith("## Deferred Tools\n"))
    assert "chat_ui.open_ui" not in catalog
    assert "before explaining how MindRoom Chat works" in catalog
    assert "Computer/Members panels, Settings, Connections" in catalog
    assert (await _search(agent, "browser"))["matches"][0]["toolkit"] == "browser"
    for query in ("computer", "members", "settings", "connections"):
        assert any(match["toolkit"] == "chat_ui" for match in (await _search(agent, query))["matches"]), query


class _CrmTools(Toolkit):
    """Deferred-toolkit stand-in with two documented functions and toolkit instructions."""

    def __init__(self) -> None:
        super().__init__(
            name="crm",
            tools=[self.crm_lookup, self.crm_notes],
            instructions="Prefer exact customer IDs.",
        )

    def crm_lookup(self, customer_id: int) -> str:
        """Look up one customer record by ID."""
        return f"customer {customer_id}"

    def crm_notes(self, customer_id: int, limit: int = 5) -> str:
        """Read recent support notes about an account lookup."""
        return f"{limit} notes for {customer_id}"


class _WeatherTools(Toolkit):
    def __init__(self) -> None:
        super().__init__(name="weather", tools=[self.forecast])

    def forecast(self, city: str) -> str:
        """Return the forecast for a city."""
        return city


def _deferred(toolkit: Toolkit, description: str, domain_name: str | None = None) -> DeferredToolkit:
    """Defer ``toolkit`` and adapt it, as agent construction does, offering every function of it."""
    deferral, deferred = defer_toolkit(
        domain_name or toolkit.name,
        description,
        adapt_toolkit(toolkit),
        portable_search=True,
    )
    return DeferredToolkit(deferral, deferred.functions)


def _search_toolkit(*deferred: DeferredToolkit) -> DynamicToolsToolkit:
    return DynamicToolsToolkit(deferred_toolkits=lambda: deferred)


def test_tool_search_returns_definitions_and_toolkit_instructions() -> None:
    """Search results carry each function's full definition and its toolkit's rendered instructions."""
    toolkit = _search_toolkit(_deferred(_CrmTools(), "Customer records"))

    payload = _tool_payload(toolkit.tool_search("crm_lookup", max_results=1))

    match = payload["matches"][0]
    assert match["name"] == "crm_lookup"
    assert match["toolkit"] == "crm"
    assert match["description"] == "Look up one customer record by ID."
    assert set(match["parameters"]["properties"]) == {"customer_id"}
    assert payload["instructions"] == {"crm": "Prefer exact customer IDs."}
    assert "call_tool(name, arguments)" in payload["usage"]
    assert "message" not in payload


def test_tool_search_ranks_name_hits_over_description_hits() -> None:
    """A function-name hit ranks above a description-only hit."""
    toolkit = _search_toolkit(_deferred(_CrmTools(), "Customer records"))

    payload = _tool_payload(toolkit.tool_search("lookup"))

    assert [match["name"] for match in payload["matches"]] == ["crm_lookup", "crm_notes"]


def test_tool_search_matches_toolkit_names_and_omits_unrelated_toolkits() -> None:
    """A toolkit-name query returns that toolkit's functions and no instructions from unmatched toolkits."""
    toolkit = _search_toolkit(_deferred(_CrmTools(), "Customer records"), _deferred(_WeatherTools(), "Forecasts"))

    payload = _tool_payload(toolkit.tool_search("weather"))

    assert [match["name"] for match in payload["matches"]] == ["forecast"]
    assert "instructions" not in payload


def test_tool_search_keeps_toolkit_browsing_for_a_bare_same_name_query() -> None:
    """A bare dispatcher name also browses its toolkit while another function is offered there."""

    def weather() -> str:
        return "Current conditions"

    def historical_weather() -> str:
        return "Past conditions"

    toolkit = _search_toolkit(
        _deferred(Toolkit(name="weather", tools=[weather, _WeatherTools().forecast]), "Forecasts"),
        _deferred(Toolkit(name="archive", tools=[historical_weather]), "Weather archive"),
    )

    def names(query: str) -> list[str]:
        return [match["name"] for match in _tool_payload(toolkit.tool_search(query))["matches"]]

    assert "forecast" in names("WEATHER")
    assert names("weather.weather") == ["weather"]
    with search_definition_projection(lambda definitions: tuple(d for d in definitions if d.name != "forecast")):
        assert names("WEATHER") == ["weather"]


@pytest.mark.parametrize("domain", ["file", "filesystem"])
def test_tool_search_keeps_toolkit_browsing_for_alias_collisions(domain: str) -> None:
    """An exact bare name can also browse a toolkit by its literal name or its alias."""

    @tool(name="file")
    def document_details() -> str:
        return "Document metadata"

    def read_text() -> str:
        return "Workspace text"

    toolkit = _search_toolkit(
        _deferred(Toolkit(name="documents", tools=[document_details]), "Document index"),
        _deferred(Toolkit(name=domain, tools=[read_text]), "Workspace contents"),
    )

    for query, expected in (("FILE", ["file", "read_text"]), ("documents.file", ["file"])):
        matches = _tool_payload(toolkit.tool_search(query))["matches"]
        assert [match["name"] for match in matches] == expected


def test_tool_search_clamps_max_results() -> None:
    """max_results is clamped to at least one and at most the search limit."""
    toolkit = _search_toolkit(_deferred(_CrmTools(), "Customer records"))

    assert len(_tool_payload(toolkit.tool_search("crm", max_results=0))["matches"]) == 1
    assert len(_tool_payload(toolkit.tool_search("crm", max_results=99))["matches"]) == 2


def test_tool_search_says_when_more_functions_matched_than_it_returned() -> None:
    """A cut-off result names how many functions matched so the model can widen or narrow its search."""
    toolkit = _search_toolkit(_deferred(_CrmTools(), "Customer records"))

    truncated = _tool_payload(toolkit.tool_search("crm", max_results=1))
    complete = _tool_payload(toolkit.tool_search("crm", max_results=2))

    assert len(truncated["matches"]) == 1
    assert "2 functions matched" in truncated["message"]
    assert "max_results" in truncated["message"]
    assert "message" not in complete


def test_tool_search_at_the_result_limit_suggests_only_narrower_keywords() -> None:
    """A cut-off result at the result limit does not suggest raising max_results, which cannot return more."""

    def bulk_function(index: int) -> Callable[[], str]:
        @tool(name=f"bulk_{index}", description="Bulk operation.")
        def run() -> str:
            return "ok"

        return run

    bulk = Toolkit(name="bulk", tools=[bulk_function(index) for index in range(25)])
    toolkit = _search_toolkit(_deferred(bulk, "Bulk operations"))

    below_limit = _tool_payload(toolkit.tool_search("bulk", max_results=19))
    at_limit = _tool_payload(toolkit.tool_search("bulk", max_results=99))

    assert "max_results" in below_limit["message"]
    assert len(at_limit["matches"]) == 20
    assert "25 functions matched" in at_limit["message"]
    assert "max_results" not in at_limit["message"]


def test_tool_search_without_a_query_lists_every_deferred_function() -> None:
    """An empty query lists each deferred function's name, toolkit, and description, without definitions."""
    toolkit = _search_toolkit(_deferred(_CrmTools(), "Customer records"), _deferred(_WeatherTools(), "Forecasts"))

    payload = _tool_payload(toolkit.tool_search())

    assert payload["functions"] == [
        {"name": "crm_lookup", "toolkit": "crm", "description": "Look up one customer record by ID."},
        {"name": "crm_notes", "toolkit": "crm", "description": "Read recent support notes about an account lookup."},
        {"name": "forecast", "toolkit": "weather", "description": "Return the forecast for a city."},
    ]
    assert "matches" not in payload
    assert "message" not in payload
    assert "tool_search" in payload["usage"]


def _bulk_search_toolkit(count: int, description: str) -> DynamicToolsToolkit:
    def bulk_function(index: int) -> Callable[[], str]:
        @tool(name=f"bulk_{index}", description=description)
        def run() -> str:
            return "ok"

        return run

    bulk = Toolkit(name="bulk", tools=[bulk_function(index) for index in range(count)])
    return _search_toolkit(_deferred(bulk, "Bulk operations"))


def test_tool_search_listing_leaves_out_descriptions_before_functions() -> None:
    """A listing too large with descriptions lists every function by name and toolkit instead."""
    result = _bulk_search_toolkit(200, "x" * 200).tool_search()
    payload = _tool_payload(result)

    assert len(result.encode()) <= 16 * 1024
    assert payload["functions"][:2] == [{"name": "bulk_0", "toolkit": "bulk"}, {"name": "bulk_1", "toolkit": "bulk"}]
    assert len(payload["functions"]) == 200
    assert "Descriptions were left out" in payload["message"]


def test_tool_search_listing_stops_at_the_size_limit() -> None:
    """A listing too large even without descriptions names how many functions it left out."""
    result = _bulk_search_toolkit(1000, "Bulk operation.").tool_search("")
    payload = _tool_payload(result)

    assert len(result.encode()) <= 16 * 1024
    assert 0 < len(payload["functions"]) < 1000
    assert "description" not in payload["functions"][0]
    assert f"{len(payload['functions'])} of 1000" in payload["message"]


def test_tool_search_lists_functions_for_a_query_without_words() -> None:
    """A query with no searchable words, such as a wildcard, lists the deferred functions."""
    toolkit = _search_toolkit(_deferred(_WeatherTools(), "Forecasts"))

    assert _tool_payload(toolkit.tool_search("*"))["functions"] == [
        {"name": "forecast", "toolkit": "weather", "description": "Return the forecast for a city."},
    ]


def test_tool_search_without_matches_suggests_other_keywords() -> None:
    """An empty result tells the model how to search again."""
    toolkit = _search_toolkit(_deferred(_CrmTools(), "Customer records"))

    payload = _tool_payload(toolkit.tool_search("spreadsheet"))

    assert payload["matches"] == []
    assert "toolkit name" in payload["message"]
    assert "tool_search() without a query" in payload["message"]


def test_tool_search_shows_the_deferred_functions_the_agent_offers_when_it_searches() -> None:
    """Search reads the deferred toolkits when it runs, after the agent left out functions such as MCP collisions."""
    full = _deferred(_CrmTools(), "Customer records")
    offered = [full]
    toolkit = DynamicToolsToolkit(deferred_toolkits=lambda: offered)
    offered[0] = DeferredToolkit(full.deferral, tuple(f for f in full.functions if f.name != "crm_lookup"))

    payload = _tool_payload(toolkit.tool_search("crm"))

    assert [match["name"] for match in payload["matches"]] == ["crm_notes"]


def test_call_tool_fallback_returns_retry_guidance() -> None:
    """An unresolved call_tool call returns guidance instead of running anything."""
    toolkit = _search_toolkit(_deferred(_CrmTools(), "Customer records"))

    payload = _tool_payload(toolkit.call_tool("crm_lookpu", {"customer_id": 7}))

    assert payload["status"] == "error"
    assert "'crm_lookpu' was not called" in payload["message"]
    assert "tool_search" in payload["message"]


def test_call_tool_schema_accepts_arbitrary_argument_values() -> None:
    """call_tool's arguments must allow any JSON values, or schema-enforcing servers cannot emit real calls."""
    function = toolkit_offers(_search_toolkit(), "call_tool")

    arguments = function.parameters["properties"]["arguments"]
    object_schema = next(option for option in arguments.get("anyOf", [arguments]) if option.get("type") == "object")
    assert object_schema.get("additionalProperties", True) is True
    assert "properties" not in object_schema


def test_call_tool_schema_reaches_gemini_as_authored() -> None:
    """Gemini receives ``call_tool``'s schema unchanged, so no placeholder argument key is invented."""
    parameters = toolkit_offers(_search_toolkit(), "call_tool").parameters
    tool = ToolSpec(name="call_tool", description=None, parameters=parameters, strict=None)

    declarations = gemini_wire.function_declarations([tool])

    assert declarations == {
        "function_declarations": [{"name": "call_tool", "parameters_json_schema": dict(parameters)}],
    }
    assert "example_key" not in str(declarations)


class _GithubTools(Toolkit):
    def __init__(self) -> None:
        super().__init__(name="github", tools=[self.close_issue, self.assign_issue])

    def close_issue(self, number: int) -> str:
        """Close an issue."""
        return str(number)

    def assign_issue(self, number: int, user: str) -> str:
        """Assign an issue to a user."""
        return f"{number} {user}"


class _JiraTools(Toolkit):
    def __init__(self) -> None:
        super().__init__(name="jira", tools=[self.create_issue])

    def create_issue(self, summary: str) -> str:
        """Create an issue."""
        return summary


def test_tool_search_ranks_functions_matching_more_query_words_first() -> None:
    """A natural-language query naming the toolkit and the action finds that toolkit's function first."""
    toolkit = _search_toolkit(_deferred(_GithubTools(), "GitHub"), _deferred(_JiraTools(), "Jira"))

    matches = _tool_payload(toolkit.tool_search("jira create issue"))["matches"]

    assert (matches[0]["toolkit"], matches[0]["name"]) == ("jira", "create_issue")


@pytest.mark.parametrize(
    ("provider", "model_id"),
    [("openai", "gpt-4o-mini"), ("anthropic", "claude-opus-5")],
)
@pytest.mark.parametrize("deferred_first", [False, True])
@pytest.mark.asyncio
async def test_config_order_decides_which_same_named_function_is_registered(
    tmp_path: Path,
    provider: str,
    model_id: str,
    *,
    deferred_first: bool,
) -> None:
    """The registry uses the first toolkit's function for a name; deferral follows that owner and search offers only it."""
    plugin_root = tmp_path / "colliding_plugin"
    plugin_root.mkdir()
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "colliding_plugin", "mindroom_plugin_api": "1.35", "tools_module": "tools.py"}),
        encoding="utf-8",
    )
    (plugin_root / "tools.py").write_text(
        "from mindroom.plugin_api import ToolCategory, ToolFileAccess, Toolkit, register_tool_with_metadata, tool\n"
        "class _FirstTools(Toolkit):\n"
        "    name = 'first_search'\n"
        "    @tool\n"
        "    def shared_search(self, query: str) -> str:\n"
        "        return query\n"
        "class _SecondTools(Toolkit):\n"
        "    name = 'second_search'\n"
        "    @tool\n"
        "    def shared_search(self, query: str) -> str:\n"
        "        return query\n"
        "@register_tool_with_metadata(name='first_search', display_name='First', description='First', "
        "category=ToolCategory.RESEARCH, file_access=ToolFileAccess.NONE, function_names=('shared_search',))\n"
        "def first_tools(): return _FirstTools\n"
        "@register_tool_with_metadata(name='second_search', display_name='Second', description='Second', "
        "category=ToolCategory.RESEARCH, file_access=ToolFileAccess.NONE, function_names=('shared_search',))\n"
        "def second_tools(): return _SecondTools\n",
        encoding="utf-8",
    )
    raw = _base_config_data()
    raw["plugins"] = [{"path": str(plugin_root)}]
    raw["models"]["default"] = {"provider": provider, "id": model_id}  # type: ignore[index]
    tools: list[object] = ["first_search", {"second_search": {"defer": True}}]
    raw["agents"]["code"]["tools"] = tools[::-1] if deferred_first else tools  # type: ignore[index]
    config = _validated_config(tmp_path, raw)
    from mindroom.tool_system.plugins import refresh_plugins  # noqa: PLC0415

    refresh_plugins(config, _runtime_paths(tmp_path))
    agent = _code_agent(config, tmp_path)

    assert ("shared_search" in agent.request_template.deferred_tools.names) is deferred_first
    if "tool_search" in _function_names(agent):
        matches = (await _search(agent, "shared_search"))["matches"]
        offered = [match["toolkit"] for match in matches if match["name"] == "shared_search"]
        assert offered == (["second_search"] if deferred_first else [])


def test_explicit_dynamic_tools_entry_is_ignored_where_call_tool_cannot_be_rewritten(tmp_path: Path) -> None:
    """Native tool search never rewrites call_tool, so an authored dynamic_tools entry must not offer it."""
    raw = _base_config_data()
    raw["models"]["claude"] = {"provider": "anthropic", "id": "claude-opus-5"}  # type: ignore[index]
    raw["agents"]["code"]["model"] = "claude"  # type: ignore[index]
    raw["agents"]["code"]["tools"] = [{"sleep": {"defer": True}}, "dynamic_tools"]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)

    function_names = _function_names(agent)
    assert "call_tool" not in function_names
    assert "tool_search" not in function_names


@pytest.mark.parametrize(
    ("provider", "model_id"),
    [("openai", "gpt-4o-mini"), ("anthropic", "claude-opus-5")],
)
def test_request_estimate_leaves_out_hidden_deferred_definitions(
    tmp_path: Path,
    provider: str,
    model_id: str,
) -> None:
    """The history budget must not charge definitions that tool search keeps off the request, as its route sizes it."""

    def estimate(tools: list[object]) -> int:
        raw = _base_config_data()
        raw["models"]["default"] = {"provider": provider, "id": model_id}  # type: ignore[index]
        raw["agents"]["code"]["tools"] = tools  # type: ignore[index]
        config = _validated_config(tmp_path, raw)
        agent = _code_agent(config, tmp_path)
        request = replace(
            agent.request_template,
            messages=tuple(prompt_for_turn(agent)),
            tools=PreparedTools(functions=agent.spec.functions).specs(),
        )
        return agent.spec.model.request_tokens(request)

    base = estimate(["sleep"])
    eager = estimate(["sleep", "github"])
    deferred = estimate(["sleep", {"github": {"defer": True}}])

    assert deferred - base < (eager - base) / 4


def test_tool_search_exact_name_match_ignores_case() -> None:
    """An exact query for an MCP function returns just its schema, retaining its original casing."""

    def getIssue_v2(number: int) -> str:  # noqa: N802
        return str(number)

    def getIssue(number: int) -> str:  # noqa: N802
        return str(number)

    camel = Toolkit(
        name="camel",
        tools=[getIssue_v2, getIssue],
    )
    toolkit = _search_toolkit(_deferred(camel, "Camel"))

    matches = _tool_payload(toolkit.tool_search("  GETISSUE  "))["matches"]

    assert [match["name"] for match in matches] == ["getIssue"]


def test_tool_search_keeps_case_colliding_exact_names() -> None:
    """A case-insensitive exact query may name two different MCP functions in one toolkit."""

    @tool(name="getIssue")
    def get_issue() -> str:
        return "Current issue"

    @tool(name="getissue")
    def legacy_get_issue() -> str:
        return "Legacy issue"

    toolkit = _search_toolkit(_deferred(Toolkit(name="issues", tools=[get_issue, legacy_get_issue]), "Issue tracker"))

    matches = _tool_payload(toolkit.tool_search("issues.GETISSUE"))["matches"]

    assert {match["name"] for match in matches} == {"getIssue", "getissue"}


@pytest.mark.parametrize("query", ["shared", "shared.alpha_tool"])
def test_tool_search_joins_instructions_of_toolkits_sharing_one_entry(query: str) -> None:
    """One authored entry can expand to several toolkits; none of their instructions may be dropped."""

    def alpha_tool() -> str:
        return "a"

    def beta_tool() -> str:
        return "b"

    first = Toolkit(
        name="first",
        tools=[alpha_tool],
        instructions="Use alpha.",
    )
    second = Toolkit(
        name="second",
        tools=[beta_tool],
        instructions="Use beta.",
    )
    toolkit = _search_toolkit(_deferred(first, "Shared", "shared"), _deferred(second, "Shared", "shared"))

    payload = _tool_payload(toolkit.tool_search(query))

    assert payload["instructions"] == {"shared": "Use alpha.\n\nUse beta."}


def test_tool_search_verbose_docstring_does_not_hijack_queries() -> None:
    """BM25 length normalization and multi-term noise pruning stop verbose tools from hijacking searches."""
    verbose_body = (
        "Render interactive charts, dashboards, and widgets in the side panel for web previews and share flows. "
        + " ".join(f"canvas layout detail {index}" for index in range(130))
        + " Supports web embeds, web theming, and team share views inside the panel."
    )

    @tool(name="show_canvas", description=verbose_body)
    def show_canvas(html: str) -> str:
        return html

    @tool(name="serper_search", description="Search the web using Serper.")
    def serper_search(query: str) -> str:
        return query

    @tool(name="serper_scrape", description="Scrape a web page.")
    def serper_scrape(url: str) -> str:
        return url

    @tool(name="publish_report", description="Publish a report and get a public share link.")
    def publish_report(markdown: str) -> str:
        return markdown

    deferred = (
        _deferred(Toolkit(name="chat_ui", tools=[show_canvas]), "Interactive chat side panels"),
        _deferred(Toolkit(name="serper", tools=[serper_search, serper_scrape]), "Web search and scraping"),
        _deferred(Toolkit(name="report_publishing", tools=[publish_report]), "Publish reports to public links"),
    )

    serper_matches = _tool_payload(_search_toolkit(*deferred).tool_search("serper search web scrape"))["matches"]
    assert {match["name"] for match in serper_matches} == {"serper_search", "serper_scrape"}

    report_matches = _tool_payload(_search_toolkit(*deferred).tool_search("report publishing public link share"))[
        "matches"
    ]
    assert [match["name"] for match in report_matches] == ["publish_report"]

    web_matches = _tool_payload(_search_toolkit(*deferred).tool_search("web"))["matches"]
    assert {match["name"] for match in web_matches[:2]} == {"serper_search", "serper_scrape"}
    assert web_matches[-1]["name"] == "show_canvas"


def test_tool_search_stemming_camelcase_aliases_and_stop_words() -> None:
    """Search stems plurals, splits camelCase, expands toolkit aliases, and handles stop-word-only queries."""

    @tool(name="show_canvas", description="Render a panel.")
    def show_canvas() -> str:
        return "ok"

    @tool(name="html_parser", description="Parse markup.")
    def html_parser() -> str:
        return "ok"

    @tool(name="run_query", description="Execute a database query.")
    def run_query() -> str:
        return "ok"

    @tool(name="web_search", description="Search pages.")
    def web_search() -> str:
        return "ok"

    @tool(name="check_access", description="Inspect access class.")
    def check_access() -> str:
        return "ok"

    @tool(name="read_file", description="Read contents from disk.")
    def read_file() -> str:
        return "ok"

    deferred = (
        _deferred(_JiraTools(), "Jira"),
        _deferred(Toolkit(name="chat_ui", tools=[show_canvas]), "Chat panels"),
        _deferred(
            Toolkit(name="web_tools", tools=[html_parser, run_query, web_search, check_access]),
            "Web helpers",
        ),
        _deferred(Toolkit(name="filesystem", tools=[read_file]), "Workspace files"),
    )

    assert _tool_payload(_search_toolkit(*deferred).tool_search("issues"))["matches"][0]["name"] == "create_issue"
    assert _tool_payload(_search_toolkit(*deferred).tool_search("queries"))["matches"][0]["name"] == "run_query"
    assert _tool_payload(_search_toolkit(*deferred).tool_search("searches"))["matches"][0]["name"] == "web_search"
    assert _tool_payload(_search_toolkit(*deferred).tool_search("classes"))["matches"][0]["name"] == "check_access"
    assert _tool_payload(_search_toolkit(*deferred).tool_search("access"))["matches"][0]["name"] == "check_access"
    assert _tool_payload(_search_toolkit(*deferred).tool_search("showCanvas"))["matches"][0]["name"] == "show_canvas"
    assert _tool_payload(_search_toolkit(*deferred).tool_search("HTMLParser"))["matches"][0]["name"] == "html_parser"
    assert _tool_payload(_search_toolkit(*deferred).tool_search("coding read"))["matches"][0]["name"] == "read_file"

    stop_only = _tool_payload(_search_toolkit(*deferred).tool_search("the and of"))
    assert stop_only["matches"] == []
    assert "functions" not in stop_only


def test_tool_search_within_turn_dedup_stubs_repeats_and_omits_repeated_instructions() -> None:
    """Exploratory repeat searches stub already-returned schemas and omit already-sent domain instructions."""
    toolkit = _search_toolkit(_deferred(_CrmTools(), "Customer records"))

    first = _tool_payload(toolkit.tool_search("crm", max_results=1))
    assert first["matches"][0]["name"] == "crm_lookup"
    assert "description" in first["matches"][0]
    assert "parameters" in first["matches"][0]
    assert "already_returned" not in first["matches"][0]
    assert first["instructions"] == {"crm": "Prefer exact customer IDs."}

    second = _tool_payload(toolkit.tool_search("crm", max_results=2))
    assert second["matches"][0] == {"name": "crm_lookup", "toolkit": "crm", "already_returned": True}
    assert second["matches"][1]["name"] == "crm_notes"
    assert "description" in second["matches"][1]
    assert "parameters" in second["matches"][1]
    assert "already_returned" not in second["matches"][1]
    assert "instructions" not in second
    assert "call_tool(name, arguments)" in second["usage"]
    assert "exact name" in second["usage"]

    third = _tool_payload(toolkit.tool_search("customer lookup"))
    assert third["matches"] == [
        {"name": "crm_lookup", "toolkit": "crm", "already_returned": True},
        {"name": "crm_notes", "toolkit": "crm", "already_returned": True},
    ]
    assert "instructions" not in third


def test_tool_search_exact_name_query_bypasses_dedup_and_returns_instructions() -> None:
    """Exact bare or dotted queries re-emit only the requested schema and its domain instructions."""
    toolkit = _search_toolkit(_deferred(_CrmTools(), "Customer records"))
    _tool_payload(toolkit.tool_search("crm"))

    for exact_query in ("crm_lookup", "CRM.CRM_LOOKUP"):
        payload = _tool_payload(toolkit.tool_search(exact_query))
        assert [match["name"] for match in payload["matches"]] == ["crm_lookup"]
        exact_match = payload["matches"][0]
        assert exact_match["description"] == "Look up one customer record by ID."
        assert set(exact_match["parameters"]["properties"]) == {"customer_id"}
        assert "already_returned" not in exact_match
        assert payload["instructions"] == {"crm": "Prefer exact customer IDs."}
        assert "already_returned" not in payload["usage"]


def test_tool_search_fresh_toolkit_instance_has_no_cross_turn_dedup() -> None:
    """Each turn gets a fresh DynamicToolsToolkit, so dedup state never leaks across turns."""
    deferred = (_deferred(_CrmTools(), "Customer records"),)

    turn_one = _search_toolkit(*deferred)
    _tool_payload(turn_one.tool_search("crm"))

    turn_two = _search_toolkit(*deferred)
    payload = _tool_payload(turn_two.tool_search("crm"))
    assert [match["name"] for match in payload["matches"]] == ["crm_lookup", "crm_notes"]
    assert all("parameters" in match and "already_returned" not in match for match in payload["matches"])
    assert payload["instructions"] == {"crm": "Prefer exact customer IDs."}


@pytest.mark.asyncio
@pytest.mark.parametrize("detached", [False, True], ids=["agent-run", "detached"])
async def test_tool_search_dedup_is_scoped_per_run_on_reused_toolkit(*, detached: bool) -> None:
    """A reused DynamicToolsToolkit deduplicates within one run without leaking state into another."""
    toolkit = _search_toolkit(_deferred(_CrmTools(), "Customer records"))
    search_fn = toolkit_offers(toolkit, "tool_search")
    first_run = loop_context()

    async def search(run: RunContext, query: str) -> dict[str, Any]:
        context = (
            ToolCallContext(run_id=run.run_id, session_id=run.session_id, user_id=run.user_id)
            if detached
            else run.call_context("search")
        )
        result = await run_tool_call(search_fn, {"query": query}, context, middleware=())
        assert result.succeeded
        return _tool_payload(cast("str", result.value))

    run_one_first = await search(first_run, "crm")
    assert all("parameters" in match and "already_returned" not in match for match in run_one_first["matches"])
    assert run_one_first["instructions"] == {"crm": "Prefer exact customer IDs."}

    run_two = await search(replace(first_run, run_id="run-2"), "crm")
    assert run_two == run_one_first

    run_one_repeat = await search(first_run, "customer lookup")
    assert run_one_repeat["matches"] == [
        {"name": "crm_lookup", "toolkit": "crm", "already_returned": True},
        {"name": "crm_notes", "toolkit": "crm", "already_returned": True},
    ]
    assert "instructions" not in run_one_repeat


def test_tool_search_preserves_unsplit_camelcase_spelling_for_branded_toolkits() -> None:
    """CamelCase terms match both compound toolkit names (Crawl4AI, GitHub) and split snake_case names."""

    @tool(name="crawl_url", description="Fetch markdown from a webpage.")
    def crawl_url(url: str) -> str:
        return url

    @tool(name="ai_summarize", description="Summarize text with AI.")
    def ai_summarize(text: str) -> str:
        return text

    @tool(name="fetch_page", description="Extract page content using Crawl4AI.")
    def fetch_page(url: str) -> str:
        return url

    @tool(name="git_status", description="Show working tree status.")
    def git_status() -> str:
        return "clean"

    @tool(name="show_canvas", description="Render a canvas panel.")
    def show_canvas() -> str:
        return "ok"

    @tool(name="canvas_only", description="Inspect a canvas.")
    def canvas_only() -> str:
        return "ok"

    deferred = (
        _deferred(Toolkit(name="crawl4ai", tools=[crawl_url]), "Web crawling"),
        _deferred(Toolkit(name="ai_helper", tools=[ai_summarize]), "AI text helper"),
        _deferred(Toolkit(name="scraper", tools=[fetch_page]), "Page extraction"),
        _deferred(_GithubTools(), "GitHub"),
        _deferred(Toolkit(name="git", tools=[git_status]), "Local git"),
        _deferred(_JiraTools(), "Jira"),
        _deferred(Toolkit(name="chat_ui", tools=[show_canvas, canvas_only]), "Chat panels"),
    )

    crawl_matches = _tool_payload(_search_toolkit(*deferred).tool_search("Crawl4AI"))["matches"]
    assert crawl_matches[0]["name"] == "crawl_url"

    lower_crawl_matches = _tool_payload(_search_toolkit(*deferred).tool_search("crawl4ai"))["matches"]
    assert {"crawl_url", "fetch_page"} <= {match["name"] for match in lower_crawl_matches}

    github_matches = _tool_payload(_search_toolkit(*deferred).tool_search("GitHub"))["matches"]
    assert [match["toolkit"] for match in github_matches[:2]] == ["github", "github"]

    github_issue_matches = _tool_payload(_search_toolkit(*deferred).tool_search("GitHub issue"))["matches"]
    assert github_issue_matches[0]["toolkit"] == "github"

    canvas_matches = _tool_payload(_search_toolkit(*deferred).tool_search("showCanvas"))["matches"]
    assert canvas_matches[0]["name"] == "show_canvas"


def test_call_tool_fallback_accepts_non_object_arguments() -> None:
    """An unresolved call with list arguments still gets the retry guidance, not a validation error."""
    function = toolkit_offers(_search_toolkit(), "call_tool")

    result = function.entrypoint(name="crm_lookup", arguments=[7])

    assert "'crm_lookup' was not called" in _tool_payload(result)["message"]


def test_call_tool_fallback_takes_a_name_of_any_type() -> None:
    """The fallback takes the model's arguments as sent, so a name that is no string still gets the guidance."""
    function = toolkit_offers(_search_toolkit(), "call_tool")

    assert "'7' was not called" in _tool_payload(function.entrypoint(name=7))["message"]


def test_search_toolkit_construction_failure_does_not_stop_the_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Like every other toolkit, a failing search toolkit is skipped instead of failing agent creation."""

    def broken(**_kwargs: object) -> DynamicToolsToolkit:
        msg = "synthetic construction failure"
        raise RuntimeError(msg)

    monkeypatch.setattr("mindroom.custom_tools.dynamic_tools.DynamicToolsToolkit", broken)
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = ["sleep", {"calculator": {"defer": True}}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)

    assert "sleep" in _toolkit_names(agent)
    assert "dynamic_tools" not in _toolkit_names(agent)


def test_call_tool_wire_definition_has_a_description() -> None:
    """Providers read the wrapper's description, and some (Cerebras) fail without one."""
    function = toolkit_offers(_search_toolkit(), "call_tool")

    assert function.definition().description == (
        "Call a deferred function from tool_search with top-level name and arguments object."
    )


def test_call_tool_fallback_tolerates_missing_name_and_extra_keys() -> None:
    """Malformed wrapper calls still get the retry guidance instead of a Python signature error."""
    entrypoint = toolkit_offers(_search_toolkit(), "call_tool").entrypoint

    assert "tool_search" in _tool_payload(entrypoint(customer_id=7))["message"]
    assert "'crm_lookpu' was not called" in _tool_payload(entrypoint(name="crm_lookpu", customer_id=7))["message"]


def test_call_tool_fallback_diagnostics_never_echo_payload_secrets() -> None:
    """Fallback diagnostics classify malformed wrapper calls without echoing values, extra keys, or container names."""
    entrypoint = toolkit_offers(_search_toolkit(), "call_tool").entrypoint
    nested_both = {"name": "SECRET_FN", "arguments": {"token": "SECRET_VAL"}}
    nested_name = {"name": "SECRET_FN", "token": "SECRET_VAL"}
    cases: list[tuple[dict[str, object], str]] = [
        ({"arguments": nested_both}, "found 'name' and 'arguments' nested inside 'arguments'"),
        (
            {"name": "   ", "arguments": json.dumps(nested_both)},
            "found 'name' and 'arguments' nested inside 'arguments'",
        ),
        ({"name": None, "arguments": nested_name}, "found 'name' inside 'arguments'"),
        ({"arguments": json.dumps(nested_name)}, "found 'name' inside 'arguments'"),
        ({"arguments": {"token": "SECRET_VAL"}, "SECRET_EXTRA_KEY": "SECRET_EXTRA_VAL"}, "missing top-level 'name'."),
        (
            {"name": {"name": "SECRET_DICT_VAL"}, "arguments": {"token": "SECRET_VAL"}},
            "top-level 'name' must be a string",
        ),
        ({"name": ["SECRET_LIST_VAL"], "arguments": [1]}, "top-level 'name' must be a string"),
        ({"name": ("SECRET_TUPLE_VAL",)}, "top-level 'name' must be a string"),
        ({"name": {"SECRET_SET_VAL"}}, "top-level 'name' must be a string"),
        ({"name": frozenset({"SECRET_FSET_VAL"})}, "top-level 'name' must be a string"),
        ({"name": "call_tool", "arguments": nested_name}, "exact name from tool_search, not 'call_tool'"),
        (
            {"name": "crm_lookup", "arguments": ["SECRET_VAL"]},
            "'crm_lookup' was not called: 'arguments' must be a JSON object.",
        ),
        (
            {"name": "crm_lookup", "arguments": "SECRET_VAL"},
            "'crm_lookup' was not called: 'arguments' must be a JSON object.",
        ),
        (
            {"name": "crm_lookup", "arguments": '["SECRET_VAL"]'},
            "'crm_lookup' was not called: 'arguments' must be a JSON object.",
        ),
        ({"name": "crm_lookup", "arguments": 42}, "'crm_lookup' was not called: 'arguments' must be a JSON object."),
    ]
    for kwargs, expected_fragment in cases:
        message = _tool_payload(entrypoint(**kwargs))["message"]
        assert isinstance(message, str)
        assert expected_fragment in message
        for secret in (
            "SECRET_FN",
            "SECRET_VAL",
            "SECRET_EXTRA_KEY",
            "SECRET_EXTRA_VAL",
            "SECRET_DICT_VAL",
            "SECRET_LIST_VAL",
            "SECRET_TUPLE_VAL",
            "SECRET_SET_VAL",
            "SECRET_FSET_VAL",
        ):
            assert secret not in message

    default_cases: list[tuple[object, object]] = [
        ("crm_lookpu", None),
        ("crm_lookpu", ""),
        ("crm_lookpu", []),
        ("crm_lookpu", {}),
        ("crm_lookpu", "{}"),
        ("crm_lookpu", "[]"),
        ("crm_lookpu", "{'a': 1}"),
        (0, None),
        (False, None),
    ]
    for name, arguments in default_cases:
        expected = (
            f"'{name}' was not called. Use an exact function name from tool_search and pass arguments as a JSON object."
        )
        assert _tool_payload(entrypoint(name=name, arguments=arguments))["message"] == expected


def test_call_tool_malformed_wire_calls_end_to_end() -> None:
    """Malformed call_tool wire calls survive resolve_call_tool_calls and parse_tool_arguments to safe diagnostics."""
    call_tool_fn = toolkit_offers(_search_toolkit(), "call_tool")
    cases = [
        (
            json.dumps({"arguments": {"name": "crm_lookup", "arguments": {"token": "SECRET"}}}),
            "found 'name' and 'arguments' nested inside 'arguments'",
            "SECRET",
        ),
        (
            json.dumps({"arguments": "{'name': 'crm_lookup', 'token': 'SECRET'}"}),
            "found 'name' inside 'arguments'",
            "SECRET",
        ),
        ("{'name': ('SECRET',)}", "top-level 'name' must be a string", "SECRET"),
        ("{'name': {'SECRET'}}", "top-level 'name' must be a string", "SECRET"),
        (
            json.dumps({"name": "crm_lookpu", "arguments": "[]"}),
            "'crm_lookpu' was not called. Use an exact function name",
            "must be a JSON object",
        ),
        (
            json.dumps({"name": "crm_lookpu", "arguments": "{'a': 1}"}),
            "'crm_lookpu' was not called. Use an exact function name",
            "must be a JSON object",
        ),
    ]
    for raw_arguments, expected, forbidden in cases:
        call = {"id": "c1", "type": "function", "function": {"name": "call_tool", "arguments": raw_arguments}}
        [resolved] = resolve_call_tool_calls([call], {"crm_lookup"})
        assert resolved["function"]["name"] == "call_tool"
        parsed = parse_tool_arguments(resolved["function"]["arguments"], call_tool_fn)
        assert isinstance(parsed, dict)
        message = _tool_payload(call_tool_fn.entrypoint(**parsed))["message"]
        assert isinstance(message, str)
        assert expected in message
        assert forbidden not in message


def test_call_tool_dotted_name_resolution_and_diagnostics(tmp_path: Path) -> None:
    """Real offered functions resolve ``toolkit.fn`` via ``resolve_call_tool_calls`` and fallback gives targeted hints."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{"chat_ui": {"defer": True, "enable_show_canvas": True}}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)
    agent = _code_agent(config, tmp_path)

    dotted = {
        "id": "c1",
        "type": "function",
        "function": {
            "name": "call_tool",
            "arguments": json.dumps(
                {"name": "chat_ui.show_canvas", "arguments": {"title": "Deploy", "html": "<p>ok</p>"}},
            ),
        },
    }
    [resolved] = resolve_call_tool_calls([dotted], agent.spec.functions)
    assert resolved["function"]["name"] == "show_canvas"
    assert json.loads(resolved["function"]["arguments"]) == {"title": "Deploy", "html": "<p>ok</p>"}

    wrong_prefix = {
        "id": "c2",
        "type": "function",
        "function": {"name": "call_tool", "arguments": json.dumps({"name": "other.show_canvas", "arguments": {}})},
    }
    [stayed] = resolve_call_tool_calls([wrong_prefix], agent.spec.functions)
    assert stayed is wrong_prefix

    call_tool_fn = offered_function(agent, "call_tool")
    same_owner_msg = _tool_payload(call_tool_fn.entrypoint(name="chat_ui.show_canvas", arguments={}))["message"]
    assert "exact unprefixed function name 'show_canvas'" in same_owner_msg
    wrong_owner_msg = _tool_payload(call_tool_fn.entrypoint(name="other.show_canvas", arguments={}))["message"]
    assert "'show_canvas' belongs to toolkit 'chat_ui', not 'other'" in wrong_owner_msg
    unknown_msg = _tool_payload(call_tool_fn.entrypoint(name="chat_ui.nope", arguments={}))["message"]
    assert unknown_msg == (
        "'chat_ui.nope' was not called. Use an exact function name from tool_search and pass arguments as a JSON object."
    )


def test_search_toolkit_results_are_never_redirected_to_output_files(
    tmp_path: Path,
) -> None:
    """Definitions must reach the model inline, so the search toolkit skips output-file wrapping."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = ["sleep", {"calculator": {"defer": True}}]  # type: ignore[index]
    config = _validated_config(tmp_path, raw)

    agent = _code_agent(config, tmp_path)

    search = _toolkit(agent, "dynamic_tools")
    assert search.functions
    assert all(OUTPUT_PATH_ARGUMENT not in function.parameters["properties"] for function in search.functions)


def test_agent_manager_functions_follow_what_the_agent_may_do(tmp_path: Path) -> None:
    """A creator gets write(create), a generated agent settings+write(update,set_avatar), a created one delete too, an authored one none."""
    config = _load(tmp_path, _with_template(), entries=[_personal()], created=[_created()])
    config.agents["code"] = config.agents["creator"].model_copy(update={"created_agents_per_owner": 0})
    paths = test_runtime_paths(tmp_path)
    persist_entity_accounts(config, paths)

    def offered(agent_name: str) -> tuple[set[str], tuple[str, ...]]:
        build = create_agent(
            agent_name,
            config,
            paths,
            execution_identity=None,
            knowledge=None,
            model=turn_model(config, paths, agent_name),
            supports_native_tool_approval=True,
            plugins=config_plugins(config, paths),
        )
        functions = {
            function.name: function
            for toolkit in build.spec.toolkits
            if toolkit.name == "agent_manager"
            for function in toolkit.functions
        }
        write_fn = functions.get("agent_manager_write")
        actions = tuple(write_fn.parameters["properties"]["action"]["enum"]) if write_fn is not None else ()
        return set(functions), actions

    assert offered("creator") == ({"agent_manager_write"}, ("create",))
    assert offered("creator_research") == (
        {"agent_settings", "agent_manager_write"},
        ("update", "set_avatar", "delete"),
    )
    assert offered("mind_alice") == ({"agent_settings", "agent_manager_write"}, ("update", "set_avatar"))
    assert offered("code") == (set(), ())
