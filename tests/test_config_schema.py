"""Dashboard-facing guarantees of the configuration JSON schema."""

from __future__ import annotations

import inspect
import json
import typing
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ValidationError

from mindroom.config.main import Config, dashboard_config_schema
from mindroom.config.models import TOOL_PRESETS
from mindroom.config.schema_hints import dashboard_hint
from mindroom.config.worker_projection import worker_config_data

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pydantic.fields import FieldInfo

# The dashboard's configSchema.ts understands exactly this hint vocabulary.
HINT_KEY = "x-mindroom"
_HINT_FIELDS = {
    "reference",
    "key_reference",
    "key_placeholder",
    "secret",
    "multiline",
    "explicit_null",
    "explicit_empty",
}
_REFERENCE_KINDS = {"model", "agent", "personal_room_agent", "room", "tool", "judgment", "judgment_or_disabled"}


def _nested_models(annotation: object) -> list[type[BaseModel]]:
    if inspect.isclass(annotation) and issubclass(annotation, BaseModel):
        return [annotation]
    models = [model for argument in typing.get_args(annotation) for model in _nested_models(argument)]
    if isinstance(annotation, typing.TypeAliasType):
        models.extend(_nested_models(annotation.__value__))
    return models


def _walk_fields() -> Iterator[tuple[type[BaseModel], str, FieldInfo]]:
    seen: set[type[BaseModel]] = set()
    pending: list[type[BaseModel]] = [Config]
    while pending:
        model = pending.pop()
        if model in seen:
            continue
        seen.add(model)
        for name, field in model.model_fields.items():
            yield model, name, field
            pending.extend(_nested_models(field.annotation))


def _field_reference(field: FieldInfo) -> object:
    return cast("dict[str, dict[str, object]]", field.json_schema_extra or {}).get(HINT_KEY, {}).get("reference")


def _collect_hints(node: object) -> Iterator[dict[str, object]]:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == HINT_KEY:
                assert isinstance(value, dict)
                yield cast("dict[str, object]", value)
            else:
                yield from _collect_hints(value)
    elif isinstance(node, list):
        for item in node:
            yield from _collect_hints(item)


def _is_object_schema(member: dict[str, object], defs: dict[str, dict[str, object]]) -> bool:
    ref = member.get("$ref")
    if isinstance(ref, str):
        member = defs[ref.removeprefix("#/$defs/")]
    return member.get("type") == "object"


def _untagged_object_unions(node: object, defs: dict[str, dict[str, object]], path: str = "") -> Iterator[str]:
    if isinstance(node, dict):
        for key in ("anyOf", "oneOf"):
            members = node.get(key)
            if isinstance(members, list) and "discriminator" not in node:
                objects = [member for member in members if _is_object_schema(member, defs)]
                if len(objects) > 1:
                    yield path
        for key, value in node.items():
            yield from _untagged_object_unions(value, defs, f"{path}/{key}")
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from _untagged_object_unions(item, defs, f"{path}/{index}")


def test_every_config_field_has_description() -> None:
    """The dashboard shows each description as helper text, so none may be missing."""
    missing = [f"{model.__name__}.{name}" for model, name, field in _walk_fields() if not field.description]
    assert missing == []


@pytest.mark.parametrize("personal", [False, True])
def test_default_subagent_model_references_a_model_without_requiring_delegation(personal: bool) -> None:
    """Both authored agents and personal templates validate this primary-only model alias."""
    agent = {
        "display_name": "Writer",
        "default_subagent_model": "small@high",
        "allowed_subagent_models": ["small"],
        "tools": ["workflow"],
    }
    models = {
        "default": {"provider": "openai", "id": "lead"},
        "small": {"provider": "openai", "id": "worker", "reasoning": {"levels": ["high"], "default": "high"}},
    }
    group = {"personal_agents": {"writer": {"agent": agent}}} if personal else {"agents": {"writer": agent}}
    config = Config.model_validate({"models": models, **group})
    authored = config.personal_agents["writer"].agent if personal else config.agents["writer"]
    assert authored.default_subagent_model == "small@high"
    assert authored.allowed_subagent_models == ["small"]
    assert not authored.delegate_to
    if not personal:
        assert worker_config_data(group)["agents"] == {"writer": {"display_name": "Writer", "tools": ["workflow"]}}
    with pytest.raises(ValidationError, match=r"default_subagent_model: 'small@high'"):
        Config.model_validate({"models": {"default": models["default"]}, **group})
    agent["allowed_subagent_models"] = ["default"]
    with pytest.raises(
        ValidationError,
        match=r"default_subagent_model .*small@high.* is not in .*allowed_subagent_models",
    ):
        Config.model_validate({"models": models, **group})


@pytest.mark.parametrize(
    ("allowed", "error"),
    [
        ([], "must not be empty; omit or set to null"),
        (["default", "default"], "Duplicate allowed_subagent_models"),
        (["default@high"], "must be a configured model alias without"),
        (["missing"], "Unknown agents.writer.allowed_subagent_models: 'missing'"),
    ],
)
def test_allowed_subagent_models_validate_configured_aliases(allowed: list[str], error: str) -> None:
    """Reject invalid entries, including a reasoning reference instead of its base alias."""
    with pytest.raises(ValidationError, match=error):
        Config.model_validate({"agents": {"writer": {"display_name": "Writer", "allowed_subagent_models": allowed}}})


@pytest.mark.parametrize("grant", ["self", "workflow", "default-preset", None])
def test_allowed_subagent_models_require_a_usable_self_copy_default(
    grant: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The lead model may be excluded unless the agent would inherit it for a self-copy."""
    monkeypatch.setitem(TOOL_PRESETS, "workflow_preset", ("workflow",))
    agent = {"display_name": "Writer", "allowed_subagent_models": ["small"], "include_default_tools": grant is not None}
    if grant == "self":
        agent["delegate_to"] = ["writer"]
    if grant == "workflow":
        agent["tools"] = ["workflow"]
    data = {
        "agents": {"writer": agent},
        "models": {name: {"provider": "openai", "id": name} for name in ("default", "small")},
        "defaults": {"tools": ["workflow_preset"] if grant in (None, "default-preset") else []},
    }
    if grant is None:
        assert Config.model_validate(data).agents["writer"].model == "default"
    else:
        with pytest.raises(ValidationError, match=r"set agents\.writer\.default_subagent_model to an allowed model"):
            Config.model_validate(data)


def test_schema_hints_use_known_vocabulary() -> None:
    """Every hint in the schema must be one the dashboard understands."""
    hints = list(_collect_hints(Config.model_json_schema()))
    assert hints
    for hint in hints:
        assert hint
        assert set(hint) <= _HINT_FIELDS
        for key in ("reference", "key_reference"):
            if key in hint:
                assert hint[key] in _REFERENCE_KINDS


def test_dashboard_hint_omits_unset_fields() -> None:
    """Hints carry only the annotations that apply to the field."""
    assert dashboard_hint(reference="model") == {HINT_KEY: {"reference": "model"}}
    assert dashboard_hint(key_reference="room", reference="model") == {
        HINT_KEY: {"reference": "model", "key_reference": "room"},
    }
    assert dashboard_hint(secret=True) == {HINT_KEY: {"secret": True}}
    assert dashboard_hint(multiline=True) == {HINT_KEY: {"multiline": True}}
    assert dashboard_hint(explicit_empty=True) == {HINT_KEY: {"explicit_empty": True}}
    assert dashboard_hint(key_placeholder="mind") == {HINT_KEY: {"key_placeholder": "mind"}}


def test_reference_fields_are_annotated() -> None:
    """Fields naming configured entities render as pickers in the dashboard."""
    schema = Config.model_json_schema()
    defs = schema["$defs"]
    assert defs["PersonalRoomsConfig"]["properties"]["agent"][HINT_KEY] == {"reference": "personal_room_agent"}
    assert defs["PersonalRoomsConfig"]["properties"]["onboarding_rooms"][HINT_KEY] == {"reference": "room"}
    # calls.agents keys name an agent or a personal_agents template, the same choices as personal_rooms.agent.
    assert defs["CallsConfig"]["properties"]["agents"][HINT_KEY] == {"key_reference": "personal_room_agent"}
    assert schema["properties"]["room_thread_summary_models"][HINT_KEY] == {
        "reference": "model",
        "key_reference": "room",
    }


# Fields named like a model that hold a provider's own model ID, not the name of a configured model.
_PROVIDER_MODEL_ID_FIELDS = {
    "EmbedderConfig.model",
    "KnowledgeRerankerConfig.model",
    "LiveCallProfile.model",
    "RealtimeCallProfile.model",
    "SpeechServiceConfig.model",
    "VoiceSTTConfig.model",
}


def test_every_field_that_names_a_configured_model_offers_the_model_picker() -> None:
    """A model-named field is a configured-model reference, which the dashboard shows as a picker, or a provider model ID."""
    unhinted = {
        f"{model.__name__}.{name}"
        for model, name, field in _walk_fields()
        if name.endswith(("model", "models")) and name != "models" and _field_reference(field) != "model"
    }
    assert unhinted == _PROVIDER_MODEL_ID_FIELDS


# Tool lists that name an MCP server's own tools, not registered MindRoom tools.
_MCP_SERVER_TOOL_FIELDS = {"MCPServerConfig.include_tools", "MCPServerConfig.exclude_tools"}


def test_every_field_that_lists_tools_offers_the_tool_picker() -> None:
    """A tools list names registered tools, which the dashboard edits with the tool picker, or an MCP server's own tools."""
    unhinted = {
        f"{model.__name__}.{name}"
        for model, name, field in _walk_fields()
        if name.endswith(("tools", "toolkits")) and field.annotation is not bool and _field_reference(field) != "tool"
    }
    assert unhinted == _MCP_SERVER_TOOL_FIELDS


def test_secret_fields_are_annotated() -> None:
    """Credential fields are masked: strings and map values as passwords, free-form mappings until revealed."""
    defs = Config.model_json_schema()["$defs"]
    assert defs["ModelConfig"]["properties"]["extra_kwargs"][HINT_KEY] == {"secret": True}
    assert defs["_MemoryLLMConfig"]["properties"]["config"][HINT_KEY] == {"secret": True}
    assert defs["PluginEntryConfig"]["properties"]["settings"][HINT_KEY] == {"secret": True}
    assert defs["EventJournalConfig"]["properties"]["database_url"][HINT_KEY] == {"secret": True}
    assert defs["MCPServerConfig"]["properties"]["headers"][HINT_KEY] == {"secret": True}
    assert defs["KnowledgeGitConfig"]["properties"]["repo_url"][HINT_KEY] == {"secret": True}
    assert defs["MCPOAuthConfig"]["properties"]["extra_token_params"][HINT_KEY] == {"secret": True}


def test_optional_blocks_default_to_their_model_defaults() -> None:
    """Dashboard forms drop an emptied optional block, which must mean the same as authoring it empty."""
    differing = [
        f"{model.__name__}.{name}"
        for model, name, field in _walk_fields()
        if field.default_factory is not None
        and not field.default_factory_takes_validated_data
        and isinstance(produced := cast("Callable[[], object]", field.default_factory)(), BaseModel)
        and produced.model_dump() != type(produced)().model_dump()
    ]
    assert differing == []


def test_object_unions_are_discriminated() -> None:
    """Forms match untagged union variants only by kind (matchUnionVariant), so object unions must be discriminated."""
    schema = dashboard_config_schema()
    assert list(_untagged_object_unions(schema, schema["$defs"])) == []


def test_dashboard_schema_reports_default_factory_values() -> None:
    """Forms show effective defaults for collections and nested blocks."""
    schema = dashboard_config_schema()
    defaults = schema["$defs"]["DefaultsConfig"]["properties"]
    assert defaults["tools"]["default"] == ["scheduler"]
    assert defaults["compaction"]["default"]["enabled"] is True
    assert schema["properties"]["router"]["default"]["model"] == "default"
    # Factories that read other field values have no single default to report.
    assert "default" not in schema["$defs"]["VoiceSTTConfig"]["properties"]["credentials_service"]


def test_every_authored_config_section_rejects_unknown_keys() -> None:
    """A misspelled key fails config load in every section instead of loading and doing nothing."""
    schema = dashboard_config_schema()
    open_sections = sorted(
        name
        for name, definition in schema["$defs"].items()
        if "properties" in definition and definition.get("additionalProperties") is not False
    )

    assert schema["additionalProperties"] is False
    assert open_sections == []


def test_dashboard_memory_selectors_publish_the_plugin_alternative() -> None:
    """The global selector and agent override use the same plugin syntax."""
    defs = dashboard_config_schema()["$defs"]
    for model, field in (("MemoryConfig", "backend"), ("AgentConfig", "memory_backend")):
        selector = Draft202012Validator(defs[model]["properties"][field])
        assert selector.is_valid("plugin:demo")
        assert not selector.is_valid("plugin:__headless__")
        assert not selector.is_valid("plugin:demo!")


def test_dashboard_schema_snapshot_is_current() -> None:
    """Frontend tests render the checked-in snapshot, so it must match the models."""
    snapshot_path = (
        Path(__file__).resolve().parents[1] / "frontend" / "src" / "test" / "fixtures" / "config-schema.json"
    )
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    assert snapshot == dashboard_config_schema(), "Run .venv/bin/python .github/scripts/generate_config_schema.py"


def test_voice_transcript_schema_title() -> None:
    """The visible_router_echo field keeps its wire key while exposing the Voice Transcript label."""
    voice_properties = dashboard_config_schema()["$defs"]["VoiceConfig"]["properties"]
    assert voice_properties["visible_router_echo"]["title"] == "Voice Transcript"


def test_the_automation_union_is_chosen_by_name_with_plugin_automations_as_the_fallback() -> None:
    """Built-in branches pin their name, and the plugin branch accepts any other name but never a built-in one."""
    schema = dashboard_config_schema()
    union = schema["$defs"]["AgentConfig"]["properties"]["automations"]["anyOf"][0]["items"]
    defs = schema["$defs"]

    assert union["discriminator"] == {"propertyName": "name"}
    names = [defs[branch["$ref"].removeprefix("#/$defs/")]["properties"]["name"] for branch in union["oneOf"]]
    assert [name.get("const") for name in names] == ["prompt_curation", "dreaming", "exploration", None]
    assert names[3]["not"] == {"enum": ["prompt_curation", "dreaming", "exploration"]}


@pytest.mark.parametrize(
    ("sections", "needed"),
    [
        ({"agents": {"general": {"display_name": "General", "model": "default", "rooms": ["lobby"]}}}, True),
        ({"matrix_space": {"enabled": True}}, False),
        ({"server_emoji": {"enabled": True}}, True),
        ({}, False),
    ],
)
def test_needs_owner_account(sections: dict[str, object], needed: bool) -> None:
    """The owner account is needed for a configured room or the emoji room; an enabled Space with no room needs none."""
    base = {"models": {"default": {"provider": "openai", "id": "test-model"}}, "matrix_space": {"enabled": False}}
    assert Config.model_validate({**base, **sections}).needs_owner_account() is needed


def test_judgment_aliases_use_judgment_pickers() -> None:
    """Every judgment site offers aliases, and only optional backends offer the disabled sentinel."""
    assert {model.__name__: _field_reference(field) for model, name, field in _walk_fields() if name == "judgment"} == {
        "RouterConfig": "judgment_or_disabled",
        "ParticipationConfig": "judgment_or_disabled",
        "MidTurnConfig": "judgment",
        "ColdCacheConfig": "judgment_or_disabled",
        "ContactsConfig": "judgment_or_disabled",
    }
    assert Config.model_json_schema()["properties"]["judgments"][HINT_KEY] == {"key_placeholder": "default"}


def test_inheritable_nullable_overrides_allow_explicit_null() -> None:
    """Only fields where omission can inherit a different value advertise explicit null."""
    assert {
        (model.__name__, name)
        for model, name, field in _walk_fields()
        if cast("dict[str, dict[str, object]]", field.json_schema_extra or {}).get(HINT_KEY, {}).get("explicit_null")
        is True
    } == {
        ("ParticipationConfig", "decline_reaction"),
        ("ParticipationConfig", "judgment"),
        ("MidTurnConfig", "defer_reaction"),
        ("MidTurnConfig", "judgment"),
        ("ColdCacheConfig", "idle_seconds"),
        ("ColdCacheConfig", "judgment"),
    }


def test_dashboard_schema_publishes_agent_not_default_ai_zone() -> None:
    """The authored field accepts tags, inheritance by null or any, and an empty deny-all array."""
    defs = dashboard_config_schema()["$defs"]
    assert "allow_ai_tags" not in defs["DefaultsConfig"]["properties"]
    schema = defs["AgentConfig"]["properties"]["allow_ai_tags"]
    assert schema["default"] is None
    assert schema[HINT_KEY] == {"explicit_empty": True}
    assert {option["type"] for option in schema["anyOf"]} == {"array", "null", "string"}
    [inherit] = [option for option in schema["anyOf"] if option["type"] == "string"]
    assert inherit["const"] == "any"


def test_matrix_user_encrypted_rooms_is_opt_in() -> None:
    """Owner device support is an explicit deployment opt-in."""
    assert Config().matrix_user.encrypted_rooms is False
    assert Config.model_validate({"matrix_user": {"encrypted_rooms": True}}).matrix_user.encrypted_rooms is True
