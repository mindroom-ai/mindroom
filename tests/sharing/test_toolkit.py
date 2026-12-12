"""Protect private queue content and separate toolkit actions from client consent."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.auth import AuthorizationConfig
from mindroom.custom_tools import sharing as toolkit
from mindroom.custom_tools.sharing import SharingTools
from mindroom.llm.events import ReportedCall
from mindroom.message_target import MessageTarget
from mindroom.sharing.models import (
    DeliveryMode,
    EncryptionDowngradeRequiredError,
    RuleCreate,
    ShareStatus,
    SourceKind,
    SourceMatch,
)
from mindroom.tool_system.events import (
    format_tool_completed_event,
    format_tool_started_event,
    serialize_tool_trace_entry,
    tool_args_chat_preview,
)
from mindroom.tool_system.invocation import ToolCallContext, execute_tool_call
from mindroom.tool_system.output_files import ToolOutputFilePolicy
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.toolkits import adapt_toolkit, configure_toolkit_functions
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, TurnRestrictions
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_relation_lookup
from tests.sharing.conftest import ALIAS, BOT, DESTINATION, DRAFT, OTHER, OTHER_TARGET, OWNER, SOURCE, TARGET

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal

    from mindroom.runtime_protocols import OrchestratorRuntime
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from tests.sharing.conftest import Matrix


pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")


def _auto_rule(source_match: SourceMatch | None = None) -> RuleCreate:
    return RuleCreate(
        name="Auto-share notes",
        source_kind=SourceKind.NOTE,
        source_match=source_match or SourceMatch(source_room_id=SOURCE),
        target_room_id=TARGET,
        delivery_mode=DeliveryMode.AUTO_SHARE,
        confirm_auto_share=True,
    )


async def _stage(
    tool: SharingTools,
    *,
    content_markdown: str = "A draft",
    source_room_id: str | None = None,
    source_ref: str | None = None,
    target_room_id: str | None = None,
) -> str:
    return await tool.sharing_write(
        "stage_item",
        title="Notes",
        content_markdown=content_markdown,
        source_kind="note",
        source_room_id=source_room_id,
        source_ref=source_ref,
        target_room_id=target_room_id,
    )


@pytest.fixture
def runtime(matrix: Matrix) -> ToolRuntimeContext:
    """A room turn with a live source transport and a poster for authorized target rooms."""
    return make_test_tool_runtime_context(
        agent_name="queue",
        requester_id=ALIAS,
        client=matrix.client,
        config=matrix.config,
        runtime_paths=matrix.paths,
        target=MessageTarget.resolve(room_id=SOURCE, thread_id=None, reply_to_event_id=None),
        conversation_reader=make_conversation_reader_mock(),
        relations=make_relation_lookup(),
        orchestrator=cast("OrchestratorRuntime", SimpleNamespace(room_poster=matrix.poster)),
    )


@pytest.mark.asyncio
async def test_live_human_requester_and_hard_contact_block(runtime: ToolRuntimeContext, matrix: Matrix) -> None:
    """No detached, non-human, or contact-room calls may reach a sharing action."""
    tool = SharingTools()
    assert "context is unavailable" in await tool.sharing_read("list_items")
    with tool_runtime_context(replace(runtime, requester_id=BOT)):
        assert "human requester" in await tool.sharing_read("list_items")
    matrix.contact_room(SOURCE)
    with tool_runtime_context(runtime):
        assert "contact rooms" in await tool.sharing_read("list_items")
        assert "contact rooms" in await _stage(tool)
    assert matrix.sharing().store.list_items(None, 100) == ([], None)


@pytest.mark.asyncio
async def test_large_private_draft_stays_inline(
    runtime: ToolRuntimeContext,
    matrix: Matrix,
    tmp_path: Path,
) -> None:
    """Even a draft that exceeds the auto-save threshold once JSON-escaped must not spill to disk."""
    content = "秘密" * (5 * 1024)
    item = await matrix.sharing().stage(DRAFT.model_copy(update={"content_markdown": content}))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tool = configure_toolkit_functions(SharingTools(), output_files=ToolOutputFilePolicy(workspace))
    read, _ = adapt_toolkit(tool).functions
    context = ToolCallContext(run_id="run", session_id="session", user_id=OWNER)
    with tool_runtime_context(runtime):
        outcome = await execute_tool_call(read, {"action": "get_item", "item_id": item.item_id}, context, middleware=())
    assert not list(workspace.iterdir())
    assert not outcome.is_error
    assert json.loads(outcome.content)["item"]["content_markdown"] == content
    assert not tool.allow_output_files


@pytest.mark.asyncio
@pytest.mark.parametrize("inbound_status", ["pending", "active"])
async def test_only_active_inbound_contact_blocks_unrelated_toolkit(
    runtime: ToolRuntimeContext,
    matrix: Matrix,
    inbound_status: Literal["pending", "active"],
) -> None:
    """An inbound ask naming an ordinary source room cannot block a non-party agent's sharing tools."""
    matrix.contact_room(SOURCE, inbound_status=inbound_status)
    tool = SharingTools()
    with tool_runtime_context(runtime):
        staged = json.loads(await _stage(tool))
        listed = json.loads(await tool.sharing_read("list_items"))
    if inbound_status == "active":
        assert staged["code"] == listed["code"] == "forbidden"
        assert "contact rooms" in staged["message"]
    else:
        assert staged["status"] == listed["status"] == "ok"
        assert listed["items"] == [staged["item"]]
        assert not matrix.sharing().store.get_item(staged["item"]["item_id"]).source_encrypted


@pytest.mark.asyncio
@pytest.mark.parametrize("lookup", ["contact_room", "is_contact_room"])
@pytest.mark.parametrize("failure", [OSError, ValueError])
async def test_contact_lookup_errors_are_structured(
    runtime: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    lookup: str,
    failure: type[Exception],
) -> None:
    """Contact storage errors fail closed without exposing storage details."""

    def unavailable(*_args: object, **_kwargs: object) -> None:
        msg = "Could not read contact storage"
        raise failure(msg)

    monkeypatch.setattr(toolkit, lookup, unavailable)
    with tool_runtime_context(runtime):
        result = json.loads(await SharingTools().sharing_read("list_items"))
    assert result == {
        "tool": "sharing",
        "status": "error",
        "code": "delivery_unavailable",
        "message": "Contact room status is unavailable.",
    }


@pytest.mark.asyncio
async def test_compact_listing_and_private_room_mutation_boundaries(
    runtime: ToolRuntimeContext,
    matrix: Matrix,
) -> None:
    """Other people in a room cannot see draft bodies or private standing rules via the agent."""
    tool = SharingTools()
    own = await matrix.sharing().stage(DRAFT)
    foreign = await matrix.sharing(OTHER).stage(DRAFT)
    matrix.roster = {OWNER: None, ALIAS: None, OTHER: None, BOT: None}
    with tool_runtime_context(runtime):
        page = json.loads(await tool.sharing_read("list_items"))
        assert page["status"] == "ok"
        assert [item["item_id"] for item in page["items"]] == [own.item_id]
        blocked = json.loads(await tool.sharing_read("get_item", item_id=own.item_id))
        assert blocked["message"] == (
            "Use a private DM with invited or joined history visibility, or /api/sharing, for this action."
        )
        assert "private DM" in await tool.sharing_read("list_rules")
        assert "private DM" in await tool.sharing_write("update_item", item_id=own.item_id, title="Changed")
        assert "private DM" in await tool.sharing_write("dismiss_item", item_id=own.item_id)
    matrix.roster = {OWNER: None, ALIAS: None, BOT: None}
    with tool_runtime_context(runtime):
        assert (
            json.loads(await tool.sharing_read("get_item", item_id=own.item_id))["item"]["content_markdown"]
            == DRAFT.content_markdown
        )
        assert json.loads(await tool.sharing_read("get_item", item_id=foreign.item_id))["code"] == "not_found"
        updated = json.loads(await tool.sharing_write("update_item", item_id=own.item_id, title="Edited"))
        assert updated["status"] == "ok"
        assert json.loads(await tool.sharing_read("get_item", item_id=own.item_id))["item"]["title"] == "Edited"
        assert (
            json.loads(await tool.sharing_write("dismiss_item", item_id=own.item_id))["item"]["status"] == "dismissed"
        )
    matrix.roster = None
    with tool_runtime_context(runtime):
        assert "private DM" in await tool.sharing_read("list_rules")


@pytest.mark.asyncio
@pytest.mark.parametrize("shared", [False, True], ids=["plaintext-dm", "shared-room"])
@pytest.mark.parametrize("action", ["list_items", "update_item", "dismiss_item"])
async def test_compact_responses_do_not_reveal_protected_draft_title(
    action: Literal["list_items", "update_item", "dismiss_item"],
    shared: bool,
    runtime: ToolRuntimeContext,
    matrix: Matrix,
) -> None:
    """Protected titles never leave the queue through a compact read or mutation response."""
    matrix.encryption[OTHER_TARGET] = True
    draft = DRAFT.model_copy(
        update={"title": "Confidential draft title", "source_room_id": OTHER_TARGET, "source_ref": "private/meeting"},
    )
    item = await matrix.sharing().stage(draft)
    assert item.source_encrypted
    if shared:
        assert matrix.roster is not None
        matrix.roster[OTHER] = None
    tool = SharingTools()
    with tool_runtime_context(runtime):
        if action == "list_items":
            response = await tool.sharing_read(action)
        elif action == "update_item":
            response = await tool.sharing_write(action, item_id=item.item_id, content_markdown="Revised draft")
        else:
            response = await tool.sharing_write(action, item_id=item.item_id)
    assert draft.title not in response
    result = json.loads(response)
    if shared and action != "list_items":
        assert result["code"] == "forbidden"
        return
    assert result["status"] == "ok"
    compact = {
        "item_id": item.item_id,
        "source_kind": "note",
        "status": "dismissed" if action == "dismiss_item" else "pending",
        "expires_at": item.expires_at,
    }
    if action == "list_items":
        assert result["items"] == [compact]
    else:
        assert result["item"] == compact


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "deferred"])
@pytest.mark.parametrize("action", ["stage_item", "Orchid invalid action"], ids=["stage", "invalid"])
async def test_shared_room_trace_omits_private_draft_arguments(
    action: str,
    wrapped: bool,
    runtime: ToolRuntimeContext,
    matrix: Matrix,
) -> None:
    """Neither trace event may reveal a draft staged for private review from a shared room."""
    private = {"title": "Orchid draft title", "content_markdown": "Orchid body", "source_ref": "orchid/source"}
    args = {"action": action, "source_kind": "note", **private}
    matrix.roster = {OWNER: None, ALIAS: None, BOT: None, OTHER: None}
    _, write = adapt_toolkit(SharingTools()).functions
    context = ToolCallContext(run_id="run", session_id="session", user_id=OWNER)
    with tool_runtime_context(runtime):
        outcome = await execute_tool_call(write, args, context, middleware=())
    assert outcome.is_error == (action != "stage_item")
    if not outcome.is_error:
        assert json.loads(outcome.content)["item"]["status"] == "pending"

    name = "call_tool" if wrapped else "sharing_write"
    wire_args = {"name": "sharing_write", "arguments": args, "source_ref": "orchid/wrapper"} if wrapped else args
    call = ReportedCall("call-1", name, wire_args, result=outcome.content, is_error=outcome.is_error)
    _, started = format_tool_started_event(call)
    completed = format_tool_completed_event(call)
    assert completed.result_preview is not None
    for value in (*private.values(), "Orchid invalid action", "orchid/wrapper"):
        assert value not in completed.result_preview
        for entry in (started, completed):
            assert value not in (entry.args_preview or "")
            assert value not in json.dumps(serialize_tool_trace_entry(entry))

    safe_args = {"action": "stage_item", "source_kind": "note"} if action == "stage_item" else {"source_kind": "note"}
    expected = (
        f"name=sharing_write, arguments={json.dumps(safe_args)}"
        if wrapped
        else ", ".join(f"{key}={value}" for key, value in safe_args.items())
    )
    assert started.args_preview == completed.args_preview == expected
    assert tool_args_chat_preview(wire_args, tool_name=name) == expected


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("sharing_read", {"action": "get_item", "item_id": "orchid-id"}, "action=get_item"),
        ("call_tool", {"name": "sharing_write", "arguments": "Orchid body"}, "name=sharing_write, arguments={}"),
    ],
)
def test_sharing_argument_previews_only_show_recognized_values(
    name: str,
    arguments: dict[str, object],
    expected: str,
) -> None:
    """Read arguments and malformed wrapper arguments are also private by default."""
    _, started = format_tool_started_event(ReportedCall("call-1", name, arguments))
    assert started.args_preview == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("attribute", "value"),
    [("join_rule", "public"), ("history_visibility", "world_readable"), ("invitees", (OTHER,)), ("state_down", True)],
)
async def test_private_actions_need_private_room_policy_even_with_only_owner_and_bot_joined(
    attribute: str,
    value: object,
    runtime: ToolRuntimeContext,
    matrix: Matrix,
) -> None:
    """A small joined roster alone is not proof of a private room."""
    item = await matrix.sharing().stage(DRAFT)
    assert matrix.roster == {OWNER: None, BOT: None}
    setattr(matrix, attribute, value)
    tool = SharingTools()
    with tool_runtime_context(runtime):
        assert "private DM" in await tool.sharing_read("get_item", item_id=item.item_id)
        assert "private DM" in await tool.sharing_read("list_rules")
        assert "private DM" in await tool.sharing_write("update_item", item_id=item.item_id, title="Edited")
        assert "private DM" in await tool.sharing_write("dismiss_item", item_id=item.item_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["get_item", "list_rules", "update_item", "dismiss_item"])
@pytest.mark.parametrize(
    ("visibility", "allowed"),
    [pytest.param(None, False, id="absent"), ("shared", False), ("invited", True), ("joined", True)],
)
async def test_private_actions_require_explicit_private_history(
    action: Literal["get_item", "list_rules", "update_item", "dismiss_item"],
    visibility: str | None,
    allowed: bool,
    runtime: ToolRuntimeContext,
    matrix: Matrix,
) -> None:
    """The sharing toolkit requires a history policy that excludes future invitees from past turns."""
    item = await matrix.sharing().stage(DRAFT)
    matrix.history_visibility = visibility
    tool = SharingTools()
    with tool_runtime_context(runtime):
        if action == "list_rules":
            response = await tool.sharing_read(action)
        elif action == "get_item":
            response = await tool.sharing_read(action, item_id=item.item_id)
        elif action == "update_item":
            response = await tool.sharing_write(action, item_id=item.item_id, title="Edited")
        else:
            response = await tool.sharing_write(action, item_id=item.item_id)
    result = json.loads(response)
    assert result["status"] == ("ok" if allowed else "error")
    if not allowed:
        assert result["code"] == "forbidden"
        assert "private DM" in result["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("posture", [True, ("M_FORBIDDEN", 403)])
async def test_edit_turn_encryption_is_retained_for_manual_share(
    posture: bool | tuple[str, int],
    runtime: ToolRuntimeContext,
    matrix: Matrix,
) -> None:
    """An edit in another room can increase but never remove a draft's encryption protection."""
    service = matrix.sharing()
    item = await service.stage(DRAFT.model_copy(update={"source_room_id": OTHER_TARGET}))
    assert not item.source_encrypted
    matrix.encryption[SOURCE] = posture
    tool = SharingTools()
    with tool_runtime_context(runtime):
        edited = json.loads(
            await tool.sharing_write("update_item", item_id=item.item_id, content_markdown="New private draft"),
        )
    assert edited["status"] == "ok"
    plaintext = MessageTarget.resolve(room_id=TARGET, thread_id=None, reply_to_event_id=None)
    with tool_runtime_context(replace(runtime, target=plaintext)):
        assert (
            json.loads(await tool.sharing_write("update_item", item_id=item.item_id, title="New title"))["status"]
            == "ok"
        )
    current = service.store.get_item(item.item_id)
    assert current.content_markdown == "New private draft"
    assert current.source_encrypted
    assert current.source_room_id == OTHER_TARGET
    with pytest.raises(EncryptionDowngradeRequiredError):
        await service.share(item.item_id, DESTINATION)
    assert not matrix.attempts


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["stored_encrypted", "live_encrypted", "unreadable"])
async def test_draft_with_protected_source_requires_encrypted_tool_reply(
    source: str,
    runtime: ToolRuntimeContext,
    matrix: Matrix,
) -> None:
    """Do not give protected content to the model or tool trace unless the reply can be encrypted."""
    if source == "stored_encrypted":
        matrix.encryption[OTHER_TARGET] = True
    item = await matrix.sharing().stage(DRAFT.model_copy(update={"source_room_id": OTHER_TARGET}))
    assert item.source_encrypted == (source == "stored_encrypted")
    matrix.encryption[OTHER_TARGET] = {
        "stored_encrypted": False,
        "live_encrypted": True,
        "unreadable": ("M_FORBIDDEN", 403),
    }[source]
    tool = SharingTools()
    with tool_runtime_context(runtime):
        result = json.loads(await tool.sharing_read("get_item", item_id=item.item_id))
        assert result["code"] == "forbidden"
        assert "encrypted private DM or via /api/sharing" in result["message"]
        assert "item" not in result
        matrix.encryption[SOURCE] = True
        # A live encryption event alone does not make the unsynced reply transport send encrypted output.
        matrix.client.olm = SimpleNamespace(device_id=matrix.client.device_id)
        assert json.loads(await tool.sharing_read("get_item", item_id=item.item_id))["status"] == "error"
        matrix.client.rooms[SOURCE].encrypted = True
        view = json.loads(await tool.sharing_read("get_item", item_id=item.item_id))["item"]
        assert view["title"] == DRAFT.title
        assert view["content_markdown"] == DRAFT.content_markdown


@pytest.mark.asyncio
async def test_stage_uses_only_runtime_source_and_consented_rule_target(
    runtime: ToolRuntimeContext,
    matrix: Matrix,
) -> None:
    """The model cannot choose a send destination or mark an unreadable source plaintext."""
    tool = SharingTools()
    service = matrix.sharing()
    await service.save_rule(_auto_rule())
    with tool_runtime_context(runtime):
        result = json.loads(await _stage(tool))
        assert result["item"]["status"] == "shared"
        matched = service.store.get_item(result["item"]["item_id"])
        assert matched.target_room_id == TARGET
        assert matched.source_room_id == SOURCE
        assert "cannot be used" in await _stage(tool, target_room_id=OTHER_TARGET)
        matrix.roster = {OTHER: None}
        assert "not accessible" in await _stage(tool, source_room_id=SOURCE)
        matrix.roster = {OWNER: None}
        matrix.encryption[SOURCE] = ("M_FORBIDDEN", 403)
        result = json.loads(await _stage(tool))
        encrypted = service.store.get_item(result["item"]["item_id"])
        assert encrypted.source_encrypted
        assert encrypted.status == ShareStatus.PENDING
    assert len(matrix.attempts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("turn_encryption", [True, ("M_FORBIDDEN", 403), False])
async def test_cross_room_attribution_cannot_auto_share_or_hide_turn_encryption(
    turn_encryption: bool | tuple[str, int],
    runtime: ToolRuntimeContext,
    matrix: Matrix,
) -> None:
    """Access to a plaintext room is not evidence that the turn's draft originated there."""
    agent = AgentConfig(display_name="Queue", access={"users": [OWNER]})
    config = runtime.config.model_copy(update={"agents": {runtime.agent_name: agent}})
    matrix.encryption[SOURCE] = turn_encryption
    service = matrix.sharing()
    await service.save_rule(_auto_rule(SourceMatch(source_room_id=OTHER_TARGET)))
    with tool_runtime_context(replace(runtime, config=config)):
        staged = json.loads(
            await _stage(SharingTools(), content_markdown="A draft based on this turn", source_room_id=OTHER_TARGET),
        )
    assert staged["item"]["status"] == "pending"
    assert "verified source room" in staged["downgrade_reason"]
    item = service.store.get_item(staged["item"]["item_id"])
    assert item.source_room_id == OTHER_TARGET
    assert item.source_encrypted == (turn_encryption is not False)
    assert item.intent is None
    if item.source_encrypted:
        with pytest.raises(EncryptionDowngradeRequiredError):
            await service.share(item.item_id, DESTINATION)
    assert not matrix.attempts


@pytest.mark.asyncio
async def test_prefix_only_auto_share_is_client_only(runtime: ToolRuntimeContext, matrix: Matrix) -> None:
    """A model-provided source reference alone cannot establish automatic sharing provenance."""
    service = matrix.sharing()
    await service.save_rule(_auto_rule(SourceMatch(source_ref_prefix="notes/")))
    with tool_runtime_context(runtime):
        staged = json.loads(await _stage(SharingTools(), source_ref="notes/example"))
    assert staged["item"]["status"] == "pending"
    assert "verified source room" in staged["downgrade_reason"]
    assert not matrix.attempts
    assert (await service.stage(DRAFT.model_copy(update={"source_ref": "notes/example"}))).status == ShareStatus.SHARED


@pytest.mark.asyncio
async def test_toolkit_auto_share_rechecks_owner_after_admission(runtime: ToolRuntimeContext, matrix: Matrix) -> None:
    """A surviving poster cannot send against an alias mapping removed while the turn waited."""
    service = matrix.sharing()
    await service.save_rule(_auto_rule())

    def remove_alias() -> None:
        matrix.config = matrix.config.model_copy(update={"authorization": AuthorizationConfig()})

    matrix.at_admission = remove_alias
    with tool_runtime_context(replace(runtime, config_provider=lambda: matrix.config)):
        staged = json.loads(await _stage(SharingTools()))
    assert staged["item"]["status"] == "pending"
    assert "aliases changed" in staged["downgrade_reason"]
    assert service.store.get_item(staged["item"]["item_id"]).intent is None
    assert not matrix.attempts


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_or_restricted", ["restricted", "orchestrator", "poster"])
async def test_restricted_or_unavailable_runtime_cannot_auto_share(
    missing_or_restricted: str,
    runtime: ToolRuntimeContext,
    matrix: Matrix,
) -> None:
    """An already consented rule is not authority to share from a restricted or detached turn."""
    service = matrix.sharing()
    await service.save_rule(_auto_rule())
    if missing_or_restricted == "restricted":
        runtime = replace(runtime, turn_restrictions=TurnRestrictions(denied=frozenset({"any:other:restriction"})))
    elif missing_or_restricted == "orchestrator":
        runtime = replace(runtime, orchestrator=None)
    else:
        matrix.running = False
    with tool_runtime_context(runtime):
        result = json.loads(await _stage(SharingTools()))
    assert result["item"]["status"] == "pending"
    assert result["downgrade_reason"]
    assert not matrix.attempts


@pytest.mark.asyncio
async def test_agent_can_only_create_review_or_disable_rules(runtime: ToolRuntimeContext, matrix: Matrix) -> None:
    """No agent action grants auto-share consent, even to a rule that a client once consented to."""
    service = matrix.sharing()
    auto = await service.save_rule(_auto_rule())
    tool = SharingTools()
    with tool_runtime_context(runtime):
        review = json.loads(
            await tool.sharing_write("create_rule", name="Review", source_kind="note", target_room_id=TARGET),
        )
        saved = service.store.get_rule(review["rule_id"])
        assert saved.delivery_mode == DeliveryMode.QUEUE_FOR_REVIEW
        assert saved.consent_granted_at is None
        assert saved.allow_encryption_downgrade is False
        off = json.loads(await tool.sharing_write("toggle_rule", rule_id=auto.rule_id, enabled=False))
        assert off["enabled"] is False
        assert service.store.get_rule(auto.rule_id).consent_granted_at is None
        on = json.loads(await tool.sharing_write("toggle_rule", rule_id=auto.rule_id, enabled=True))
        assert on["code"] == "forbidden"
        assert "cannot be used" in await tool.sharing_write(
            "toggle_rule",
            rule_id=auto.rule_id,
            name="Edit",
            enabled=True,
        )
        assert json.loads(await tool.sharing_write("toggle_rule", rule_id=saved.rule_id, enabled=True))["enabled"]
    denied = TurnRestrictions(denied=frozenset({AUTOMATION_WRITE_CAPABILITY}))
    with tool_runtime_context(replace(runtime, turn_restrictions=denied)):
        assert "cannot change" in await tool.sharing_write("toggle_rule", rule_id=saved.rule_id, enabled=False)


@pytest.mark.asyncio
async def test_create_rule_validation_hides_unknown_match_key(runtime: ToolRuntimeContext) -> None:
    """A draft accidentally sent as a key in source_match is not echoed in validation errors."""
    private = "Confidential text submitted as a key"
    with tool_runtime_context(runtime):
        result = await SharingTools().sharing_write(
            "create_rule",
            name="Review",
            source_kind="note",
            target_room_id=TARGET,
            source_match={private: "ignored"},
        )
    assert private not in result
    assert json.loads(result) == {
        "tool": "sharing",
        "status": "error",
        "message": "source_match: Extra inputs are not permitted",
    }


def test_tool_schema_action_split_and_registration() -> None:
    """The model sees distinct read/write grants with no consent, encryption or output-path affordances."""
    metadata = builtin_tool_registry().entries["sharing"]
    assert metadata.function_names == metadata.action_scoped_grants == ("sharing_read", "sharing_write")
    assert metadata.requires_primary_runtime
    assert metadata.requires_room_context
    read, write = adapt_toolkit(SharingTools()).functions
    assert read.parameters["properties"]["action"]["enum"] == ["list_items", "get_item", "list_rules"]
    assert write.parameters["properties"]["action"]["enum"] == [
        "stage_item",
        "update_item",
        "dismiss_item",
        "create_rule",
        "toggle_rule",
    ]
    for function in (read, write):
        assert "action" in function.parameters["required"]
        assert not {"mindroom_output_path", "source_encrypted", "confirm_auto_share", "delivery_mode"}.intersection(
            function.parameters["properties"],
        )
