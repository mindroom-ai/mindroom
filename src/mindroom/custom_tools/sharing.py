"""Agent-facing private sharing: review drafts and propose rules, never grant consent."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Literal

from pydantic import TypeAdapter, ValidationError

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.contacts.store import is_contact_room
from mindroom.contacts.turns import contact_room
from mindroom.custom_tools.attachment_helpers import room_access_allowed
from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.matrix.client_delivery import can_send_to_encrypted_room
from mindroom.matrix.room_reconciliation import read_room_state
from mindroom.requester_identity import is_persisted_managed_entity_id, mindroom_user_id
from mindroom.sharing.matrix_access import READ_FAILURES, MatrixSharingAccess
from mindroom.sharing.models import (
    Cursor,
    DeliveryUnavailableError,
    ForbiddenError,
    ItemCreate,
    ItemPatch,
    RuleCreate,
    RulePatch,
    SharingError,
)
from mindroom.sharing.service import SharingService
from mindroom.tool_system.authoring import Toolkit
from mindroom.tools.native_helpers import validate_action_params
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY

if TYPE_CHECKING:
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["SharingTools"]


_READ = {"list_items": "cursor limit", "get_item": "item_id", "list_rules": "cursor limit"}
_REQUIRED = {
    "stage_item": "title content_markdown source_kind",
    "update_item": "item_id",
    "dismiss_item": "item_id",
    "create_rule": "name source_kind target_room_id",
    "toggle_rule": "rule_id enabled",
}
_WRITE = _REQUIRED | {
    "stage_item": _REQUIRED["stage_item"] + " source_room_id source_ref expires_in_days",
    "update_item": "item_id title content_markdown",
    "create_rule": _REQUIRED["create_rule"] + " source_match target_thread_id",
}
_PRIVATE_ROOM = "Use a private DM with invited or joined history visibility, or /api/sharing, for this action."
_ENCRYPTED_REPLY = "Read this draft in an encrypted private DM or via /api/sharing."
_CURSOR = TypeAdapter(Cursor)


def _payload(status: str, **fields: object) -> str:
    return custom_tool_payload("sharing", status, **fields)


def _validation_error(error: ValidationError) -> str:
    # Do not echo private content or user-provided values in a tool error.
    messages = []
    for detail in error.errors(include_input=False):
        loc = detail["loc"]
        if detail["type"] == "extra_forbidden":
            loc = loc[:-1]
        path = ".".join(map(str, loc))
        message = detail["msg"]
        messages.append(f"{path}: {message}" if path else message)
    return "; ".join(messages)


async def _require_private(context: ToolRuntimeContext, service: SharingService) -> None:
    try:
        state = await read_room_state(context.client, context.room_id)
    except READ_FAILURES:
        state = None
    if state is None or ("m.room.create", "") not in state.events:
        raise ForbiddenError(_PRIVATE_ROOM)
    # Matrix defaults absent history visibility to "shared"; require explicit restricted history.
    join_rule = state.events.get(("m.room.join_rules", ""), {"join_rule": "invite"}).get("join_rule")
    history = state.events.get(("m.room.history_visibility", ""), {}).get("history_visibility")
    if join_rule not in ("invite", "private") or history not in ("invited", "joined"):
        raise ForbiddenError(_PRIVATE_ROOM)
    if not any(state.events.get(("m.room.member", alias), {}).get("membership") == "join" for alias in service.aliases):
        raise ForbiddenError(_PRIVATE_ROOM)
    config, paths = service.require_current_owner(), context.runtime_paths
    others = state.present_user_ids() - service.aliases - {context.client.user_id, mindroom_user_id(config, paths)}
    if any(not is_persisted_managed_entity_id(member, config, paths) for member in others):
        raise ForbiddenError(_PRIVATE_ROOM)


def _can_reply_encrypted(context: ToolRuntimeContext) -> bool:
    # The normal reply transport uses its synced room state, not a separate live lookup, to select encryption.
    room = context.client.rooms.get(context.room_id)
    return (
        room is not None
        and room.encrypted
        and can_send_to_encrypted_room(
            context.client,
            context.room_id,
            operation="read_private_share",
        )
    )


async def _scope() -> tuple[ToolRuntimeContext, SharingService] | str:
    context = tool_context_or_error(_payload, "Sharing")
    if isinstance(context, str):
        return context
    config, paths = context.current_config, context.runtime_paths
    try:
        contact = await run_blocking_until_complete(contact_room, config, paths, context.room_id, context.agent_name)
        is_contact = contact is not None or await run_blocking_until_complete(
            partial(is_contact_room, paths, context.room_id, include_unaccepted_inbound=False),
        )
    except (OSError, ValueError) as error:
        msg = "Contact room status is unavailable."
        raise DeliveryUnavailableError(msg) from error
    if is_contact:
        msg = "Private sharing tools are not available in contact rooms."
        raise ForbiddenError(msg)
    orchestrator = context.orchestrator
    matrix = MatrixSharingAccess(
        paths,
        orchestrator.room_poster if orchestrator else lambda _room, _sender: None,
        source_client=context.client,
    )
    service = SharingService(context.requester_id, config, paths, matrix, current_config=lambda: context.current_config)
    return context, service


class SharingTools(Toolkit):
    """Read the requester's private queue and stage content for client review."""

    allow_output_files = False

    def __init__(self) -> None:
        super().__init__(name="sharing", tools=[self.sharing_read, self.sharing_write])

    async def sharing_read(
        self,
        action: Literal["list_items", "get_item", "list_rules"],
        item_id: str | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> str:
        """List compact share items, read a draft by ID, or list standing rules. Draft content and rules require a private DM.

        Args:
            action: list_items, get_item, or list_rules.
            item_id: Item ID for get_item.
            cursor: Optional next_cursor from a previous listing.
            limit: Page size from 1 to 100; defaults to 50.

        """
        try:
            scope = await _scope()
            if isinstance(scope, str):
                return scope
            context, service = scope
            params = {"item_id": item_id, "cursor": cursor, "limit": limit}
            if error := validate_action_params(
                "sharing_read",
                action,
                _READ,
                params,
                required_by_action={"get_item": "item_id"},
            ):
                raise ForbiddenError(error)
            if action != "list_items":
                await _require_private(context, service)
            if action == "get_item":
                item = await run_blocking_until_complete(service.store.get_item, _CURSOR.validate_python(item_id))
                if not _can_reply_encrypted(context) and (
                    item.source_encrypted
                    or (await service.matrix.source_encryption(item.source_room_id, service.aliases)) is not False
                ):
                    raise ForbiddenError(_ENCRYPTED_REPLY)
                return _payload("ok", item=item.view())
            cursor = None if cursor is None else _CURSOR.validate_python(cursor)
            if limit is not None and (type(limit) is not int or not 1 <= limit <= 100):
                msg = "limit must be an integer from 1 to 100."
                raise ForbiddenError(msg)
            size = 50 if limit is None else limit
            if action == "list_items":
                items, next_cursor = await run_blocking_until_complete(service.store.list_items, cursor, size)
                return _payload("ok", items=[item.view(compact=True) for item in items], next_cursor=next_cursor)
            rules, next_cursor = await run_blocking_until_complete(service.store.list_rules, cursor, size)
            return _payload("ok", rules=[rule.view() for rule in rules], next_cursor=next_cursor)
        except SharingError as error:
            return _payload("error", code=error.code, message=str(error))
        except ValidationError as error:
            return _payload("error", message=_validation_error(error))

    async def sharing_write(
        self,
        action: Literal["stage_item", "update_item", "dismiss_item", "create_rule", "toggle_rule"],
        item_id: str | None = None,
        title: str | None = None,
        content_markdown: str | None = None,
        source_kind: Literal["call_excerpt", "note", "agent_draft", "external"] | None = None,
        source_room_id: str | None = None,
        source_ref: str | None = None,
        expires_in_days: int | None = None,
        rule_id: str | None = None,
        name: str | None = None,
        source_match: dict[str, str | list[str]] | None = None,
        target_room_id: str | None = None,
        target_thread_id: str | None = None,
        enabled: bool | None = None,
    ) -> str:
        """Stage, edit or dismiss private share drafts, or create and toggle review-only rules. Cannot approve delivery.

        Args:
            action: stage_item, update_item, dismiss_item, create_rule, or toggle_rule.
            item_id: Owned draft ID for update_item or dismiss_item.
            title: Draft title (up to 200 characters).
            content_markdown: Draft Markdown (up to 32 KiB).
            source_kind: call_excerpt, note, agent_draft, or external; for staging or creating a rule.
            source_room_id: Optional joined source room for staging; defaults to the current room.
            source_ref: Optional source reference for staging.
            expires_in_days: Draft lifetime between 1 and 30 days; defaults to 14.
            rule_id: Owned rule ID for toggle_rule.
            name: Display name of a new review-only rule.
            source_match: Optional exact source_room_id, source_ref_prefix, and/or literal keywords for a new rule.
            target_room_id: Matrix room ID suggested by a new review-only rule.
            target_thread_id: Optional Matrix thread root for the new rule.
            enabled: Enable a review-only rule, or disable any owned rule.

        """
        supplied = {
            key: value for key, value in locals().items() if key not in {"self", "action"} and value is not None
        }
        try:
            scope = await _scope()
            if isinstance(scope, str):
                return scope
            context, service = scope
            if error := validate_action_params("sharing_write", action, _WRITE, supplied, required_by_action=_REQUIRED):
                raise ForbiddenError(error)
            if action == "stage_item":
                return await self._stage(context, service, supplied)
            if action in {"create_rule", "toggle_rule"}:
                if context.turn_restrictions.denies(AUTOMATION_WRITE_CAPABILITY):
                    msg = "This turn cannot change standing sharing rules."
                    raise ForbiddenError(msg)
                if action == "create_rule":
                    rule = await service.save_rule(RuleCreate.model_validate(supplied), agent=True)
                else:
                    identifier = _CURSOR.validate_python(supplied.pop("rule_id"))
                    rule = await service.save_rule(RulePatch.model_validate(supplied), rule_id=identifier, agent=True)
                return _payload("ok", rule_id=rule.rule_id, enabled=rule.enabled)
            await _require_private(context, service)
            identifier = _CURSOR.validate_python(supplied.pop("item_id"))
            if action == "dismiss_item":
                item = await run_blocking_until_complete(service.store.dismiss_item, identifier)
            else:
                item = await service.edit_item(
                    identifier,
                    ItemPatch.model_validate(supplied),
                    turn_room_id=context.room_id,
                )
            return _payload("ok", item=item.view(compact=True))
        except SharingError as error:
            return _payload("error", code=error.code, message=str(error))
        except ValidationError as error:
            return _payload("error", message=_validation_error(error))

    @staticmethod
    async def _stage(context: ToolRuntimeContext, service: SharingService, supplied: dict[str, object]) -> str:
        draft = ItemCreate.model_validate({"source_room_id": context.room_id, **supplied})
        if "source_room_id" in supplied:
            try:
                allowed = draft.source_room_id is not None and await room_access_allowed(
                    context,
                    draft.source_room_id,
                    require_membership=True,
                )
            except READ_FAILURES:
                allowed = False
            if not allowed:
                msg = "The source room is not accessible to this requester."
                raise ForbiddenError(msg)
        reason = None
        if context.turn_restrictions.is_restricted or context.orchestrator is None:
            reason = "This turn can stage items for review but cannot share automatically."
        item = await service.stage(draft, turn_room_id=context.room_id, review_reason=reason)
        return _payload("ok", item=item.view(compact=True), downgrade_reason=item.downgrade_reason)
