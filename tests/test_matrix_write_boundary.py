"""Ratchet the raw Matrix write surface and ownership of outbound provenance."""

from __future__ import annotations

import ast
import tomllib
from collections import Counter
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src" / "mindroom"
_RAW_OPS = {"room_send", "room_put_state", "room_redact"}
# A raw reference includes bound method aliases; count occurrences even within an approved owner.
_RAW_WRITERS = {
    ("active_runs.py", "ActiveRunPublisher._put_state", "room_put_state"): "active run state",
    ("custom_tools/matrix_api.py", "MatrixApiTools._put_state", "room_put_state"): "policy-checked state tool",
    ("custom_tools/matrix_api.py", "MatrixApiTools._redact", "room_redact"): "policy-checked redaction tool",
    ("custom_tools/matrix_user_writes.py", "_event_write", "http:redact"): "redact as the authorized human actor",
    ("delivery_gateway.py", "DeliveryGateway._redact_owed", "room_redact"): "remove an owed reply",
    ("hooks/matrix_admin.py", "_BoundHookMatrixAdmin.put_room_state", "room_put_state"): "bounded hook state writer",
    ("hooks/state.py", "_put_hook_room_state", "room_put_state"): "hook state storage",
    ("legacy_thread_tags.py", "_put", "room_put_state"): "temporary verified legacy tag conversion and retirement",
    ("matrix/avatar.py", "set_room_avatar_from_file", "room_put_state"): "room avatar state",
    ("matrix/client_delivery.py", "_send_prepared_room_message", "room_send"): "central timeline transport",
    ("matrix/client_room_admin.py", "room_encryption_enable_failure", "room_put_state"): "encryption state",
    ("matrix/client_room_admin.py", "ensure_managed_room_power_levels", "room_put_state"): "managed power levels",
    ("matrix/client_room_admin.py", "ensure_room_admin_power_levels", "room_put_state"): "room admin power levels",
    ("matrix/client_room_admin.py", "_set_room_join_rule", "room_put_state"): "room join rules",
    ("matrix/client_room_admin.py", "ensure_room_name", "room_put_state"): "room name state",
    ("matrix/client_room_admin.py", "add_room_to_space", "room_put_state"): "space child state",
    ("matrix/owner_device_client.py", "OwnerDeviceClient.room_send", "room_send"): "transport below central delivery",
    ("matrix/personal_rooms.py", "PersonalRoomService._set_avatar", "room_put_state"): "personal room avatar",
    ("matrix/room_accounts.py", "reconcile_room_accounts", "room_put_state"): "room account bindings",
    ("matrix/room_accounts.py", "reconcile_room_router_binding", "room_put_state"): "room router binding",
    ("matrix/room_thread_mode.py", "reconcile_room_thread_mode", "room_put_state"): "room thread settings",
    ("matrix/rooms.py", "ensure_server_emoji_room", "room_put_state"): "emoji room alias and power levels",
    ("matrix_rtc/call_session.py", "CallSession._publish_membership", "room_put_state"): "RTC membership signaling",
    ("matrix_rtc/call_session.py", "CallSession._clear_membership", "room_put_state"): "RTC membership cleanup",
    ("orchestration/server_state.py", "publish_server_state", "room_put_state"): "server discovery state",
    ("room_settings.py", "write_room_setting", "room_put_state"): "room settings state",
    ("scheduling/tasks.py", "put_scheduled_task_state_content", "room_put_state"): "scheduled task state",
    ("steward_duties.py", "room_state_response_as_steward", "room_put_state"): "steward-owned state",
    ("thread_tags.py", "_put_thread_tag_state", "room_put_state"): "thread tag state",
    ("tool_jobs/publication.py", "JobStatePublisher._publish_room", "room_put_state"): "job progress state",
    ("topic_generator.py", "ensure_room_has_topic", "room_put_state"): "room topic state",
}
_ADDITIONAL_REFERENCES = {
    ("matrix/client_delivery.py", "_send_prepared_room_message", "room_send"): 1,
    ("matrix/owner_device_client.py", "OwnerDeviceClient.room_send", "room_send"): 1,
    ("matrix/rooms.py", "ensure_server_emoji_room", "room_put_state"): 1,
}
_PROVENANCE_NAMES = {
    "ACTING_REQUESTER_KEY",
    "TURN_RESTRICTIONS_KEY",
    "turn_restrictions_extra_content",
    "com.mindroom.acting_requester",
    "com.mindroom.turn_restrictions",
}
_PROVENANCE_OWNERS = {
    "constants.py",
    "ingress_validation.py",
    "matrix/provenance.py",
    "router/route_event.py",
    "thread_workflow.py",
    "turn_restrictions.py",
}


def _raw_op(node: ast.AST, module: str) -> str | None:
    match node:
        case ast.Attribute(attr=op) if op in _RAW_OPS:
            return op
        case ast.Call(
            func=ast.Name(id="getattr") | ast.Attribute(attr="getattr"),
            args=[_, ast.Constant(value=str(op)), *_],
        ) if op in _RAW_OPS:
            return op
        case ast.Constant(value=str(path)) if module == "custom_tools/matrix_user_writes.py":
            return next((f"http:{route}" for route in ("send", "state", "redact") if f"/{route}/" in path), None)
    return None


class _WriteBoundary(ast.NodeVisitor):
    def __init__(self, module: str) -> None:
        self.module = module
        self.scope: list[str] = []
        self.writes: Counter[tuple[str, str, str]] = Counter()
        self.provenance_references: set[str] = set()

    def generic_visit(self, node: ast.AST) -> None:
        """Inspect references as well as calls, retaining their enclosing owner."""
        owns_scope = isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        if owns_scope:
            self.scope.append(node.name)
        if (op := _raw_op(node, self.module)) is not None:
            self.writes[self.module, ".".join(self.scope), op] += 1
        match node:
            case ast.Name(id=name) | ast.Attribute(attr=name) | ast.alias(name=name) | ast.Constant(value=str(name)):
                if name in _PROVENANCE_NAMES:
                    self.provenance_references.add(name)
        super().generic_visit(node)
        if owns_scope:
            self.scope.pop()


def test_matrix_writes_stay_at_their_reviewed_boundary() -> None:
    """New raw writes and stale exceptions both require an explicit boundary change."""
    writes: Counter[tuple[str, str, str]] = Counter()
    provenance_owners: dict[str, set[str]] = {}
    for path in _SRC.rglob("*.py"):
        module = path.relative_to(_SRC).as_posix()
        boundary = _WriteBoundary(module)
        boundary.visit(ast.parse(path.read_text(encoding="utf-8"), filename=module))
        writes.update(boundary.writes)
        if boundary.provenance_references:
            provenance_owners[module] = boundary.provenance_references
    expected = Counter(dict.fromkeys(_RAW_WRITERS, 1)) + Counter(_ADDITIONAL_REFERENCES)
    assert writes == expected, f"Unreviewed raw writes: {writes - expected}; stale entries: {expected - writes}"
    assert provenance_owners.keys() == _PROVENANCE_OWNERS, (
        f"Unreviewed provenance references: {provenance_owners.keys() - _PROVENANCE_OWNERS}; "
        f"stale entries: {_PROVENANCE_OWNERS - provenance_owners.keys()}"
    )


def test_source_provenance_visibility_is_reserved_for_turn_origins() -> None:
    """Derived publication modules must not acquire an import path for minting source authority."""
    config = tomllib.loads((_ROOT / "tach.toml").read_text(encoding="utf-8"))
    source = next(module for module in config["modules"] if module.get("path") == "mindroom.matrix.source_provenance")
    assert set(source["visibility"]) == {
        "mindroom.api.connections_contacts",
        "mindroom.automations.runner",
        "mindroom.bot_room_lifecycle",
        "mindroom.contacts.federation",
        "mindroom.external_triggers.executor",
        "mindroom.hooks.sender",
        "mindroom.reactive_triggers.dispatch",
        "mindroom.router.relay",
        "mindroom.scheduling.executor",
        "mindroom.slack.turns",
        "mindroom.thread_summary.automatic",
    }
