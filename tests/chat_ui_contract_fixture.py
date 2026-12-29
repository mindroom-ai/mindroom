"""Generate the real backend wire fixture consumed by MindRoom Chat.

Run `uv run --frozen --no-dev python -m tests.chat_ui_contract_fixture --include-destinations --output <path>`
for a destination-aware Chat checkout. Omitting the flag preserves the legacy fixture byte for byte.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import nio

import mindroom.custom_tools.chat_ui as chat_ui_module
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.custom_tools.chat_ui import ChatUITools
from mindroom.message_target import MessageTarget
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.identity_helpers import entity_ids
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
    runtime_paths_for,
    test_runtime_paths,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


ROOM_ID = "!room:example.org"
THREAD_ID = "$root"
REQUESTER_ID = "@alice:example.org"

CONTRACT_ROOM_ID = "!room:localhost"
CONTRACT_REQUESTER_ID = "@alice:localhost"
CONTRACT_THREAD_ID = "$thread"
CONTRACT_CANVAS_TITLE = "Choose a plan"
# Too large to ride inside an edit, so the backend uploads it and the event carries a reference.
CONTRACT_CANVAS_DOCUMENT_HTML = "<main>" + "<p>Quarterly row</p>" * 2000 + "</main>"
CONTRACT_CANVAS_DOCUMENT_URL = "mxc://localhost/canvas-document"
CONTRACT_CANVAS_UPDATE_HTML = (
    '<form data-mindroom-label="Seats chosen"><input name="seats" value="3"><button>Continue</button></form>'
)
CONTRACT_CANVAS_HTML = (
    '<form data-mindroom-label="Plan chosen"><label><input type="radio" name="plan" value="pro" checked> Pro</label>'
    "<button>Choose</button></form>"
)


def make_chat_ui_context(
    tmp_path: Path,
    *,
    room_id: str = ROOM_ID,
    thread_id: str | None = THREAD_ID,
    reply_to_event_id: str | None = "$request",
    requester_id: str = REQUESTER_ID,
    event_id: str = "$ui-action",
    agent_name: str = "researcher",
    transport_agent_name: str | None = None,
    include_team: bool = False,
) -> ToolRuntimeContext:
    """Build the explicit stable runtime used by Chat UI tool tests and export."""
    config = bind_runtime_paths(
        Config(
            agents={
                "researcher": AgentConfig(display_name="Researcher"),
                "general": AgentConfig(display_name="General"),
            },
            teams=(
                {
                    "research": TeamConfig(
                        display_name="Research Team",
                        role="Coordinate research",
                        agents=["researcher"],
                    ),
                }
                if include_team
                else {}
            ),
        ),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    agent_user_id = entity_ids(config, runtime_paths)[agent_name].full_id
    client = make_matrix_client_mock(user_id=agent_user_id)
    client.room_send.return_value = nio.RoomSendResponse(event_id, room_id)
    return make_test_tool_runtime_context(
        agent_name=agent_name,
        transport_agent_name=transport_agent_name,
        target=MessageTarget.resolve(
            room_id=room_id,
            thread_id=thread_id,
            reply_to_event_id=reply_to_event_id,
            room_mode=thread_id is None,
        ),
        requester_id=requester_id,
        client=client,
        config=config,
        runtime_paths=runtime_paths,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
    )


def sent_chat_ui_content(context: ToolRuntimeContext) -> dict[str, object]:
    """Return the exact content passed to the Matrix room-send boundary."""
    content = context.client.room_send.await_args.kwargs["content"]
    if not isinstance(content, dict):
        msg = "Chat UI contract export expected a dictionary Matrix payload"
        raise TypeError(msg)
    return content


@dataclass(frozen=True)
class _ContractCase:
    action: str
    argument: str = ""
    params: dict[str, str] | None = None


def _contract_cases(*, include_destinations: bool) -> tuple[_ContractCase, ...]:
    sections = ("general", "account", "notifications", "devices", "emojis-stickers", "developer", "about")
    if include_destinations:
        sections = (*sections, "privacy")
    destinations = (
        ("settings/notifications", {"setting": "notificationSound"}),
        ("settings/appearance", {"setting": "messageSpacing"}),
        ("connections/models", None),
        ("connections/agents", {"agent": "researcher"}),
        ("page/usage", None),
        ("room/settings/mindroom", {"setting": "model"}),
        ("room/dialog/triggers", None),
        ("room/panel/plugin/example-plugin/inspector", None),
        ("page/plugin/example-plugin/reports", None),
    )
    actions = (
        *(_ContractCase("open_settings", section) for section in sections),
        *(_ContractCase("open_panel", panel) for panel in ("members", "computer")),
        *(
            _ContractCase("open_ui", destination, params)
            for destination, params in destinations
            if include_destinations
        ),
        _ContractCase("show_canvas"),
        _ContractCase("show_canvas", "update"),
        _ContractCase("show_canvas", "document"),
        _ContractCase("show_canvas", "shared"),
        _ContractCase("show_canvas", "inline"),
        _ContractCase("show_canvas", "page"),
    )
    # Discovery and state reads send no UI actions for Chat to handle.
    registered_actions = set(ChatUITools(enable_show_canvas=True).functions) - {"find_ui", "read_canvas_state"}
    # Legacy case IDs name wire actions, but both are invoked via open_ui.
    exported_actions = {
        "open_ui" if case.action in {"open_settings", "open_panel"} else case.action for case in actions
    }
    if registered_actions != exported_actions:
        msg = (
            "Chat UI contract action coverage differs from registered tools: "
            f"registered={sorted(registered_actions)}, exported={sorted(exported_actions)}"
        )
        raise RuntimeError(msg)
    return actions


async def _invoke_contract_case(tool: ChatUITools, case: _ContractCase) -> str:
    if case.action == "open_settings":
        return await tool.open_ui(f"settings/{case.argument}")
    if case.action == "open_panel":
        return await tool.open_ui(f"room/panel/{case.argument}")
    if case.action == "open_ui":
        return await tool.open_ui(case.argument, case.params)
    if case.action == "show_canvas":
        html = CONTRACT_CANVAS_DOCUMENT_HTML if case.argument == "document" else CONTRACT_CANVAS_HTML
        return await tool.show_canvas(
            title=CONTRACT_CANVAS_TITLE,
            html=html,
            share_state=case.argument == "shared",
            inline=case.argument in {"inline", "page"},
            raw=case.argument == "page",
            width=1440 if case.argument == "page" else None,
            libraries=["chartjs", "katex"] if case.argument == "page" else None,
        )
    msg = f"Unknown Chat UI contract case: {case.action!r}"
    raise ValueError(msg)


def _contract_event(context: ToolRuntimeContext, event_id: str) -> dict[str, object]:
    return {
        "content": sent_chat_ui_content(context),
        "event_id": event_id,
        "origin_server_ts": 100_000,
        "room_id": CONTRACT_ROOM_ID,
        "sender": context.client.user_id,
        "type": "m.room.message",
    }


async def _update_contract_canvas(context: ToolRuntimeContext, original: dict[str, object], edit_id: str) -> str:
    """Serve the created canvas back to the tool and update it in place."""
    event = MagicMock(spec=nio.RoomMessageNotice)
    event.event_id = original["event_id"]
    event.sender = original["sender"]
    event.source = original
    response = nio.RoomGetEventResponse()
    response.event = event
    context.client.room_get_event = AsyncMock(return_value=response)
    context.client.room_send.return_value = nio.RoomSendResponse(edit_id, CONTRACT_ROOM_ID)
    with tool_runtime_context(context):
        return await ChatUITools().show_canvas(
            title=CONTRACT_CANVAS_TITLE,
            html=CONTRACT_CANVAS_UPDATE_HTML,
            canvas_event_id=str(original["event_id"]),
        )


async def build_chat_ui_contract(tmp_path: Path, *, include_destinations: bool = False) -> dict[str, object]:
    """Execute every real Chat UI tool variant and capture its Matrix event."""
    exported_cases: list[dict[str, object]] = []
    for scope, case in product(("thread", "room"), _contract_cases(include_destinations=include_destinations)):
        case_id = f"{scope}/{case.action}"
        if case.argument:
            case_id += f"/{case.argument}"
        slug = case_id.replace("/", "-")
        event_id = f"$chat-ui-contract-{slug}"
        threaded = scope == "thread"
        context = make_chat_ui_context(
            tmp_path / slug,
            room_id=CONTRACT_ROOM_ID,
            thread_id=CONTRACT_THREAD_ID if threaded else None,
            reply_to_event_id="$request" if threaded else None,
            requester_id=CONTRACT_REQUESTER_ID,
            event_id=event_id,
        )
        context.client.upload = AsyncMock(
            return_value=(nio.UploadResponse.from_dict({"content_uri": CONTRACT_CANVAS_DOCUMENT_URL}), None),
        )
        with (
            tool_runtime_context(context),
            patch.object(chat_ui_module, "worker_computer_provider", return_value="browser"),
        ):
            result = json.loads(await _invoke_contract_case(ChatUITools(), case))
        if result.get("status") != "ok" or result.get("event_id") != event_id:
            msg = f"Chat UI contract case {case_id!r} failed to emit: {result!r}"
            raise RuntimeError(msg)
        event = _contract_event(context, event_id)
        exported: dict[str, object] = {"id": case_id, "event": event}
        # A page preview is checked as first shown, so the client reads its raw presentation and width.
        if case.argument in {"update", "shared", "inline"}:
            edit_id = f"{event_id}-edit"
            update = json.loads(await _update_contract_canvas(context, event, edit_id))
            if update.get("status") != "ok" or update.get("revision_event_id") != edit_id:
                msg = f"Chat UI contract case {case_id!r} failed to update: {update!r}"
                raise RuntimeError(msg)
            exported["replacement"] = _contract_event(context, edit_id)
        exported_cases.append(exported)
    return {
        "cases": exported_cases,
        "room_id": CONTRACT_ROOM_ID,
        "version": 1,
        "viewer_id": CONTRACT_REQUESTER_ID,
    }


def serialize_chat_ui_contract(contract: dict[str, object]) -> str:
    """Return canonical JSON matching the client's committed fixture format."""
    return json.dumps(contract, indent=2, sort_keys=True) + "\n"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Output JSON path, or - for stdout")
    parser.add_argument("--include-destinations", action="store_true", help="Include the shared UI destination cases")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Export the deterministic fixture without requiring a Matrix server."""
    args = _parse_args(argv)
    # Keep incidental runtime logs out of the JSON stdout stream.
    with TemporaryDirectory(prefix="mindroom-chat-ui-contract-") as tmp_root, redirect_stdout(sys.stderr):
        serialized = serialize_chat_ui_contract(
            asyncio.run(build_chat_ui_contract(Path(tmp_root), include_destinations=args.include_destinations)),
        )
    if args.output == "-":
        print(serialized, end="")
        return
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(serialized, encoding="utf-8")


if __name__ == "__main__":
    main()
