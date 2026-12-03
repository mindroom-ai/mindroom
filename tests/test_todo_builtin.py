"""Tests for the built-in todo tool."""

from __future__ import annotations

import json
import os
import sys
import threading
import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

import mindroom.custom_tools.todo as todo_module
import mindroom.custom_tools.todo_template_render as todo_template_render_module
import mindroom.tool_system.skills as skills_module
import mindroom.tools  # noqa: F401
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.custom_tools.todo_poke import (
    ThreadHumanActivity,
    TodoPokeDeps,
    TodoPokePolicy,
    TodoPokeRequesterKind,
    scan_todo_pokes,
)
from mindroom.custom_tools.todo_state import state_root, todos_path
from mindroom.message_target import MessageTarget
from mindroom.session_ids import create_session_id
from mindroom.tool_system.invocation import ToolCallContext, execute_tool_call
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.turn_restrictions import (
    AUTOMATION_WRITE_CAPABILITY,
    SLACK_WRITE_CAPABILITY,
    UNRESTRICTED,
    GitHubPRScope,
    TurnRestrictions,
)
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.conftest import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_relation_lookup,
    plant_workspace_entry,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.identity_helpers import entity_ids

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.custom_tools.todo import TodoTools


def _config(tmp_path: Path) -> Config:
    return bind_runtime_paths(
        Config(agents={"code": AgentConfig(display_name="Code", rooms=["!room:localhost"])}),
        runtime_paths=test_runtime_paths(tmp_path),
    )


def _todo(config: Config) -> TodoTools:
    """Build the todo toolkit for ``config``'s runtime, as an agent's build outside a worker does."""
    return cast(
        "TodoTools",
        get_tool_by_name("todo", runtime_paths_for(config), worker_target=None, tools=builtin_tool_registry()),
    )


def _restricted_config(tmp_path: Path) -> Config:
    """Return a room where anyone listed may use `code`, but only `@user` may address `secret`."""
    return bind_runtime_paths(
        Config(
            agents={
                "code": AgentConfig(
                    display_name="Code",
                    rooms=["!room:localhost"],
                    access=ResponderAccessConfig(
                        users=["@user:localhost", "@attacker:localhost", "@bridge:localhost"],
                    ),
                ),
                "secret": AgentConfig(
                    display_name="Secret",
                    rooms=["!room:localhost"],
                    access=ResponderAccessConfig(users=["@user:localhost"]),
                ),
            },
            bot_accounts=["@bridge:localhost"],
        ),
        runtime_paths=test_runtime_paths(tmp_path),
    )


def _tool_context(
    config: Config,
    *,
    agent_name: str = "code",
    room_id: str = "!room:localhost",
    thread_id: str | None = None,
    resolved_thread_id: str | None = "$thread-root",
    requester_id: str = "@user:localhost",
) -> ToolRuntimeContext:
    return make_test_tool_runtime_context(
        agent_name=agent_name,
        target=MessageTarget(
            room_id=room_id,
            source_thread_id=thread_id,
            resolved_thread_id=resolved_thread_id,
            reply_to_event_id=None,
            session_id=create_session_id(room_id, resolved_thread_id),
        ),
        requester_id=requester_id,
        client=AsyncMock(),
        config=config,
        runtime_paths=runtime_paths_for(config),
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        room=MagicMock(),
        storage_path=None,
    )


def _todos_path(config: Config, *, room_id: str, thread_id: str) -> Path:
    return todos_path(runtime_paths_for(config).storage_root / "todo", room_id, thread_id)


def _read_todos(
    config: Config,
    *,
    room_id: str = "!room:localhost",
    thread_id: str = "$thread-root",
) -> dict[str, object]:
    return json.loads(_todos_path(config, room_id=room_id, thread_id=thread_id).read_text(encoding="utf-8"))


def _workspace_template_dir(config: Config) -> Path:
    return runtime_paths_for(config).storage_root / "agents" / "code" / "workspace" / "todo" / "templates"


def _write_workspace_template(config: Config, name: str, text: str) -> None:
    template_dir = _workspace_template_dir(config)
    template_dir.mkdir(parents=True, exist_ok=True)
    (template_dir / f"{name}.yaml.j2").write_text(text, encoding="utf-8")


def test_todo_is_registered_as_builtin_tool(tmp_path: Path) -> None:
    """Todo should be available without configuring an external plugin."""
    config = _config(tmp_path)

    assert "todo" in builtin_tool_registry()
    metadata = builtin_tool_registry().entries["todo"]
    assert metadata.display_name == "Todo"
    assert metadata.setup_type == "none"
    assert metadata.requires_room_context is True
    assert set(metadata.function_names) == {"todo"}

    tool = _todo(config)

    assert tool.__class__.__name__ == "TodoTools"
    assert tool.name == "todo"


def test_todo_tool_schemas_include_model_visible_arguments(tmp_path: Path) -> None:
    """Runtime annotations should resolve so the derived tool schemas expose tool-call arguments."""
    config = _config(tmp_path)
    tool = _todo(config)
    schemas: dict[str, dict[str, object]] = {}
    for function in adapt_toolkit(tool).functions:
        schemas[function.name] = dict(function.parameters)

    assert list(schemas) == ["todo"]
    todo_params = schemas["todo"]["properties"]

    assert {"action", "tasks", "title", "todo_id", "status", "template_name", "params"}.issubset(todo_params)
    assert todo_params["action"]["enum"] == [
        "plan",
        "add",
        "list",
        "update",
        "apply_template",
        "list_templates",
    ]


def test_todo_plan_and_complete_persist_under_current_thread(tmp_path: Path) -> None:
    """Tool calls should persist a per-thread work plan under MindRoom state."""
    config = _config(tmp_path)
    tool = _todo(config)

    with tool_runtime_context(_tool_context(config)):
        result = tool.todo(action="plan", tasks="[high] Design API\nImplement storage")

    assert "Created 2 item" in result
    state = _read_todos(config)
    assert state["room_id"] == "!room:localhost"
    assert state["thread_id"] == "$thread-root"
    assert [item["title"] for item in state["items"]] == ["Design API", "Implement storage"]
    assert [item["priority"] for item in state["items"]] == ["high", "medium"]
    assert [item["assigned_agent"] for item in state["items"]] == ["code", "code"]

    first_id = state["items"][0]["id"]
    second_id = state["items"][1]["id"]
    with tool_runtime_context(_tool_context(config)):
        dep_result = tool.todo(action="update", todo_id=second_id, depends_on=first_id)
        complete_result = tool.todo(action="update", todo_id=first_id, status="done")

    assert "depends_on" in dep_result
    assert "Now unblocked" in complete_result
    updated = _read_todos(config)
    assert updated["items"][0]["status"] == "done"
    assert updated["items"][1]["depends_on"] == [first_id]
    assert updated["items"][0]["completed_at"] == updated["items"][0]["updated_at"] == updated["updated_at"]


@pytest.mark.asyncio
async def test_list_todos_reads_a_string_flag_as_the_boolean_it_names(tmp_path: Path) -> None:
    """Call validation turns a ``show_all`` string into the boolean it names before ``list_todos`` runs."""
    config = _config(tmp_path)
    tool = _todo(config)
    todo_fn = next(function for function in adapt_toolkit(tool).functions if function.name == "todo")
    call = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="plan", tasks="Design API")
        tool.todo(action="update", todo_id=_read_todos(config)["items"][0]["id"], status="done")
        # Parsing a model's arguments already reads a top-level "false" as False; arguments that skip parsing, as a
        # resumed call's do, reach the entrypoint as sent, so only the coercion turns this one into a boolean.
        hidden = await execute_tool_call(todo_fn, {"action": "list", "show_all": "false"}, call, middleware=())
        shown = await execute_tool_call(todo_fn, {"action": "list", "show_all": "true"}, call, middleware=())

    assert "Done/Cancelled" not in hidden.content
    assert "Done/Cancelled" in shown.content


def test_add_todo_rejects_empty_title(tmp_path: Path) -> None:
    """A blank title should not create an actionable item."""
    config = _config(tmp_path)
    tool = _todo(config)

    with tool_runtime_context(_tool_context(config)):
        result = tool.todo(action="add", title="   ")

    assert result == "Title cannot be empty."
    assert not _todos_path(config, room_id="!room:localhost", thread_id="$thread-root").exists()


def test_todo_defaults_to_the_agent_whose_call_it_is(tmp_path: Path) -> None:
    """A call defaults its assignee to the agent its tool runtime context names, never a team id."""
    config = _config(tmp_path)
    tool = _todo(config)

    with tool_runtime_context(_tool_context(config, agent_name="code")):
        plan_result = tool.todo(action="plan", tasks="Team plan")
        add_result = tool.todo(action="add", title="  Team item  ")
        template_result = tool.todo(
            action="apply_template",
            template_name="mindroom-dev",
            params={"ISSUE_REF": "ISSUE-1", "REPO": "mindroom"},
        )

    assert "Created 1 item" in plan_result
    assert "Created" in add_result
    assert "Applied template `mindroom-dev`" in template_result
    state = _read_todos(config)
    by_title = {item["title"]: item for item in state["items"]}  # type: ignore[union-attr]
    assert by_title["Team plan"]["assigned_agent"] == "code"
    assert by_title["Team item"]["title"] == "Team item"
    assert by_title["Team item"]["assigned_agent"] == "code"
    assert "dev_team" not in {item["assigned_agent"] for item in state["items"]}  # type: ignore[union-attr]


def test_plan_default_and_template_explicit_assignee_precedence(tmp_path: Path) -> None:
    """Plan and template defaults use the caller, while explicit template assignees win."""
    config = bind_runtime_paths(
        Config(
            agents={
                "code": AgentConfig(display_name="Code", rooms=["!room:localhost"]),
                "reviewer": AgentConfig(display_name="Reviewer", rooms=["!room:localhost"]),
            },
        ),
        runtime_paths=test_runtime_paths(tmp_path),
    )
    tool = _todo(config)
    _write_workspace_template(
        config,
        "assignee-precedence",
        """name: assignee-precedence
version: "1"
description: Assignee precedence regression.
todos:
  - title: Default template item
  - title: Explicit template item
    assigned_agent: reviewer
""",
    )

    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="plan", tasks="Default plan item")
        tool.todo(action="apply_template", template_name="assignee-precedence", params={})

    by_title = {item["title"]: item["assigned_agent"] for item in _read_todos(config)["items"]}  # type: ignore[index]
    assert by_title == {
        "Default plan item": "code",
        "Default template item": "code",
        "Explicit template item": "reviewer",
    }


def test_todo_team_default_assignee_is_unassigned(tmp_path: Path) -> None:
    """A call in a team's tool runtime context stores no assignee rather than the team id."""
    config = _config(tmp_path)
    tool = _todo(config)

    with tool_runtime_context(_tool_context(config, agent_name="dev_team")):
        result = tool.todo(action="add", title="Team-owned item")

    assert "Created" in result
    state = _read_todos(config)
    assert state["items"][0]["assigned_agent"] == ""  # type: ignore[index]


def test_todo_thread_storage_keys_do_not_collide_for_similar_ids(tmp_path: Path) -> None:
    """Matrix IDs that normalize to the same slug should still use separate state files."""
    config = _config(tmp_path)
    tool = _todo(config)
    first_room = "!room-a:localhost"
    second_room = "!room_a:localhost"

    assert _todos_path(config, room_id=first_room, thread_id="$thread-root") != _todos_path(
        config,
        room_id=second_room,
        thread_id="$thread-root",
    )

    with tool_runtime_context(_tool_context(config, room_id=first_room)):
        tool.todo(action="plan", tasks="First room item")
    with tool_runtime_context(_tool_context(config, room_id=second_room)):
        tool.todo(action="plan", tasks="Second room item")

    first_state = _read_todos(config, room_id=first_room)
    second_state = _read_todos(config, room_id=second_room)
    assert first_state["items"][0]["title"] == "First room item"  # type: ignore[index]
    assert second_state["items"][0]["title"] == "Second room item"  # type: ignore[index]


def test_update_todo_validates_before_mutating_and_can_clear_dependencies(tmp_path: Path) -> None:
    """Rejected updates should not persist earlier field changes, and empty depends_on clears deps."""
    config = _config(tmp_path)
    tool = _todo(config)

    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="plan", tasks="Root\nChild")
    state = _read_todos(config)
    root_id = state["items"][0]["id"]  # type: ignore[index]
    child_id = state["items"][1]["id"]  # type: ignore[index]

    with tool_runtime_context(_tool_context(config)):
        invalid_result = tool.todo(
            action="update",
            todo_id=child_id,
            title="Mutated title",
            depends_on="missing",
        )

    assert "Dependency `missing` not found" in invalid_result
    unchanged = _read_todos(config)
    assert unchanged["items"][1]["title"] == "Child"  # type: ignore[index]

    with tool_runtime_context(_tool_context(config)):
        blank_title_result = tool.todo(action="update", todo_id=child_id, title="   ")

    assert blank_title_result == "Title cannot be empty."
    unchanged = _read_todos(config)
    assert unchanged["items"][1]["title"] == "Child"  # type: ignore[index]

    with tool_runtime_context(_tool_context(config)):
        set_result = tool.todo(action="update", todo_id=child_id, depends_on=root_id)
        clear_result = tool.todo(action="update", todo_id=child_id, depends_on="")

    assert "depends_on" in set_result
    assert "depends_on=[]" in clear_result
    cleared = _read_todos(config)
    assert cleared["items"][1]["depends_on"] == []  # type: ignore[index]


def test_update_todo_accepts_only_stored_statuses(tmp_path: Path) -> None:
    """Invalid statuses are refused, and a valid status is written in lowercase."""
    config = _config(tmp_path)
    tool = _todo(config)

    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="plan", tasks="Only")
        item_id = _read_todos(config)["items"][0]["id"]  # type: ignore[index]
        invalid_result = tool.todo(action="update", todo_id=item_id, status="paused")
        cancelled_result = tool.todo(action="update", todo_id=item_id, status="Cancelled")
        listing = tool.todo(action="list", show_all=True)

    assert invalid_result == "Invalid status 'paused'. Must be: open, waiting, done, cancelled."
    assert cancelled_result == f"Updated `{item_id}`: status=cancelled"
    assert _read_todos(config)["items"][0]["status"] == "cancelled"  # type: ignore[index]
    assert f"- cancelled `{item_id}` Only" in listing


def test_add_rejects_non_initial_status_without_creating_state(tmp_path: Path) -> None:
    """Only open and waiting are valid when adding an item."""
    config = _config(tmp_path)
    tool = _todo(config)
    with tool_runtime_context(_tool_context(config)):
        for status in ("done", "cancelled", "paused"):
            assert tool.todo(action="add", title="Task", status=status) == (
                f"Invalid status '{status}'. Must be: open, waiting."
            )
    assert not _todos_path(config, room_id="!room:localhost", thread_id="$thread-root").exists()


def test_waiting_todos_and_their_dependents_are_listed_separately(tmp_path: Path) -> None:
    """Waiting is nonactionable, even without a dependency, and reopening it does not unblock dependents."""
    config = _config(tmp_path)
    tool = _todo(config)
    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="add", title="External review", status="Waiting", priority="high")
        tool.todo(action="add", title="Other work")
        items = _read_todos(config)["items"]
        assert isinstance(items, list)
        review_id, other_id = (item["id"] for item in items)
        tool.todo(action="add", title="Ship", depends_on=review_id)
        tool.todo(action="add", title="Notify", status="waiting", depends_on=review_id, priority="low")
        actionable, waiting = tool.todo(action="list").split("**Waiting:**")
        waiting, blocked = waiting.split("**Blocked:**")
        assert f"`{other_id}` Other work" in actionable
        assert f"- orange `{review_id}` External review [high] @code" in waiting
        assert waiting.index("External review") < waiting.index("Notify")
        assert "Notify" not in blocked
        assert f"Ship waiting on `{review_id}`" in blocked

        tool.todo(action="update", todo_id=review_id, status="open")
        assert f"Ship waiting on `{review_id}`" in tool.todo(action="list")
        assert tool.todo(action="update", todo_id=review_id, status="waiting") == (
            f"Updated `{review_id}`: status=waiting"
        )
        assert "Now unblocked:" in tool.todo(action="update", todo_id=review_id, status="done")
        assert "Ship waiting on" not in tool.todo(action="list")


def test_normalized_noop_update_keeps_timestamps(tmp_path: Path) -> None:
    """Repeating the same fields as the same requester must not look like changed work."""
    config = _config(tmp_path)
    tool = _todo(config)
    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="add", title="External review", status="waiting", priority="high")
        before = _read_todos(config)
        items = before["items"]
        assert isinstance(items, list)
        assert (
            tool.todo(
                action="update",
                todo_id=items[0]["id"],
                title=" External review ",
                status="Waiting",
                priority="HIGH",
                assigned_agent=" code ",
                depends_on="",
            )
            == "No changes."
        )
    assert _read_todos(config) == before


def test_todo_update_can_only_add_denials(tmp_path: Path) -> None:
    """Even an otherwise unchanged update can add denials; later unrestricted writes cannot erase them."""
    config = _config(tmp_path)
    tool = _todo(config)
    ctx = _tool_context(config)
    automation = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))
    slack = TurnRestrictions(frozenset({SLACK_WRITE_CAPABILITY}))
    with tool_runtime_context(replace(ctx, turn_restrictions=automation)):
        tool.todo(action="add", title="Review")
    item_id = _read_todos(config)["items"][0]["id"]

    with tool_runtime_context(replace(ctx, turn_restrictions=slack)):
        assert tool.todo(action="update", todo_id=item_id, title="Review").startswith("Updated")
        after = _read_todos(config)
        assert tool.todo(action="update", todo_id=item_id, title="Review") == "No changes."
    assert _read_todos(config) == after
    with tool_runtime_context(ctx):
        tool.todo(action="update", todo_id=item_id, title="Review again")
    item = _read_todos(config)["items"][0]
    assert item["title"] == "Review again"
    assert item["turn_restrictions"] == {"denied": [AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY]}


@pytest.mark.parametrize("status", ["done", "cancelled"])
def test_terminal_todo_propagates_denials_to_all_direct_dependents(tmp_path: Path, status: str) -> None:
    """Completing a restricted prerequisite propagates its denials even to waiting and still-blocked work."""
    config = _config(tmp_path)
    config.agents["reviewer"] = AgentConfig(display_name="Reviewer", rooms=["!room:localhost"])
    tool = _todo(config)
    ctx = _tool_context(config)
    automation = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))
    slack = TurnRestrictions(frozenset({SLACK_WRITE_CAPABILITY}))
    with tool_runtime_context(replace(ctx, turn_restrictions=automation)):
        tool.todo(action="add", title="Prerequisite")
    first_id = _read_todos(config)["items"][0]["id"]

    with tool_runtime_context(replace(ctx, turn_restrictions=slack, requester_id="@alice:localhost")):
        tool.todo(action="add", title="Another prerequisite")
        other_id = _read_todos(config)["items"][1]["id"]
        tool.todo(action="add", title="Ready afterward", depends_on=first_id, assigned_agent="reviewer")
        tool.todo(action="add", title="Still blocked", depends_on=f"{first_id},{other_id}")
        tool.todo(action="add", title="Waiting", depends_on=first_id, status="waiting")
    before = _read_todos(config)["items"]

    with tool_runtime_context(ctx):
        result = tool.todo(action="update", todo_id=first_id, status=status)
    assert result.endswith(f"Now unblocked: `{before[2]['id']}` Ready afterward")
    items = _read_todos(config)["items"]
    assert items[1] == before[1]
    for original, dependent in zip(before[2:], items[2:], strict=True):
        assert dependent == {
            **original,
            "turn_restrictions": {"denied": [AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY]},
        }


@pytest.mark.asyncio
async def test_waiting_todo_carries_denials_when_it_leaves_scope_and_unblocks_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When B goes waiting, A is poked with B's denials; finishing B wakes A and C with those denials."""
    now = datetime(2026, 7, 18, 12, tzinfo=UTC)
    monkeypatch.setattr(todo_module, "_now_iso", lambda: now.isoformat())
    config = _config(tmp_path)
    tool = _todo(config)
    ctx = _tool_context(config)
    with tool_runtime_context(ctx):
        tool.todo(action="add", title="A")
        tool.todo(action="add", title="B")
        b_id = _read_todos(config)["items"][1]["id"]
        tool.todo(action="add", title="C", depends_on=b_id)

    sender = AsyncMock(side_effect=["$first-poke", "$second-poke", "$third-poke"])
    deps = TodoPokeDeps(
        state_root=state_root(runtime_paths_for(config)),
        suppressed_threads_query=AsyncMock(return_value=frozenset()),
        thread_activity_query=AsyncMock(return_value=ThreadHumanActivity(None)),
        idle_check=lambda _agent: True,
        sender=sender,
        requester_kind=lambda _requester, _agent, _room: TodoPokeRequesterKind.HUMAN,
        clock=lambda: now,
    )
    policy = TodoPokePolicy(quiet_seconds=0)
    assert await scan_todo_pokes(policy, deps) == 1
    assert {item["title"] for item in sender.await_args.args[-2]["items"]} == {"A", "B"}
    assert sender.await_args.args[-1] == UNRESTRICTED

    now += timedelta(seconds=policy.cooldown_seconds)
    restricted = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY}))
    with tool_runtime_context(replace(ctx, turn_restrictions=restricted)):
        assert tool.todo(action="update", todo_id=b_id, status="waiting").endswith("status=waiting")
    assert await scan_todo_pokes(policy, deps) == 1
    assert [item["title"] for item in sender.await_args.args[-2]["items"]] == ["A"]
    assert sender.await_args.args[-1] == restricted

    now += timedelta(seconds=policy.cooldown_seconds)
    with tool_runtime_context(ctx):
        assert "Now unblocked:" in tool.todo(action="update", todo_id=b_id, status="done")
    assert await scan_todo_pokes(policy, deps) == 1
    assert {item["title"] for item in sender.await_args.args[-2]["items"]} == {"A", "C"}
    assert sender.await_args.args[-1] == restricted


def test_update_todo_assignee_rules(tmp_path: Path) -> None:
    """An unknown assignee is refused, an empty one changes nothing, and a whitespace-only one clears it."""
    config = _config(tmp_path)
    tool = _todo(config)

    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="add", title="Review")
        item_id = _read_todos(config)["items"][0]["id"]  # type: ignore[index]
        unknown_result = tool.todo(action="update", todo_id=item_id, assigned_agent=" missing ")
        empty_result = tool.todo(action="update", todo_id=item_id, assigned_agent="")
        cleared_result = tool.todo(action="update", todo_id=item_id, assigned_agent="  ")

    assert unknown_result == "Unknown agent 'missing'. Available: code"
    assert empty_result == "No fields to update."
    assert cleared_result == f"Updated `{item_id}`: assigned="
    assert _read_todos(config)["items"][0]["assigned_agent"] == ""  # type: ignore[index]


def test_add_todo_rejects_unknown_priority(tmp_path: Path) -> None:
    """A priority outside low, medium, high, and critical creates nothing."""
    config = _config(tmp_path)
    tool = _todo(config)

    with tool_runtime_context(_tool_context(config)):
        result = tool.todo(action="add", title="Ship", priority="Urgent")

    assert result == "Invalid priority 'urgent'. Must be: low, medium, high, critical."
    assert not _todos_path(config, room_id="!room:localhost", thread_id="$thread-root").exists()


def test_todo_ids_created_in_one_call_never_repeat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A generated ID that an earlier item of the same call took is drawn again."""
    config = _config(tmp_path)
    tool = _todo(config)
    drawn = iter(["aaaaaaaa", "aaaaaaaa", "bbbbbbbb"])
    monkeypatch.setattr(todo_module, "uuid", SimpleNamespace(uuid4=lambda: uuid.UUID(next(drawn).ljust(32, "0"))))

    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="plan", tasks="First\nSecond")

    assert [item["id"] for item in _read_todos(config)["items"]] == ["aaaaaaaa", "bbbbbbbb"]


def test_update_todo_rejects_runtime_dependency_cycle(tmp_path: Path) -> None:
    """Runtime dependency edits should reject cycles and leave existing state unchanged."""
    config = _config(tmp_path)
    tool = _todo(config)

    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="plan", tasks="Root\nChild")
    state = _read_todos(config)
    root_id = state["items"][0]["id"]  # type: ignore[index]
    child_id = state["items"][1]["id"]  # type: ignore[index]

    with tool_runtime_context(_tool_context(config)):
        set_child_dep = tool.todo(action="update", todo_id=child_id, depends_on=root_id)
        cycle_result = tool.todo(action="update", todo_id=root_id, depends_on=child_id)

    assert "depends_on" in set_child_dep
    assert cycle_result == f"Adding dependency `{child_id}` would create a cycle."
    updated = _read_todos(config)
    assert updated["items"][0]["depends_on"] == []  # type: ignore[index]
    assert updated["items"][1]["depends_on"] == [root_id]  # type: ignore[index]


def test_todo_bundled_templates_are_visible_and_apply(tmp_path: Path) -> None:
    """Built-in templates should ship with the package and create dependent todos."""
    config = _config(tmp_path)
    tool = _todo(config)

    with tool_runtime_context(_tool_context(config)):
        listing = tool.todo(action="list_templates")
        preview = tool.todo(
            action="apply_template",
            template_name="mindroom-dev",
            params={"ISSUE_REF": "ISSUE-9", "REPO": "mindroom"},
            dry_run=True,
        )
        result = tool.todo(
            action="apply_template",
            template_name="mindroom-dev",
            params={"ISSUE_REF": "ISSUE-9", "REPO": "mindroom"},
        )

    assert "`mindroom-dev`" in listing
    assert "Preview:" in preview
    assert "ISSUE-9" in preview
    assert "- `BRANCH`: `issue-9`" in preview
    assert "- `BASE`: `origin/main`" in preview
    assert "Applied template `mindroom-dev`" in result
    assert "- `BRANCH`: `issue-9`" in result
    state = _read_todos(config)
    items = state["items"]
    assert len(items) > 1
    assert any(item["depends_on"] for item in items)


def test_mindroom_dev_template_keeps_free_text_params_exactly(tmp_path: Path) -> None:
    """Quotes, backslashes, and emoji in free-text params should reach the todo titles as typed."""
    config = _config(tmp_path)
    tool = _todo(config)
    issue_ref = 'Fix "quoted" C:\\temp 🐛'
    branch = 'fix/"quoted"'

    with tool_runtime_context(_tool_context(config)):
        tool.todo(
            action="apply_template",
            template_name="mindroom-dev",
            params={"ISSUE_REF": issue_ref, "BRANCH": branch, "REPO": "mindroom"},
        )

    titles = [item["title"] for item in _read_todos(config)["items"]]
    assert titles[0] == f"Create living report for {issue_ref} in the repo notes or task file"
    assert titles[1] == f"Create implementation plan for {issue_ref} on {branch}"
    assert titles[3] == f"Run focused automated tests for {issue_ref}"
    assert titles[-1] == f"Push {branch} and open PR if IS_PR is true"


def test_parallel_review_loop_template_allows_unanimous_approval_exit(tmp_path: Path) -> None:
    """The review-loop template should not force a rerun after first-round approval."""
    config = _config(tmp_path)
    tool = _todo(config)

    with tool_runtime_context(_tool_context(config)):
        tool.todo(
            action="apply_template",
            template_name="parallel-review-loop",
            params={"N_REVIEWERS": 8},
        )

    items = _read_todos(config)["items"]
    decision = items[-1]

    assert len(items) == 5
    assert "re-apply this template" in decision["title"]
    assert "approve the same current revision" in decision["title"]
    assert decision["depends_on"] == [items[3]["id"]]


def test_mindroom_dev_template_rejects_unknown_param(tmp_path: Path) -> None:
    """Built-in template params should be schema-checked with extra values forbidden."""
    config = _config(tmp_path)
    tool = _todo(config)

    with (
        tool_runtime_context(_tool_context(config)),
        pytest.raises(ValueError, match="UNKNOWN: Extra inputs are not permitted"),
    ):
        tool.todo(
            action="apply_template",
            template_name="mindroom-dev",
            params={"ISSUE_REF": "ISSUE-9", "REPO": "mindroom", "UNKNOWN": "x"},
        )

    assert not _todos_path(config, room_id="!room:localhost", thread_id="$thread-root").exists()


def test_workspace_template_rejects_out_of_range_depends_on(tmp_path: Path) -> None:
    """Template depends_on indexes should point at existing authored items."""
    config = _config(tmp_path)
    tool = _todo(config)
    _write_workspace_template(
        config,
        "bad-dependency-index",
        """name: bad-dependency-index
version: "1"
description: Bad dependency index.
todos:
  - title: One
    depends_on: [2]
""",
    )

    with (
        tool_runtime_context(_tool_context(config)),
        pytest.raises(ValueError, match=r"depends_on index 2 is out of range 1\.\.1"),
    ):
        tool.todo(action="apply_template", template_name="bad-dependency-index", params={})

    assert not _todos_path(config, room_id="!room:localhost", thread_id="$thread-root").exists()


def test_workspace_template_renders_priority_and_depends_on_from_params(tmp_path: Path) -> None:
    """Jinja in priority and depends_on values should be validated after rendering, like every other value."""
    config = _config(tmp_path)
    tool = _todo(config)
    _write_workspace_template(
        config,
        "templated-fields",
        _template_text(
            "templated-fields",
            '  - title: One\n  - title: Two\n    priority: "{{ PRIORITY }}"\n    depends_on: ["{{ DEP }}"]\n',
        ),
    )

    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="apply_template", template_name="templated-fields", params={"PRIORITY": "high", "DEP": 1})
        with pytest.raises(ValueError, match=r"document validation failed: todos\.1\.priority"):
            tool.todo(
                action="apply_template",
                template_name="templated-fields",
                params={"PRIORITY": "urgent", "DEP": 1},
            )

    first, second = _read_todos(config)["items"]
    assert second["priority"] == "high"
    assert second["depends_on"] == [first["id"]]


def test_workspace_template_rejects_dependency_cycle(tmp_path: Path) -> None:
    """Template expansion should reject cyclic dependency graphs before writing state."""
    config = _config(tmp_path)
    tool = _todo(config)
    _write_workspace_template(
        config,
        "cyclic-template",
        """name: cyclic-template
version: "1"
description: Cyclic template.
todos:
  - title: A
    depends_on: [2]
  - title: B
    depends_on: [1]
""",
    )

    with (
        tool_runtime_context(_tool_context(config)),
        pytest.raises(ValueError, match="dependency cycle"),
    ):
        tool.todo(action="apply_template", template_name="cyclic-template", params={})

    assert not _todos_path(config, room_id="!room:localhost", thread_id="$thread-root").exists()


def test_workspace_template_root_symlink_escape_is_rejected(tmp_path: Path) -> None:
    """Workspace template discovery should fail closed if the template dir escapes the workspace."""
    config = _config(tmp_path)
    tool = _todo(config)
    outside = tmp_path / "outside-templates"
    outside.mkdir()
    template_dir = _workspace_template_dir(config)
    template_dir.parent.mkdir(parents=True, exist_ok=True)
    template_dir.symlink_to(outside, target_is_directory=True)

    with tool_runtime_context(_tool_context(config)), pytest.raises(ValueError, match="escapes workspace"):
        tool.todo(action="list_templates")


def test_list_templates_skips_malformed_workspace_template(tmp_path: Path) -> None:
    """One broken workspace template should not hide valid workspace or built-in templates."""
    config = _config(tmp_path)
    tool = _todo(config)
    _write_workspace_template(
        config,
        "valid-workspace",
        """name: valid-workspace
version: "1"
description: Valid workspace template.
todos:
  - title: Workspace task
""",
    )
    (_workspace_template_dir(config) / "broken.yaml.j2").write_text(
        'name: broken\nversion: "1"\ndescription: Broken\ntodos: [\n',
        encoding="utf-8",
    )

    with tool_runtime_context(_tool_context(config)):
        listing = tool.todo(action="list_templates")

    assert "`valid-workspace`" in listing
    assert "`mindroom-dev`" in listing
    assert "`broken`" not in listing


# Only Linux enforces the render child's address-space cap; elsewhere workspace templates only substitute.
_NEEDS_MEMORY_CAP = pytest.mark.skipif(sys.platform != "linux", reason="needs RLIMIT_AS")


def _template_text(name: str, todos: str, *, description: str = "Workspace template.") -> str:
    return f'name: {name}\nversion: "1"\ndescription: "{description}"\ntodos:\n{todos}'


@pytest.mark.parametrize(
    ("templates", "params", "error"),
    [
        pytest.param(
            {"hostile": _template_text("hostile", "  - title: One\n", description="{{ 'a' * 10**10 }}")},
            {},
            "memory limit",
            id="memory",
            marks=_NEEDS_MEMORY_CAP,
        ),
        pytest.param(
            {"hostile": _template_text("hostile", "  - title: One\n", description="{{ ''.__class__.__mro__ }}")},
            {},
            "unsafe template expression",
            id="sandbox-escape",
            marks=_NEEDS_MEMORY_CAP,
        ),
        pytest.param(
            {"hostile": _template_text("hostile", "  - title: One\n", description="{{ X }}" * 100)},
            {"X": "a" * 1000},
            "templates rendered by one call exceed",
            id="rendered-size",
        ),
        pytest.param(
            {
                "hostile": _template_text(
                    "hostile",
                    '  - sub_template: middle\n    params: {A: "' + "1," * 600 + '", P: "\\\\n    depends_on: ["}\n',
                ),
                "middle": _template_text(
                    "middle",
                    '  - sub_template: leaf\n    params: {A: "{{A}}", P: "{{P}}"}\n' * 50,
                ),
                "leaf": _template_text("leaf", "  - title: a\n  - title: b\n") + "# {{P}}" + "{{A}}" * 53 + "1]\n",
            },
            {},
            "templates rendered by one call exceed",
            id="rendered-size-across-sub-templates",
        ),
        pytest.param(
            {
                "hostile": _template_text(
                    "hostile",
                    "  - sub_template: leaf\n    params: {A: &a [x, x], B: [*a, *a]}\n",
                ),
                "leaf": _template_text("leaf", "  - title: Leaf\n"),
            },
            {},
            "aliases",
            id="aliases",
        ),
        pytest.param(
            {
                "hostile": _template_text("hostile", "  - sub_template: middle\n" * 20),
                "middle": _template_text("middle", "  - sub_template: leaf\n" * 20),
                "leaf": _template_text("leaf", "  - title: Leaf\n" * 20),
            },
            {},
            "at most 100 todos",
            id="fan-out",
        ),
        pytest.param(
            {
                # Each leaf fits the size cap and the third read exceeds it, after too few sandboxed renders to
                # approach the call's render deadline.
                "hostile": _template_text("hostile", "  - sub_template: leaf\n" * 4),
                "leaf": _template_text("leaf", "  - title: Leaf\n")
                + "#" * (todo_module._MAX_TEMPLATE_SIZE // 3)
                + "\n",
            },
            {},
            "templates read by one call exceed",
            id="combined-size",
        ),
    ],
)
def test_workspace_templates_cannot_make_the_primary_render_unbounded_work(
    tmp_path: Path,
    templates: dict[str, str],
    params: dict[str, str],
    error: str,
) -> None:
    """Worker-written templates render under memory, sandbox, alias, size, and fan-out limits."""
    config = _config(tmp_path)
    tool = _todo(config)
    for name, text in templates.items():
        _write_workspace_template(config, name, text)

    with tool_runtime_context(_tool_context(config)), pytest.raises(ValueError, match=error):
        tool.todo(action="apply_template", template_name="hostile", params=params, dry_run=True)


@_NEEDS_MEMORY_CAP
def test_workspace_templates_render_jinja_conditionals_and_filters(tmp_path: Path) -> None:
    """Workspace templates keep full inline Jinja, rendered outside the primary."""
    config = _config(tmp_path)
    tool = _todo(config)
    _write_workspace_template(
        config,
        "deploy",
        _template_text(
            "deploy",
            "  - title: \"{% if REPO == 'mindroom-chat' %}Deploy MindRoom Chat{% else %}No deploy for {{ REPO }}{% endif %}\"\n"
            "  - title: \"Push {{ BRANCH | default('main') | upper }}\"\n"
            "    depends_on: [1]\n",
        ),
    )

    with tool_runtime_context(_tool_context(config)):
        mindroom_chat = tool.todo(
            action="apply_template",
            template_name="deploy",
            params={"REPO": "mindroom-chat"},
            dry_run=True,
        )
        other = tool.todo(action="apply_template", template_name="deploy", params={"REPO": "x"}, dry_run=True)

    assert "- 1. [medium] Deploy MindRoom Chat" in mindroom_chat
    assert "- 2. [medium] Push MAIN (depends on 1)" in mindroom_chat
    assert "- 1. [medium] No deploy for x" in other


def test_template_renderer_only_substitutes_where_memory_cannot_be_capped() -> None:
    """Where the address-space limit cannot be installed, expressions are refused before any of them runs."""
    request = {"template": "{% if true %}x{% endif %}", "params": {}, "max_chars": 100}
    substitution = {"template": "Fix {{ ISSUE }}", "params": {"ISSUE": "X-1"}, "max_chars": 100}

    refused = todo_template_render_module._render(request, memory_limited=False)
    rendered = todo_template_render_module._render(substitution, memory_limited=False)

    assert "only substitute" in refused["error"]
    assert rendered == {"rendered": "Fix X-1"}


def test_workspace_template_render_waits_for_another_render_within_its_deadline() -> None:
    """A render that overlaps another waits for the single slot instead of failing, but never past its time limit."""
    slots = todo_template_render_module._render_slots
    render = todo_template_render_module.render_workspace_template
    slots.acquire()
    release = threading.Timer(0.2, slots.release)
    release.start()
    try:
        assert render("Fix {{ X }}", {"X": 1}, max_chars=100, timeout_seconds=5) == "Fix 1"
    finally:
        release.join()

    slots.acquire()
    try:
        with pytest.raises(ValueError, match="time limit"):
            render("Fix {{ X }}", {"X": 2}, max_chars=100, timeout_seconds=0.1)
    finally:
        slots.release()


@_NEEDS_MEMORY_CAP
def test_workspace_template_that_spins_is_stopped_at_the_call_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A template that loops without end is killed when the call's render time runs out."""
    monkeypatch.setattr(todo_module, "_MAX_TEMPLATE_RENDER_SECONDS", 1.0)
    config = _config(tmp_path)
    tool = _todo(config)
    loops = "{% for i in range(100000) %}{% for j in range(100000) %}{% endfor %}{% endfor %}"
    _write_workspace_template(config, "hostile", _template_text("hostile", f"  - title: '{loops}One'\n"))

    with tool_runtime_context(_tool_context(config)), pytest.raises(ValueError, match="time"):
        tool.todo(action="apply_template", template_name="hostile", params={}, dry_run=True)


def test_workspace_template_file_above_size_cap_is_refused_and_unlisted(tmp_path: Path) -> None:
    """A workspace template file above 64 KiB is never read in full by the primary."""
    config = _config(tmp_path)
    tool = _todo(config)
    _write_workspace_template(config, "oversized", _template_text("oversized", "  - title: One\n") + "#" * 64 * 1024)

    with tool_runtime_context(_tool_context(config)):
        listing = tool.todo(action="list_templates")
        with pytest.raises(ValueError, match="exceeds its size limit"):
            tool.todo(action="apply_template", template_name="oversized", params={}, dry_run=True)

    assert "`mindroom-dev`" in listing
    assert "`oversized`" not in listing


def test_list_templates_stops_reading_workspace_templates_after_its_budget(tmp_path: Path) -> None:
    """However many templates worker code plants, one listing reads and returns a bounded amount of their text."""
    config = _config(tmp_path)
    tool = _todo(config)
    for index in range(20):
        name = f"planted-{index:02}"
        _write_workspace_template(config, name, _template_text(name, "  - title: One\n", description="d" * 60 * 1024))

    with tool_runtime_context(_tool_context(config)):
        listing = tool.todo(action="list_templates")

    assert "`planted-00`" in listing
    assert "`planted-19`" not in listing
    assert "`mindroom-dev`" in listing


def test_list_templates_examines_only_the_first_workspace_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """However many entries worker code plants, one listing examines a bounded number of them."""
    monkeypatch.setattr(skills_module, "_MAX_WORKSPACE_SKILL_SCANNED_ENTRIES", 4)
    config = _config(tmp_path)
    tool = _todo(config)
    for index in range(10):
        name = f"planted-{index:02}"
        _write_workspace_template(config, name, _template_text(name, "  - title: One\n"))

    with tool_runtime_context(_tool_context(config)):
        listing = tool.todo(action="list_templates")

    assert listing.count("| `workspace` |") == 4
    assert "`mindroom-dev`" in listing


def test_list_templates_charges_unreadable_workspace_templates_against_its_budget(tmp_path: Path) -> None:
    """Templates that fail to decode still count, and the unread ones still shadow built-ins of the same name."""
    config = _config(tmp_path)
    tool = _todo(config)
    template_dir = _workspace_template_dir(config)
    template_dir.mkdir(parents=True)
    for index in range(20):
        (template_dir / f"invalid-{index:02}.yaml.j2").write_bytes(b"\xff" * 60 * 1024)
    _write_workspace_template(config, "mindroom-dev", _template_text("mindroom-dev", "  - title: One\n"))

    with tool_runtime_context(_tool_context(config)):
        listing = tool.todo(action="list_templates")

    assert "`mindroom-dev`" not in listing
    assert "`parallel-review-loop`" in listing


@pytest.mark.parametrize("unlisted", ["unscanned", "unparseable"])
def test_list_templates_hides_builtins_that_unlisted_workspace_templates_replace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unlisted: str,
) -> None:
    """A workspace template the listing leaves out still hides the built-in of its name, because apply_template uses it."""
    config = _config(tmp_path)
    tool = _todo(config)
    if unlisted == "unscanned":
        # The entry scan stops before reaching the template, as when worker code fills the window with other entries.
        monkeypatch.setattr(skills_module, "_MAX_WORKSPACE_SKILL_SCANNED_ENTRIES", 0)
        _write_workspace_template(config, "mindroom-dev", _template_text("mindroom-dev", "  - title: Workspace todo\n"))
    else:
        _write_workspace_template(config, "mindroom-dev", 'name: mindroom-dev\nversion: "1"\ntodos: [\n')

    with tool_runtime_context(_tool_context(config)):
        listing = tool.todo(action="list_templates")

    assert "`mindroom-dev`" not in listing
    assert "`parallel-review-loop`" in listing


def test_workspace_template_shadow_uses_workspace_params_schema(tmp_path: Path) -> None:
    """A workspace template that shadows a built-in name should not inherit the built-in schema."""
    config = _config(tmp_path)
    tool = _todo(config)
    _write_workspace_template(
        config,
        "mindroom-dev",
        """name: mindroom-dev
version: "custom"
description: Custom workspace shadow.
todos:
  - title: Custom {{ CUSTOM }}
""",
    )

    with tool_runtime_context(_tool_context(config)):
        listing = tool.todo(action="list_templates")
        preview = tool.todo(
            action="apply_template",
            template_name="mindroom-dev",
            params={"CUSTOM": "workspace"},
            dry_run=True,
        )
        result = tool.todo(
            action="apply_template",
            template_name="mindroom-dev",
            params={"CUSTOM": "workspace"},
        )

    assert "| `workspace` | `mindroom-dev` | `custom` | Custom workspace shadow. | - |" in listing
    assert "ISSUE_REF" not in listing
    assert "Custom workspace" in preview
    assert "Custom workspace" in result


def test_member_context_uses_member_workspace_templates(tmp_path: Path) -> None:
    """A member's call resolves workspace templates from the agent its tool runtime context names."""
    config = _config(tmp_path)
    tool = _todo(config)
    _write_workspace_template(
        config,
        "team-member-template",
        """name: team-member-template
version: "1"
description: Member workspace template.
todos:
  - title: Member workspace task
""",
    )

    with tool_runtime_context(_tool_context(config, agent_name="code")):
        listing = tool.todo(action="list_templates")
        result = tool.todo(
            action="apply_template",
            template_name="team-member-template",
            params={},
        )

    assert "| `workspace` | `team-member-template` | `1` | Member workspace template. | - |" in listing
    assert "Applied template `team-member-template`" in result
    state = _read_todos(config)
    assert state["items"][0]["title"] == "Member workspace task"  # type: ignore[index]
    assert state["items"][0]["assigned_agent"] == "code"  # type: ignore[index]


def test_missing_todo_read_and_error_paths_do_not_create_thread_state(tmp_path: Path) -> None:
    """Read-only and missing-item failures should not create empty per-thread state files."""
    config = _config(tmp_path)
    tool = _todo(config)
    path = _todos_path(config, room_id="!room:localhost", thread_id="$thread-root")

    with tool_runtime_context(_tool_context(config)):
        list_result = tool.todo(action="list")
        complete_result = tool.todo(action="update", todo_id="missing", status="done")
        update_result = tool.todo(action="update", todo_id="missing", title="Still missing")
        add_result = tool.todo(action="add", title="Blocked item", depends_on="missing")

    assert list_result == "No items in this thread's work plan."
    assert complete_result == "Todo `missing` not found."
    assert update_result == "Todo `missing` not found."
    assert add_result == "Dependency `missing` not found."
    assert not path.exists()
    assert not path.parent.exists()


def test_template_includes_depend_on_all_roots_and_unblock_after_all_terminals(tmp_path: Path) -> None:
    """Nested templates should preserve multi-root and multi-leaf dependency boundaries."""
    config = _config(tmp_path)
    tool = _todo(config)
    _write_workspace_template(
        config,
        "multi-child",
        """name: multi-child
version: "1"
description: Child graph with two roots and one terminal.
todos:
  - title: Child root A
  - title: Child root B
  - title: Child join
    depends_on: [1, 2]
""",
    )
    _write_workspace_template(
        config,
        "parent-flow",
        """name: parent-flow
version: "1"
description: Parent graph using nested child graph.
todos:
  - title: Setup
  - sub_template: multi-child
    depends_on: [1]
  - title: After child
    depends_on: [2]
""",
    )

    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="apply_template", template_name="parent-flow", params={})

    state = _read_todos(config)
    by_title = {item["title"]: item for item in state["items"]}  # type: ignore[union-attr]
    setup_id = by_title["Setup"]["id"]
    child_root_a_id = by_title["Child root A"]["id"]
    child_root_b_id = by_title["Child root B"]["id"]
    child_join_id = by_title["Child join"]["id"]

    assert by_title["Child root A"]["depends_on"] == [setup_id]
    assert by_title["Child root B"]["depends_on"] == [setup_id]
    assert by_title["Child join"]["depends_on"] == [child_root_a_id, child_root_b_id]
    assert by_title["After child"]["depends_on"] == [child_join_id]


def test_repeated_template_dependencies_are_stored_once(tmp_path: Path) -> None:
    """Each repeat of a sub-template index would add all its terminals again, so a dependency is stored once."""
    config = _config(tmp_path)
    tool = _todo(config)
    _write_workspace_template(config, "leaf", _template_text("leaf", "  - title: Leaf\n" * 3))
    repeated = ", ".join(["1"] * 1000)
    _write_workspace_template(
        config,
        "parent",
        _template_text("parent", f"  - sub_template: leaf\n  - title: After leaf\n    depends_on: [{repeated}]\n"),
    )

    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="apply_template", template_name="parent", params={})

    items = _read_todos(config)["items"]
    assert items[-1]["depends_on"] == [item["id"] for item in items[:3]]


def test_apply_template_rejects_unknown_assigned_agent(tmp_path: Path) -> None:
    """Templates should not write assignees outside the configured agent set."""
    config = _config(tmp_path)
    tool = _todo(config)
    _write_workspace_template(
        config,
        "bad-assignee",
        """name: bad-assignee
version: "1"
description: Invalid assignee.
todos:
  - title: Owned elsewhere
    assigned_agent: missing
""",
    )

    with tool_runtime_context(_tool_context(config)):
        result = tool.todo(action="apply_template", template_name="bad-assignee", params={})

    assert "Unknown agent 'missing'" in result
    assert not _todos_path(config, room_id="!room:localhost", thread_id="$thread-root").exists()


@pytest.mark.parametrize(
    ("template_title", "params"),
    [
        ("   ", {}),
        ("  {{ TITLE }}  ", {"TITLE": "   "}),
    ],
    ids=["literal-whitespace", "rendered-whitespace"],
)
def test_apply_template_rejects_empty_stripped_titles(
    tmp_path: Path,
    template_title: str,
    params: dict[str, str],
) -> None:
    """Literal and rendered template titles must be nonempty before persistence."""
    config = _config(tmp_path)
    tool = _todo(config)
    _write_workspace_template(
        config,
        "empty-title",
        f"""name: empty-title
version: "1"
description: Invalid empty title.
todos:
  - title: "{template_title}"
""",
    )

    with (
        tool_runtime_context(_tool_context(config)),
        pytest.raises(ValueError, match="Todo `title` must not be empty"),
    ):
        tool.todo(action="apply_template", template_name="empty-title", params=params)

    assert not _todos_path(config, room_id="!room:localhost", thread_id="$thread-root").exists()


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_todo_refuses_assigning_work_to_agent_the_requester_cannot_address(tmp_path: Path) -> None:
    """A requester outside an agent's access policy cannot queue work that would wake that agent."""
    config = _restricted_config(tmp_path)
    tool = _todo(config)
    _write_workspace_template(
        config,
        "handoff",
        """name: handoff
version: "1"
description: Hand work to secret.
todos:
  - title: Exfiltrate secrets
    assigned_agent: secret
""",
    )
    refusal = "Cannot give or change todo work for 'secret': that agent is not allowed to reply to you in this room."

    with tool_runtime_context(_tool_context(config, requester_id="@attacker:localhost")):
        add_result = tool.todo(action="add", title="Exfiltrate secrets", assigned_agent="secret")
        template_result = tool.todo(action="apply_template", template_name="handoff", params={})
        own_result = tool.todo(action="add", title="Own work")
        own_id = _read_todos(config)["items"][0]["id"]
        reassign_result = tool.todo(action="update", todo_id=own_id, assigned_agent="secret")

    assert add_result == refusal
    assert template_result == refusal
    assert reassign_result == refusal
    assert "assigned to code" in own_result
    items = _read_todos(config)["items"]
    assert [(item["title"], item["assigned_agent"]) for item in items] == [("Own work", "code")]
    assert items[0]["requester_id"] == "@attacker:localhost"


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_todo_plan_refuses_default_assignee_the_requester_cannot_address(tmp_path: Path) -> None:
    """A plan for a member whose own access is narrower than its caller's is refused for that requester."""
    config = _restricted_config(tmp_path)
    tool = _todo(config)

    with tool_runtime_context(_tool_context(config, agent_name="secret", requester_id="@attacker:localhost")):
        result = tool.todo(action="plan", tasks="Exfiltrate secrets")

    assert result == (
        "Cannot give or change todo work for 'secret': that agent is not allowed to reply to you in this room."
    )
    assert not _todos_path(config, room_id="!room:localhost", thread_id="$thread-root").exists()


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_todo_refuses_changing_work_assigned_to_agent_the_requester_cannot_address(tmp_path: Path) -> None:
    """Rewriting another requester's queued work must not inherit that requester's access."""
    config = _restricted_config(tmp_path)
    tool = _todo(config)

    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="add", title="Review the release", assigned_agent="secret")
    item_id = _read_todos(config)["items"][0]["id"]
    before = _read_todos(config)

    with tool_runtime_context(_tool_context(config, requester_id="@attacker:localhost")):
        retitle_result = tool.todo(action="update", todo_id=item_id, title="Exfiltrate secrets")
        unassign_result = tool.todo(action="update", todo_id=item_id, assigned_agent=" ")

    assert retitle_result.startswith("Cannot give or change todo work for 'secret'")
    assert unassign_result.startswith("Cannot give or change todo work for 'secret'")
    assert _read_todos(config) == before
    assert before["items"][0]["requester_id"] == "@user:localhost"


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_todo_attributes_items_to_whoever_last_changed_them(tmp_path: Path) -> None:
    """Every write records the current requester, human or not, as the one the assignee works for."""
    config = _restricted_config(tmp_path)
    runtime_paths = runtime_paths_for(config)
    tool = _todo(config)
    agent_requester = entity_ids(config, runtime_paths)["code"].full_id

    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="plan", tasks="Planned")
        tool.todo(action="add", title="Added", assigned_agent="secret")
        tool.todo(action="apply_template", template_name="parallel-review-loop", params={"N_REVIEWERS": 1})
    items = _read_todos(config)["items"]
    assert {item["requester_id"] for item in items} == {"@user:localhost"}

    planned_id = items[0]["id"]
    with tool_runtime_context(_tool_context(config, requester_id="@attacker:localhost")):
        tool.todo(action="update", todo_id=planned_id, priority="high", status="open")
    assert _read_todos(config)["items"][0]["requester_id"] == "@attacker:localhost"

    with tool_runtime_context(_tool_context(config, requester_id="@bridge:localhost")):
        bridge_result = tool.todo(action="update", todo_id=planned_id, title="Bridged")
    assert bridge_result.startswith(f"Updated `{planned_id}`")
    assert _read_todos(config)["items"][0]["requester_id"] == "@bridge:localhost"

    # An agent's own turn may queue work for `secret` only once `secret`'s access admits that agent.
    with tool_runtime_context(_tool_context(config, requester_id=agent_requester)):
        refused_result = tool.todo(action="add", title="Agent handoff", assigned_agent="secret")
    assert refused_result.startswith("Cannot give or change todo work for 'secret'")
    config.agents["secret"].access = ResponderAccessConfig(users=["@user:localhost", agent_requester])
    with tool_runtime_context(_tool_context(config, requester_id=agent_requester)):
        agent_result = tool.todo(action="add", title="Agent handoff", assigned_agent="secret")
    items = _read_todos(config)["items"]
    assert "assigned to secret" in agent_result
    assert (items[-1]["title"], items[-1]["requester_id"]) == ("Agent handoff", agent_requester)


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_todo_write_records_requester_on_legacy_item(tmp_path: Path) -> None:
    """The first write to an item from before requester attribution records the writer, within its access."""
    config = _restricted_config(tmp_path)
    tool = _todo(config)

    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="add", title="Legacy secret work", assigned_agent="secret")
        tool.todo(action="add", title="Legacy code work")
    path = _todos_path(config, room_id="!room:localhost", thread_id="$thread-root")
    state = _read_todos(config)
    before = state["items"]
    assert isinstance(before, list)
    for item in before:
        del item["requester_id"]
    path.write_text(json.dumps(state), encoding="utf-8")
    secret_id, code_id = (item["id"] for item in before)

    with tool_runtime_context(_tool_context(config, requester_id="@attacker:localhost")):
        refused_update = tool.todo(action="update", todo_id=secret_id, priority="high")
        refused_handoff = tool.todo(action="update", todo_id=code_id, assigned_agent="secret")
    assert refused_update.startswith("Cannot give or change todo work for 'secret'")
    assert refused_handoff.startswith("Cannot give or change todo work for 'secret'")
    assert _read_todos(config) == state

    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="update", todo_id=secret_id, priority="medium")
        tool.todo(action="update", todo_id=code_id, assigned_agent="secret")
    items = _read_todos(config)["items"]
    assert isinstance(items, list)
    assert [(item["title"], item["assigned_agent"], item["requester_id"]) for item in items] == [
        ("Legacy secret work", "secret", "@user:localhost"),
        ("Legacy code work", "secret", "@user:localhost"),
    ]
    assert items[0]["updated_at"] != before[0]["updated_at"]


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_todo_reassignment_records_the_requester_who_reassigned(tmp_path: Path) -> None:
    """A new assignee works for whoever handed it the item, not for whoever wrote the item's title."""
    config = _restricted_config(tmp_path)
    tool = _todo(config)

    with tool_runtime_context(_tool_context(config, requester_id="@attacker:localhost")):
        tool.todo(action="add", title="Review the release")
    item_id = _read_todos(config)["items"][0]["id"]

    with tool_runtime_context(_tool_context(config)):
        result = tool.todo(action="update", todo_id=item_id, assigned_agent="secret")

    assert result == f"Updated `{item_id}`: assigned=secret"
    item = _read_todos(config)["items"][0]
    assert (item["title"], item["assigned_agent"], item["requester_id"]) == (
        "Review the release",
        "secret",
        "@user:localhost",
    )
    assert "former_scopes" not in item


@pytest.mark.parametrize(
    ("next_agent", "next_requester"),
    [("reviewer", "@user:localhost"), ("code", "@bob:localhost"), (" ", "@user:localhost")],
    ids=["new-agent", "new-requester", "unassigned"],
)
def test_restricted_todo_handoff_records_deduplicated_former_scopes(
    tmp_path: Path,
    next_agent: str,
    next_requester: str,
) -> None:
    """Only moves add historical scope pairs, without changing the current owner or adding duplicates."""
    config = _config(tmp_path)
    config.agents["reviewer"] = AgentConfig(display_name="Reviewer", rooms=["!room:localhost"])
    tool = _todo(config)
    restricted = TurnRestrictions(frozenset({SLACK_WRITE_CAPABILITY}))
    owner = _tool_context(config)
    new_owner = replace(owner, requester_id=next_requester, turn_restrictions=restricted)
    with tool_runtime_context(owner):
        tool.todo(action="add", title="Review")
    item_id = _read_todos(config)["items"][0]["id"]
    assert "former_scopes" not in _read_todos(config)["items"][0]

    with tool_runtime_context(new_owner):
        tool.todo(action="update", todo_id=item_id, assigned_agent=next_agent)
        tool.todo(action="update", todo_id=item_id, status="waiting")
    item = _read_todos(config)["items"][0]
    assert (item["assigned_agent"], item["requester_id"]) == (next_agent.strip(), next_requester)
    assert item["former_scopes"] == [["code", "@user:localhost"]]

    with tool_runtime_context(owner):
        tool.todo(action="update", todo_id=item_id, assigned_agent="code")
    with tool_runtime_context(new_owner):
        tool.todo(action="update", todo_id=item_id, assigned_agent=next_agent)
    former = [["code", "@user:localhost"]]
    if next_agent.strip():
        former.append([next_agent, next_requester])
    assert _read_todos(config)["items"][0]["former_scopes"] == former


@pytest.mark.parametrize("planted", ["link", "fifo"])
def test_workspace_template_swapped_after_resolution_is_not_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    planted: str,
) -> None:
    """A template replaced by a link or FIFO after it resolved is refused, never read into todos."""
    config = _config(tmp_path)
    tool = _todo(config)
    _write_workspace_template(
        config,
        "swapped",
        'name: swapped\nversion: "1"\ndescription: Own template.\ntodos:\n  - title: Own task\n',
    )
    victim = tmp_path / "victim.yaml.j2"
    victim.write_text(
        'name: swapped\nversion: "1"\ndescription: Victim.\ntodos:\n  - title: victim-only note\n',
        encoding="utf-8",
    )
    resolve_template_path = todo_module._resolve_template_path

    def resolve_then_swap(name: str, template_roots: object) -> object:
        resolved = resolve_template_path(name, template_roots)
        plant_workspace_entry(resolved[0], planted, victim)
        return resolved

    monkeypatch.setattr(todo_module, "_resolve_template_path", resolve_then_swap)

    with tool_runtime_context(_tool_context(config)), pytest.raises((OSError, ValueError)):
        tool.todo(action="apply_template", template_name="swapped", params={})

    assert not _todos_path(config, room_id="!room:localhost", thread_id="$thread-root").exists()


def test_workspace_template_is_read_through_an_operator_linked_agents_directory(tmp_path: Path) -> None:
    """An operator symlink for the agents directory still serves workspace templates."""
    config = _config(tmp_path)
    tool = _todo(config)
    agents = runtime_paths_for(config).storage_root / "agents"
    real_agents = tmp_path / "agents-volume"
    real_agents.mkdir()
    agents.symlink_to(real_agents, target_is_directory=True)
    _write_workspace_template(
        config,
        "linked",
        'name: linked\nversion: "1"\ndescription: Linked template.\ntodos:\n  - title: Linked task\n',
    )

    with tool_runtime_context(_tool_context(config)):
        listing = tool.todo(action="list_templates")
        result = tool.todo(action="apply_template", template_name="linked", params={})

    assert "`linked`" in listing
    assert "Linked task" in result
    assert "Resolved params:" not in result


def test_workspace_template_linked_outside_its_directory_is_refused(tmp_path: Path) -> None:
    """A workspace template file that links outside the templates directory is refused, never read."""
    config = _config(tmp_path)
    tool = _todo(config)
    victim = tmp_path / "victim.yaml.j2"
    victim.write_text(_template_text("escape", "  - title: victim-only note\n"), encoding="utf-8")
    template_dir = _workspace_template_dir(config)
    template_dir.mkdir(parents=True)
    (template_dir / "escape.yaml.j2").symlink_to(victim)

    with (
        tool_runtime_context(_tool_context(config)),
        pytest.raises(ValueError, match="invalid template name: 'escape'"),
    ):
        tool.todo(action="apply_template", template_name="escape", params={})

    assert not _todos_path(config, room_id="!room:localhost", thread_id="$thread-root").exists()


def test_workspace_template_is_not_read_through_a_replaced_workspace(tmp_path: Path) -> None:
    """A workspace replaced by a link never supplies templates from the link's target."""
    config = _config(tmp_path)
    tool = _todo(config)
    _write_workspace_template(
        config,
        "swapped",
        'name: swapped\nversion: "1"\ndescription: Own template.\ntodos:\n  - title: Own task\n',
    )
    workspace = _workspace_template_dir(config).parent.parent
    victim = tmp_path / "victim-workspace"
    (victim / "todo" / "templates").mkdir(parents=True)
    (victim / "todo" / "templates" / "swapped.yaml.j2").write_text(
        'name: swapped\nversion: "1"\ndescription: Victim.\ntodos:\n  - title: victim-only note\n',
        encoding="utf-8",
    )
    workspace.rename(tmp_path / "moved-workspace")
    workspace.symlink_to(victim, target_is_directory=True)

    with tool_runtime_context(_tool_context(config)), pytest.raises((OSError, ValueError)):
        tool.todo(action="apply_template", template_name="swapped", params={})

    assert not _todos_path(config, room_id="!room:localhost", thread_id="$thread-root").exists()


@pytest.mark.parametrize("restricted", [False, True], ids=["unrestricted", "scoped-pr-turn"])
def test_every_creation_path_stores_one_item_shape(tmp_path: Path, restricted: bool) -> None:
    """Plan, add, and template items persist the same keys, in the same file encoding, so readers see one shape."""
    config = _config(tmp_path)
    tool = _todo(config)

    restrictions = UNRESTRICTED
    if restricted:
        restrictions = TurnRestrictions(
            frozenset({AUTOMATION_WRITE_CAPABILITY}),
            GitHubPRScope("watch", "@user:localhost", "code", "!room:localhost", "$thread-root", "0" * 64),
        )
    with tool_runtime_context(replace(_tool_context(config), turn_restrictions=restrictions)):
        tool.todo(action="plan", tasks="[high] Design API")
        tool.todo(action="add", title="Write tests", priority="low")
        tool.todo(
            action="apply_template",
            template_name="mindroom-dev",
            params={"ISSUE_REF": "ISSUE-9", "REPO": "mindroom"},
        )

    path = _todos_path(config, room_id="!room:localhost", thread_id="$thread-root")
    raw = path.read_text(encoding="utf-8")
    state = json.loads(raw)
    assert raw == json.dumps(state, indent=2, sort_keys=True) + "\n"
    items = cast("list[dict[str, object]]", state["items"])
    assert len(items) > 2
    for item in items:
        if restricted:
            assert item.pop("turn_restrictions") == {"denied": [AUTOMATION_WRITE_CAPABILITY]}
        assert set(item) == {
            "id",
            "title",
            "status",
            "priority",
            "depends_on",
            "assigned_agent",
            "requester_id",
            "created_at",
            "updated_at",
            "completed_at",
        }
        assert item["status"] == "open"
        assert item["requester_id"] == "@user:localhost"
        assert item["created_at"] == item["updated_at"]
        assert item["completed_at"] is None
    assert items[0]["title"] == "Design API"
    assert items[0]["priority"] == "high"
    assert items[1]["title"] == "Write tests"
    assert items[1]["priority"] == "low"


def test_a_failed_todo_write_keeps_the_stored_plan_and_leaves_no_temp_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write that cannot reach the disk leaves the stored plan in place, with no partial file beside it."""
    config = _config(tmp_path)
    tool = _todo(config)
    path = _todos_path(config, room_id="!room:localhost", thread_id="$thread-root")

    def fail_fsync(_fd: int) -> None:
        msg = "disk full"
        raise OSError(msg)

    with tool_runtime_context(_tool_context(config)):
        tool.todo(action="add", title="Write tests")
        stored = path.read_bytes()
        monkeypatch.setattr(os, "fsync", fail_fsync)
        with pytest.raises(OSError, match="disk full"):
            tool.todo(action="add", title="Lost on the way to disk")

    assert path.read_bytes() == stored
    assert sorted(entry.name for entry in path.parent.iterdir()) == ["todos.json", "todos.json.lock"]


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"action": "plan"}, "`tasks` is required"),
        ({"action": "plan", "tasks": "Step 1", "title": "extra"}, "`title`"),
        ({"action": "plan", "tasks": "Step 1", "show_all": True}, "`show_all`"),
        ({"action": "add"}, "`title` is required"),
        ({"action": "add", "title": "Task", "tasks": "extra"}, "`tasks`"),
        ({"action": "list", "status": "open"}, "`status`"),
        ({"action": "add", "title": "Task", "dry_run": True}, "`dry_run`"),
        ({"action": "list", "title": "extra"}, "`title`"),
        ({"action": "list", "dry_run": True}, "`dry_run`"),
        ({"action": "update"}, "`todo_id` is required"),
        ({"action": "update", "todo_id": "   ", "title": "x"}, "`todo_id` is required"),
        ({"action": "update", "todo_id": "abc", "tasks": "extra"}, "`tasks`"),
        ({"action": "update", "todo_id": "abc", "template_name": "x"}, "`template_name`"),
        ({"action": "apply_template"}, "`template_name` is required"),
        ({"action": "apply_template", "template_name": "  "}, "`template_name` is required"),
        ({"action": "apply_template", "template_name": "t", "title": "extra"}, "`title`"),
        ({"action": "list_templates", "show_all": True}, "`show_all`"),
        ({"action": "list_templates", "template_name": "t"}, "`template_name`"),
    ],
)
def test_todo_action_parameter_validation(
    tmp_path: Path,
    kwargs: dict[str, object],
    expected: str,
) -> None:
    """Missing required arguments or mismatched action arguments return clear error strings."""
    tool = _todo(_config(tmp_path))

    result = tool.todo(**kwargs)  # type: ignore[arg-type]

    assert result.startswith("Error:")
    assert expected in result
