"""Built-in per-thread todo tools for MindRoom agents."""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from mindroom import yaml_io
from mindroom.authorization import is_sender_allowed_for_responder
from mindroom.custom_tools.todo_state import (
    PRIORITY_ORDER,
    TERMINAL_STATUSES,
    VALID_STATUSES,
    NoWriteResult,
    is_actionable,
    is_blocked,
    locked_update_json,
    no_write,
    read_json,
    read_todo_former_scopes,
    read_todo_turn_restrictions,
    state_root,
    todo_item,
    todo_turn_restrictions_fields,
    todos_path,
)
from mindroom.custom_tools.todo_template_render import render_trusted_template, render_workspace_template
from mindroom.logging_config import get_logger
from mindroom.path_confinement import (
    open_directory_within_root,
    read_regular_file_within_root,
    resolve_path_within_root,
)
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.runtime_context import get_tool_runtime_context
from mindroom.tool_system.skills import workspace_entry_names
from mindroom.turn_restrictions import TurnRestrictions

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.tool_system.runtime_context import ToolRuntimeContext


logger = get_logger(__name__)

_PRIORITY_EMOJI: dict[str, str] = {
    "critical": "red",
    "high": "orange",
    "medium": "yellow",
    "low": "green",
}
_TEMPLATE_RECURSION_LIMIT = 3
# Workspace templates are worker-written, so one apply_template call must stay small however they nest.
_MAX_TEMPLATE_SIZE = 64 * 1024
_MAX_TEMPLATE_TODOS = 100
_MAX_TEMPLATE_RENDER_SECONDS = 5.0
# One list_templates call stops reading workspace templates after this many bytes, however many worker code planted.
_MAX_TEMPLATE_LISTING_BYTES = 1024 * 1024
_WORKSPACE_TEMPLATE_RELATIVE_DIR = Path("todo/templates")


class MindroomDevParams(BaseModel):
    """Parameters for the built-in MindRoom development todo template."""

    model_config = ConfigDict(extra="forbid")

    ISSUE_REF: str
    REPO: Literal["mindroom", "mindroom-chat", "nixos", "tuwunel"]
    BRANCH: str = ""
    N_REVIEWERS: int = Field(default=8, ge=1)
    IMPLEMENTER_AGENT: str = ""
    IS_PR: bool = True
    BASE: Literal["origin/main", "main"] = "origin/main"

    @model_validator(mode="after")
    def apply_derived_defaults(self) -> MindroomDevParams:
        """Fill fields that depend on other parameters."""
        if self.BRANCH == "":
            self.BRANCH = self.ISSUE_REF.lower()
        if "BASE" not in self.model_fields_set:
            self.BASE = "origin/main" if self.IS_PR else "main"
        return self


class ParallelReviewLoopParams(BaseModel):
    """Parameters for the built-in parallel review loop todo template."""

    model_config = ConfigDict(extra="forbid")

    N_REVIEWERS: int = Field(default=8, ge=1)


class TemplateTodo(BaseModel):
    """One template todo entry or a nested sub-template reference."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    sub_template: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    priority: Literal["low", "medium", "high", "critical"] = "medium"
    # A set, so a repeated index cannot multiply the edges a sub-template's terminals add.
    depends_on: set[int] = Field(default_factory=set)
    assigned_agent: str | None = None

    @model_validator(mode="after")
    def exactly_one_of_title_or_sub_template(self) -> TemplateTodo:
        """Require each entry to be either a todo or a sub-template include."""
        if (self.title is None) == (self.sub_template is None):
            msg = "Each todo must have exactly one of `title` or `sub_template`"
            raise ValueError(msg)
        if self.title is not None:
            self.title = self.title.strip()
            if not self.title:
                msg = "Todo `title` must not be empty"
                raise ValueError(msg)
            invalid_fields = self.model_fields_set - {"title", "priority", "depends_on", "assigned_agent"}
            if invalid_fields:
                invalid = ", ".join(f"`{field}`" for field in sorted(invalid_fields))
                msg = f"Todo with `title` cannot use {invalid}"
                raise ValueError(msg)
        else:
            invalid_fields = self.model_fields_set - {"sub_template", "params", "depends_on"}
            if invalid_fields:
                invalid = ", ".join(f"`{field}`" for field in sorted(invalid_fields))
                msg = f"Todo with `sub_template` cannot use {invalid}"
                raise ValueError(msg)
        return self


class TemplateDocument(BaseModel):
    """Validated todo template document."""

    model_config = ConfigDict(extra="forbid")

    name: str
    version: str
    description: str
    todos: list[TemplateTodo] = Field(min_length=1)


_PARAMS_SCHEMAS: dict[str, type[BaseModel]] = {
    "mindroom-dev": MindroomDevParams,
    "parallel-review-loop": ParallelReviewLoopParams,
}


@dataclass(frozen=True, slots=True)
class _TemplateRoot:
    """One visible source of todo templates; workspace templates are read by a capped no-follow walk."""

    path: Path
    source: str
    workspace_root: Path | None = None

    def template_paths(self, templates_dir: Path) -> list[Path]:
        """Return this root's template files by name; a workspace scan examines only its first entries."""
        if self.workspace_root is None:
            return sorted(templates_dir.glob("*.yaml.j2"))
        relative = templates_dir.relative_to(self.workspace_root.resolve())
        with open_directory_within_root(self.workspace_root, relative) as directory_fd:
            listing = workspace_entry_names(directory_fd, directories=False)
        if not listing.complete:
            logger.warning("Listing only the first workspace todo template entries", path=str(templates_dir))
        return [templates_dir / name for name in listing.names if name.endswith(".yaml.j2")]

    def read_bytes(self, path: Path) -> bytes:
        """Return one template's bytes from this root."""
        if self.workspace_root is None:
            return path.read_bytes()
        # Template paths are canonical; open them below the workspace as spelled so a replaced workspace is refused.
        relative = path.relative_to(self.workspace_root.resolve())
        return read_regular_file_within_root(self.workspace_root, relative, max_bytes=_MAX_TEMPLATE_SIZE)


@dataclass(slots=True)
class _TemplateBudget:
    """Template text one `apply_template` call may still read and render, shared by every sub-template it expands."""

    remaining_read_bytes: int = _MAX_TEMPLATE_SIZE
    remaining_rendered_chars: int = _MAX_TEMPLATE_SIZE
    render_deadline: float = field(default_factory=lambda: time.monotonic() + _MAX_TEMPLATE_RENDER_SECONDS)

    def charge_read(self, path: Path, text: str) -> None:
        self.remaining_read_bytes -= len(text.encode("utf-8"))
        if self.remaining_read_bytes < 0:
            raise _template_value_error(path, f"templates read by one call exceed {_MAX_TEMPLATE_SIZE} bytes")

    def charge_rendered(self, path: Path, chunk: str) -> None:
        self.remaining_rendered_chars -= len(chunk)
        if self.remaining_rendered_chars < 0:
            raise _template_value_error(path, f"templates rendered by one call exceed {_MAX_TEMPLATE_SIZE} characters")

    def remaining_render_seconds(self, path: Path) -> float:
        remaining = self.render_deadline - time.monotonic()
        if remaining <= 0:
            raise _template_value_error(
                path,
                f"templates rendered by one call exceed {_MAX_TEMPLATE_RENDER_SECONDS:g} seconds",
            )
        return remaining


@dataclass(frozen=True, slots=True)
class _ExpandedTemplateIndex:
    """Expanded roots and terminal leaves for one authored template item."""

    roots: tuple[int, ...]
    terminals: tuple[int, ...]


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _short_id(existing_ids: set[str]) -> str:
    """Return a new ID outside ``existing_ids`` and add it there."""
    while True:
        candidate = uuid.uuid4().hex[:8]
        if candidate not in existing_ids:
            existing_ids.add(candidate)
            return candidate


def _ensure_thread_state(data: dict[str, Any], room_id: str, thread_id: str) -> None:
    if "items" not in data:
        now = _now_iso()
        data["room_id"] = room_id
        data["thread_id"] = thread_id
        data["created_at"] = now
        data["updated_at"] = now
        data["items"] = []


def _dependency_ids(depends_on: str) -> list[str]:
    return [dep.strip() for dep in depends_on.split(",") if dep.strip()]


def _would_create_cycle(items_by_id: dict[str, dict[str, Any]], item_id: str, new_dep_id: str) -> bool:
    stack = [new_dep_id]
    seen: set[str] = set()
    while stack:
        current = stack.pop()
        if current == item_id:
            return True
        if current in seen:
            continue
        seen.add(current)
        current_item = items_by_id.get(current)
        if current_item is not None:
            stack.extend(current_item.get("depends_on", []))
    return False


def _terminal_transition_message(
    items: list[dict[str, Any]],
    completed_id: str,
    restrictions: TurnRestrictions,
) -> str:
    """Propagate denials to direct dependents and report the ones now actionable."""
    items_by_id = {item["id"]: item for item in items}
    unblocked: list[str] = []
    for item in items:
        if completed_id not in item.get("depends_on", []):
            continue
        # Inherit denials even if still blocked, without changing who requested the dependent.
        if restrictions.is_restricted:
            combined = TurnRestrictions.combine((read_todo_turn_restrictions(item), restrictions))
            item.update(todo_turn_restrictions_fields(combined))
        if is_actionable(item, items_by_id):
            unblocked.append(f"`{item['id']}` {item['title']}")
    return "\nNow unblocked: " + ", ".join(unblocked) if unblocked else ""


def _apply_todo_fields(
    item: dict[str, Any],
    fields: Mapping[str, Any],
    requester_id: str,
    restrictions: TurnRestrictions,
    now: str,
) -> None:
    """Update the item while retaining its previous scope when the change carries denials."""
    old_agent, old_requester = item.get("assigned_agent", ""), item.get("requester_id")
    old_scope = (old_agent, old_requester)
    if (
        restrictions.is_restricted
        and old_agent
        and old_requester
        and old_scope != (fields.get("assigned_agent", old_agent), requester_id)
    ):
        former_scopes = read_todo_former_scopes(item)
        if old_scope not in former_scopes:
            item["former_scopes"] = [list(scope) for scope in (*former_scopes, old_scope)]
    # The assignee works on the item as whoever last changed it.
    item.update(fields, requester_id=requester_id, updated_at=now)
    item.update(todo_turn_restrictions_fields(restrictions))


def _templates_dir() -> Path:
    return Path(__file__).with_name("todo_templates")


def _validate_template_name(name: str) -> None:
    if not name or "/" in name or "\\" in name or ".." in name or Path(name).is_absolute():
        msg = f"invalid template name: '{name}'"
        raise ValueError(msg)


def _current_agent_workspace_root() -> Path | None:
    ctx = get_tool_runtime_context()
    if ctx is None or ctx.agent_name not in ctx.config.agents:
        return None
    return ctx.agent_workspace_root(create=True)


def _visible_template_roots() -> tuple[_TemplateRoot, ...]:
    roots: list[_TemplateRoot] = []
    workspace_root = _current_agent_workspace_root()
    if workspace_root is not None:
        try:
            workspace_template_root = resolve_path_within_root(
                workspace_root,
                _WORKSPACE_TEMPLATE_RELATIVE_DIR,
                symlinks="internal",
            )
        except ValueError:
            msg = "Workspace todo template directory escapes workspace"
            raise ValueError(msg) from None
        roots.append(
            _TemplateRoot(path=workspace_template_root, source="workspace", workspace_root=workspace_root),
        )
    roots.append(_TemplateRoot(path=_templates_dir(), source="builtin"))
    return tuple(roots)


def _resolve_template_path(name: str, template_roots: Sequence[_TemplateRoot]) -> tuple[Path, _TemplateRoot]:
    _validate_template_name(name)
    for template_root in template_roots:
        try:
            path = resolve_path_within_root(template_root.path, f"{name}.yaml.j2", symlinks="internal")
        except ValueError:
            msg = f"invalid template name: '{name}'"
            raise ValueError(msg) from None
        if path.is_file():
            return path, template_root
    msg = f"Unknown template: '{name}'"
    raise ValueError(msg)


def _builtin_applies(name: str, template_roots: Sequence[_TemplateRoot]) -> bool:
    """Return whether apply_template would use the built-in template of this name."""
    try:
        return _resolve_template_path(name, template_roots)[1].source == "builtin"
    except ValueError:
        return False


def _template_value_error(path: Path, message: str) -> ValueError:
    return ValueError(f"Invalid template '{path.name}': {message}")


def _render_jinja_template(
    template_text: str,
    params: Mapping[str, Any],
    *,
    path: Path,
    template_root: _TemplateRoot,
    budget: _TemplateBudget,
) -> str:
    workspace = template_root.source == "workspace"
    timeout_seconds = budget.remaining_render_seconds(path) if workspace else 0.0
    try:
        if workspace:
            rendered_text = render_workspace_template(
                template_text,
                params,
                max_chars=budget.remaining_rendered_chars,
                timeout_seconds=timeout_seconds,
            )
        else:
            # Built-in templates ship with MindRoom, so they render in this process.
            rendered_text = render_trusted_template(template_text, params, max_chars=budget.remaining_rendered_chars)
    except ValueError as exc:
        raise _template_value_error(path, str(exc)) from exc
    budget.charge_rendered(path, rendered_text)
    return rendered_text


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"])
        parts.append(f"{location}: {error['msg']}")
    return "; ".join(parts)


def _load_template_document(path: Path, text: str) -> dict[str, Any]:
    try:
        document = yaml_io.safe_load_without_aliases(text)
    except yaml.YAMLError as exc:
        raise _template_value_error(path, str(exc)) from exc
    if not isinstance(document, dict):
        raise _template_value_error(path, "top level must be a mapping")
    return document


def _validate_template_document(template: Mapping[str, Any], path: Path) -> TemplateDocument:
    try:
        document = TemplateDocument.model_validate(template)
    except ValidationError as exc:
        raise _template_value_error(path, f"document validation failed: {_format_validation_error(exc)}") from exc
    expected_name = path.name.removesuffix(".yaml.j2")
    if document.name != expected_name:
        raise _template_value_error(path, f"name must match filename stem '{expected_name}'")
    return document


def _validate_dependency_cycle(template_name: str, todos: list[dict[str, Any]]) -> None:
    states: dict[int, int] = {}
    stack: list[int] = []

    def visit(node_id: int) -> None:
        state = states.get(node_id, 0)
        if state == 1:
            cycle_start = stack.index(node_id)
            cycle = [*stack[cycle_start:], node_id]
            cycle_str = ", ".join(str(node) for node in cycle)
            msg = f"template '{template_name}' has dependency cycle: {cycle_str}"
            raise ValueError(msg)
        if state == 2:
            return
        states[node_id] = 1
        stack.append(node_id)
        for dep_id in todos[node_id - 1].get("depends_on", []):
            visit(dep_id)
        stack.pop()
        states[node_id] = 2

    for node_id in range(1, len(todos) + 1):
        visit(node_id)


def _load_template_metadata(path: Path, text: str) -> dict[str, str]:
    template = _load_template_document(path, text)
    expected_name = path.name.removesuffix(".yaml.j2")
    name = template.get("name")
    version = template.get("version")
    description = template.get("description")
    if not isinstance(name, str) or name != expected_name:
        raise _template_value_error(path, f"name must match filename stem '{expected_name}'")
    if not isinstance(version, str):
        raise _template_value_error(path, "version must be a string")
    if not isinstance(description, str):
        raise _template_value_error(path, "description must be a string")
    return {"name": name, "version": version, "description": description}


def _validate_depends_on_indexes(todos: list[dict[str, Any]], *, path: Path) -> None:
    total_items = len(todos)
    for entry in todos:
        for dep in entry.get("depends_on", []):
            if dep < 1 or dep > total_items:
                raise _template_value_error(path, f"depends_on index {dep} is out of range 1..{total_items}")


def _expanded_template_index(
    expanded: list[dict[str, Any]],
    *,
    start_index: int,
    end_index: int,
) -> _ExpandedTemplateIndex:
    indexes = set(range(start_index, end_index + 1))
    roots: list[int] = []
    referenced: set[int] = set()
    for index in range(start_index, end_index + 1):
        internal_deps = [dep for dep in expanded[index - 1].get("depends_on", []) if dep in indexes]
        if not internal_deps:
            roots.append(index)
        referenced.update(internal_deps)
    terminals = tuple(index for index in range(start_index, end_index + 1) if index not in referenced)
    return _ExpandedTemplateIndex(roots=tuple(roots), terminals=terminals)


def _render_template_definition(
    name: str,
    params: dict[str, Any],
    *,
    template_roots: Sequence[_TemplateRoot],
    budget: _TemplateBudget,
    depth: int = 1,
    max_todos: int = _MAX_TEMPLATE_TODOS,
) -> dict[str, Any]:
    if depth > _TEMPLATE_RECURSION_LIMIT:
        msg = f"Template recursion depth exceeded while expanding '{name}'"
        raise ValueError(msg)

    path, template_root = _resolve_template_path(name, template_roots)
    raw_text = template_root.read_bytes(path).decode("utf-8")
    budget.charge_read(path, raw_text)
    # The unrendered template must be YAML, so Jinja stays inside values; the rendered document is validated below.
    _load_template_document(path, raw_text)
    schema = _PARAMS_SCHEMAS.get(name) if template_root.source == "builtin" else None
    if schema is None:
        resolved_params = dict(params)
    else:
        try:
            resolved_params = schema.model_validate(params).model_dump(mode="python")
        except ValidationError as exc:
            raise _template_value_error(path, f"params validation failed: {_format_validation_error(exc)}") from exc

    rendered_text = _render_jinja_template(
        raw_text,
        resolved_params,
        path=path,
        template_root=template_root,
        budget=budget,
    )
    rendered_template = _load_template_document(path, rendered_text)
    rendered_document = _validate_template_document(rendered_template, path)
    rendered_todos = rendered_document.model_dump(mode="python", exclude_none=True)["todos"]
    _validate_depends_on_indexes(rendered_todos, path=path)
    expanded_todos = _expand_template_todos(
        rendered_todos,
        template_roots=template_roots,
        budget=budget,
        depth=depth,
        max_todos=max_todos,
    )
    _validate_dependency_cycle(rendered_document.name, expanded_todos)

    return {
        "name": rendered_document.name,
        "version": rendered_document.version,
        "description": rendered_document.description,
        "resolved_params": resolved_params,
        "todos": expanded_todos,
    }


def _expand_template_todos(
    todos: list[dict[str, Any]],
    *,
    template_roots: Sequence[_TemplateRoot],
    budget: _TemplateBudget,
    depth: int,
    max_todos: int,
) -> list[dict[str, Any]]:
    expanded: list[dict[str, Any]] = []
    index_map: dict[int, _ExpandedTemplateIndex] = {}

    for original_index, entry in enumerate(todos, start=1):
        # Every entry adds at least one todo, so this budget also bounds sub-template renders.
        if len(expanded) >= max_todos:
            msg = f"Templates may expand to at most {_MAX_TEMPLATE_TODOS} todos"
            raise ValueError(msg)
        if entry.get("title") is not None:
            expanded.append(
                {
                    "title": entry["title"],
                    "priority": entry.get("priority", "medium"),
                    "assigned_agent": entry.get("assigned_agent", ""),
                    "depends_on": [],
                    "_parent_depends_on": list(entry.get("depends_on", [])),
                },
            )
            flat_index = len(expanded)
            index_map[original_index] = _ExpandedTemplateIndex(roots=(flat_index,), terminals=(flat_index,))
            continue

        child_template = _render_template_definition(
            entry["sub_template"],
            entry.get("params", {}),
            template_roots=template_roots,
            budget=budget,
            depth=depth + 1,
            max_todos=max_todos - len(expanded),
        )
        offset = len(expanded)
        expanded.extend(
            {
                "title": child["title"],
                "priority": child.get("priority", "medium"),
                "assigned_agent": child.get("assigned_agent", ""),
                "depends_on": [dep + offset for dep in child.get("depends_on", [])],
                "_parent_depends_on": [],
            }
            for child in child_template["todos"]
        )
        child_index = _expanded_template_index(expanded, start_index=offset + 1, end_index=len(expanded))
        index_map[original_index] = child_index
        if entry.get("depends_on"):
            for root_index in child_index.roots:
                expanded[root_index - 1]["_parent_depends_on"].extend(entry["depends_on"])

    for item in expanded:
        for dep in item.pop("_parent_depends_on"):
            item["depends_on"].extend(index_map[dep].terminals)

    return expanded


def _resolved_params_lines(resolved_params: Mapping[str, Any]) -> list[str]:
    if not resolved_params:
        return []
    return ["Resolved params:", *(f"- `{key}`: `{value}`" for key, value in resolved_params.items()), ""]


def _format_template_preview(
    template_name: str,
    version: str,
    resolved_params: Mapping[str, Any],
    todos: list[dict[str, Any]],
) -> str:
    lines = [f"Template `{template_name}` v{version}", "", *_resolved_params_lines(resolved_params), "Preview:"]
    for index, item in enumerate(todos, start=1):
        deps = item.get("depends_on", [])
        dep_suffix = f" (depends on {', '.join(str(dep) for dep in deps)})" if deps else ""
        lines.append(f"- {index}. [{item.get('priority', 'medium')}] {item['title']}{dep_suffix}")
    return "\n".join(lines)


def _format_template_apply_result(
    template_name: str,
    version: str,
    resolved_params: Mapping[str, Any],
    created_items: list[dict[str, Any]],
) -> str:
    lines = [
        f"Applied template `{template_name}` v{version}: created {len(created_items)} todo(s).",
        "",
        *_resolved_params_lines(resolved_params),
        "Created:",
    ]
    lines.extend(f"- `{item['id']}` {item['title']}" for item in created_items)
    return "\n".join(lines)


def _format_templates_table(templates: list[dict[str, Any]]) -> str:
    lines = ["| source | name | version | description | json schema |", "| --- | --- | --- | --- | --- |"]
    for template in templates:
        json_schema = template["json_schema"] or "-"
        lines.append(
            f"| `{template['source']}` | `{template['name']}` | `{template['version']}` | "
            f"{template['description']} | {json_schema} |",
        )
    return "\n".join(lines)


def _runtime_context() -> ToolRuntimeContext:
    ctx = get_tool_runtime_context()
    if ctx is None:
        msg = "todo requires an active tool runtime context"
        raise RuntimeError(msg)
    return ctx


def _current_scope() -> tuple[Path, str, str, str]:
    """Return the current thread's todos path, room ID, thread ID, and agent name."""
    ctx = _runtime_context()
    thread_id = ctx.resolved_thread_id or ctx.thread_id or "main"
    return todos_path(state_root(ctx.runtime_paths), ctx.room_id, thread_id), ctx.room_id, thread_id, ctx.agent_name


def _configured_agent_names() -> set[str]:
    return set(_runtime_context().current_config.agents)


def _unknown_assigned_agent_message(agent_name: str, configured: set[str]) -> str | None:
    if agent_name and configured and agent_name not in configured:
        available = ", ".join(sorted(configured)) or "none"
        return f"Unknown agent '{agent_name}'. Available: {available}"
    return None


def _may_address(requester_id: str, agent_name: str) -> bool:
    """Return whether a requester may direct todo work to one agent in the current room."""
    ctx = _runtime_context()
    config = ctx.current_config
    # Unconfigured assignees have no reply policy and are never poked; new ones are rejected as unknown.
    return agent_name not in config.agents or is_sender_allowed_for_responder(
        requester_id,
        agent_name,
        ctx.room_id,
        config,
        ctx.runtime_paths,
        ctx.require_agent_reply_memberships(),
    )


def _unauthorized_assignee_message(agent_name: str) -> str | None:
    """Refuse todo work for a configured agent that the current requester may not address in this room."""
    if _may_address(_runtime_context().requester_id, agent_name):
        return None
    return (
        f"Cannot give or change todo work for '{agent_name}': that agent is not allowed to reply to you in this room."
    )


def _assignee_error(agent_name: str, configured: set[str]) -> str | None:
    """Reject unknown assignees and agents the current requester may not address in this room."""
    return _unknown_assigned_agent_message(agent_name, configured) or _unauthorized_assignee_message(agent_name)


def _default_assignee(context_agent_name: str) -> str:
    return context_agent_name if context_agent_name in _configured_agent_names() else ""


_ALLOWED_TODO_PARAMS: dict[str, frozenset[str]] = {
    "plan": frozenset({"tasks"}),
    "add": frozenset({"title", "priority", "status", "depends_on", "assigned_agent"}),
    "list": frozenset({"show_all"}),
    "update": frozenset({"todo_id", "title", "priority", "status", "depends_on", "assigned_agent"}),
    "apply_template": frozenset({"template_name", "params", "dry_run"}),
    "list_templates": frozenset(),
}


def _validate_todo_params(
    action: str,
    *,
    tasks: str | None,
    todo_id: str | None,
    title: str | None,
    priority: str | None,
    status: str | None,
    depends_on: str | None,
    assigned_agent: str | None,
    show_all: bool,
    template_name: str | None,
    params: dict[str, str | int | bool] | None,
    dry_run: bool,
) -> str | None:
    """Validate required and allowed parameters for a ``todo`` action."""
    allowed = _ALLOWED_TODO_PARAMS.get(action)
    if allowed is None:
        return (
            f"Error: unsupported todo action {action!r}. "
            "Expected one of: plan, add, list, update, apply_template, list_templates."
        )
    provided = {
        "tasks": tasks is not None,
        "todo_id": todo_id is not None,
        "title": title is not None,
        "priority": priority is not None,
        "status": status is not None,
        "depends_on": depends_on is not None,
        "assigned_agent": assigned_agent is not None,
        "show_all": show_all,
        "template_name": template_name is not None,
        "params": params is not None,
        "dry_run": dry_run,
    }
    unexpected = [name for name, is_set in provided.items() if is_set and name not in allowed]
    if unexpected:
        names = ", ".join(f"`{name}`" for name in unexpected)
        return f"Error: parameter(s) {names} cannot be used with action={action!r}."
    missing_checks = {
        "plan": ("tasks", tasks is None),
        "add": ("title", title is None),
        "update": ("todo_id", todo_id is None or not todo_id.strip()),
        "apply_template": ("template_name", template_name is None or not template_name.strip()),
    }
    if (check := missing_checks.get(action)) is not None and check[1]:
        return f"Error: `{check[0]}` is required for action={action!r}."
    return None


class TodoTools(Toolkit):
    """Tools for managing per-thread work plans with dependencies."""

    offer_background_after = False
    offer_output_path = False

    def __init__(self) -> None:
        super().__init__(
            name="todo",
            tools=[self.todo],
        )

    def todo(  # noqa: PLR0911 - action dispatch across six todo operations
        self,
        action: Literal["plan", "add", "list", "update", "apply_template", "list_templates"],
        tasks: str | None = None,
        todo_id: str | None = None,
        title: str | None = None,
        priority: str | None = None,
        status: str | None = None,
        depends_on: str | None = None,
        assigned_agent: str | None = None,
        show_all: bool = False,
        template_name: str | None = None,
        params: dict[str, str | int | bool] | None = None,
        dry_run: bool = False,
    ) -> str:
        """Manage this thread's visible work plan (tasks, priorities, dependencies, assignees, and reusable templates).

        - `plan`: batch-create from newline-separated `tasks` (optional `[low|medium|high|critical]` prefix).
        - `add`: add one task (`title`; optional `priority`, `status`, `depends_on`, `assigned_agent`).
        - `list`: list actionable, waiting, and dependency-blocked tasks (`show_all=True` adds done/cancelled).
        - `update`: update `todo_id` (marking `done`/`cancelled` reports newly unblocked tasks).
        - `apply_template` / `list_templates`: expand (`template_name`, `params`, `dry_run`) or list built-in/workspace templates.

        Auto-poke wakes an idle assignee once per actionable state, then waits for items to change or a human to reply;
        use `scheduler` or `triggers` for timed or external follow-ups.
        Use `status="waiting"` for work blocked on a human or other external input. It is never auto-poked.
        Set it back to `open` when ready to resume; its dependents stay blocked until it is `done` or `cancelled`.

        Args:
            action: Operation to perform.
            tasks: Newline-separated lines (`plan`; optional `[low|medium|high|critical]` prefix per line).
            todo_id: Target ID (`update`).
            title: Task title (`add` required; `update` empty keeps current).
            priority: `low`, `medium` (`add` default), `high`, or `critical`.
            status: `open` (`add` default) or `waiting`; `update` also accepts `done` and `cancelled`.
            depends_on: Comma-separated prerequisite IDs (`add`/`update`; cycle-checked; `update`: null keeps current, empty string clears).
            assigned_agent: Agent name (`add` defaults to caller; `update`: null/empty keeps current, single space " " clears).
            show_all: Include done/cancelled (`list`).
            template_name: Template name (`apply_template`).
            params: Template parameter map (`apply_template`).
            dry_run: Preview without saving (`apply_template`).

        """
        if err := _validate_todo_params(
            action,
            tasks=tasks,
            todo_id=todo_id,
            title=title,
            priority=priority,
            status=status,
            depends_on=depends_on,
            assigned_agent=assigned_agent,
            show_all=show_all,
            template_name=template_name,
            params=params,
            dry_run=dry_run,
        ):
            return err
        if action == "plan":
            assert tasks is not None
            return self._plan(tasks)
        if action == "add":
            assert title is not None
            return self._add_todo(
                title=title,
                depends_on="" if depends_on is None else depends_on,
                priority="medium" if priority is None else priority,
                status="open" if status is None else status,
                assigned_agent="" if assigned_agent is None else assigned_agent,
            )
        if action == "list":
            return self._list_todos(show_all=show_all)
        if action == "update":
            assert todo_id is not None
            return self._update_todo(
                todo_id=todo_id,
                title="" if title is None else title,
                priority="" if priority is None else priority,
                status="" if status is None else status,
                depends_on=depends_on,
                assigned_agent="" if assigned_agent is None else assigned_agent,
            )
        if action == "apply_template":
            assert template_name is not None
            return self._apply_template(template_name, params or {}, dry_run=dry_run)
        return self._list_templates()

    def _plan(self, tasks: str) -> str:  # noqa: C901
        """Append a visible multi-step work plan to this thread.

        Args:
            tasks: One task per line (numbering/bullets stripped; optional leading `[low|medium|high|critical] ` priority prefix).

        """
        path, room_id, thread_id, agent_name = _current_scope()
        assigned_agent = _default_assignee(agent_name)

        lines = [line.strip() for line in tasks.strip().splitlines() if line.strip()]
        if not lines:
            return "No tasks provided. Write one task per line."

        parsed: list[tuple[str, str]] = []
        for line in lines:
            priority = "medium"
            title = re.sub(r"^(\d+[\.)]\s*|[-*]\s+)", "", line).strip()
            for candidate in PRIORITY_ORDER:
                prefix = f"[{candidate}] "
                if title.lower().startswith(prefix):
                    priority = candidate
                    title = title[len(prefix) :]
                    break
            if title:
                parsed.append((title, priority))

        if not parsed:
            return "No valid tasks found after parsing."
        assignee_error = _assignee_error(assigned_agent, _configured_agent_names())
        if assignee_error is not None:
            return assignee_error
        ctx = _runtime_context()
        requester_id = ctx.requester_id
        turn_restrictions = ctx.turn_restrictions.derived()

        def create_plan(data: dict[str, Any]) -> list[dict[str, Any]]:
            _ensure_thread_state(data, room_id, thread_id)
            existing_ids = {item["id"] for item in data["items"]}
            created: list[dict[str, Any]] = []
            now = _now_iso()
            for title, priority in parsed:
                item = todo_item(
                    _short_id(existing_ids),
                    title,
                    priority=priority,
                    depends_on=[],
                    assigned_agent=assigned_agent,
                    requester_id=requester_id,
                    now=now,
                    turn_restrictions=turn_restrictions,
                )
                data["items"].append(item)
                created.append(item)
            data["updated_at"] = now
            return created

        created = locked_update_json(path, create_plan)
        result_lines = [f"Created {len(created)} item(s) in thread work plan:\n"]
        for item in created:
            marker = _PRIORITY_EMOJI.get(item["priority"], "")
            result_lines.append(f"- {marker} `{item['id']}` {item['title']} [{item['priority']}]")
        return "\n".join(result_lines)

    def _add_todo(  # noqa: C901, PLR0911
        self,
        title: str,
        depends_on: str = "",
        priority: str = "medium",
        assigned_agent: str = "",
        status: str = "open",
    ) -> str:
        """Add one task to this thread's visible work plan, with optional priority, dependencies, and assignee.

        Args:
            title: Non-empty task title.
            depends_on: Comma-separated prerequisite todo IDs (blocks until those are done/cancelled).
            priority: `low`, `medium` (default), `high`, or `critical`.
            assigned_agent: Configured agent name (defaults to caller).
            status: `open` (default) or `waiting`.

        """
        status = status.lower()
        if status not in {"open", "waiting"}:
            return f"Invalid status '{status}'. Must be: open, waiting."

        path, room_id, thread_id, agent_name = _current_scope()
        clean_title = title.strip()
        if not clean_title:
            return "Title cannot be empty."

        priority = priority.lower()
        if priority not in PRIORITY_ORDER:
            return f"Invalid priority '{priority}'. Must be: low, medium, high, critical."

        dep_ids = _dependency_ids(depends_on)
        resolved_agent = assigned_agent.strip() or _default_assignee(agent_name)
        assignee_error = _assignee_error(resolved_agent, _configured_agent_names())
        if assignee_error is not None:
            return assignee_error
        ctx = _runtime_context()
        requester_id = ctx.requester_id
        turn_restrictions = ctx.turn_restrictions.derived()

        def create_item(data: dict[str, Any]) -> dict[str, Any] | NoWriteResult:
            _ensure_thread_state(data, room_id, thread_id)
            items_by_id = {item["id"]: item for item in data["items"]}
            for dep_id in dep_ids:
                if dep_id not in items_by_id:
                    return no_write(f"Dependency `{dep_id}` not found.")

            now = _now_iso()
            item = todo_item(
                _short_id(set(items_by_id)),
                clean_title,
                priority=priority,
                depends_on=dep_ids,
                assigned_agent=resolved_agent,
                requester_id=requester_id,
                now=now,
                status=status,
                turn_restrictions=turn_restrictions,
            )
            data["items"].append(item)
            data["updated_at"] = now
            return item

        if dep_ids and not path.exists():
            return f"Dependency `{dep_ids[0]}` not found."

        result: dict[str, Any] | str = locked_update_json(path, create_item)
        if isinstance(result, str):
            return result

        marker = _PRIORITY_EMOJI.get(priority, "")
        message = f"Created: {marker} `{result['id']}` **{clean_title}** [{priority}]"
        if dep_ids:
            message += f" (depends on {', '.join(f'`{dep_id}`' for dep_id in dep_ids)})"
        if resolved_agent:
            message += f" assigned to {resolved_agent}"
        return message

    def _list_todos(self, show_all: bool = False) -> str:
        """List this thread's work plan grouped by actionable, waiting, and dependency-blocked items.

        Args:
            show_all: Also include done and cancelled items.

        """
        path, _room_id, _thread_id, _agent_name = _current_scope()
        state = read_json(path)
        items = state.get("items", [])

        if not items:
            return "No items in this thread's work plan."

        items_by_id = {item["id"]: item for item in items}
        actionable = [item for item in items if is_actionable(item, items_by_id)]
        waiting = [item for item in items if item["status"] == "waiting"]
        blocked = [item for item in items if item["status"] == "open" and is_blocked(item, items_by_id)]
        done = [item for item in items if item["status"] in TERMINAL_STATUSES]

        result_lines = [f"Work plan: {len(done)}/{len(items)} complete.\n"]
        for heading, group in (("**Actionable:**", actionable), ("\n**Waiting:**", waiting)):
            if not group:
                continue
            result_lines.append(heading)
            for item in sorted(group, key=lambda item: PRIORITY_ORDER.get(item.get("priority", "medium"), 9)):
                priority = item.get("priority", "medium")
                marker = _PRIORITY_EMOJI.get(priority, "")
                assigned = f" @{item['assigned_agent']}" if item.get("assigned_agent") else ""
                result_lines.append(f"- {marker} `{item['id']}` {item['title']} [{priority}]{assigned}")
        if blocked:
            result_lines.append("\n**Blocked:**")
            for item in blocked:
                waiting = [
                    dep_id
                    for dep_id in item.get("depends_on", [])
                    if items_by_id.get(dep_id, {}).get("status") not in TERMINAL_STATUSES
                ]
                waiting_str = ", ".join(f"`{dep_id}`" for dep_id in waiting)
                result_lines.append(f"- `{item['id']}` {item['title']} waiting on {waiting_str}")
        if show_all and done:
            result_lines.append("\n**Done/Cancelled:**")
            result_lines.extend(f"- {item['status']} `{item['id']}` {item['title']}" for item in done)
        return "\n".join(result_lines)

    def _update_todo(  # noqa: C901
        self,
        todo_id: str,
        title: str = "",
        priority: str = "",
        status: str = "",
        depends_on: str | None = None,
        assigned_agent: str = "",
    ) -> str:
        """Update an existing todo item (marking done/cancelled reports newly unblocked tasks).

        Args:
            todo_id: Target todo ID.
            title: New title (empty keeps current).
            priority: `low`, `medium`, `high`, or `critical` (empty keeps current).
            status: `open`, `waiting`, `done`, or `cancelled` (empty keeps current).
            depends_on: Comma-separated prerequisite IDs replacing current (`""` clears; null keeps current; cycle-checked).
            assigned_agent: Configured agent name (empty keeps current; whitespace clears).

        """
        path, room_id, thread_id, _agent_name = _current_scope()

        if priority and priority.lower() not in PRIORITY_ORDER:
            return f"Invalid priority '{priority}'. Must be: low, medium, high, critical."
        if status and status.lower() not in VALID_STATUSES:
            return f"Invalid status '{status}'. Must be: open, waiting, done, cancelled."
        status = status.lower()
        new_agent = assigned_agent.strip()
        if new_agent:
            unknown_agent = _unknown_assigned_agent_message(new_agent, _configured_agent_names())
            if unknown_agent is not None:
                return unknown_agent
        clean_title = title.strip()
        if title and not clean_title:
            return "Title cannot be empty."
        if not path.exists():
            return f"Todo `{todo_id}` not found."
        ctx = _runtime_context()
        requester_id = ctx.requester_id
        turn_restrictions = ctx.turn_restrictions.derived()

        def do_update(data: dict[str, Any]) -> str | NoWriteResult:  # noqa: C901, PLR0911, PLR0912
            _ensure_thread_state(data, room_id, thread_id)
            items_by_id = {item["id"]: item for item in data["items"]}
            if todo_id not in items_by_id:
                return no_write(f"Todo `{todo_id}` not found.")

            item = items_by_id[todo_id]
            # Changing an agent's work, or handing work to an agent, needs the requester's access to that agent.
            for target_agent in (item.get("assigned_agent", ""), new_agent):
                unauthorized_agent = _unauthorized_assignee_message(target_agent)
                if unauthorized_agent is not None:
                    return no_write(unauthorized_agent)
            fields: dict[str, Any] = {}
            if clean_title:
                fields["title"] = clean_title
            if priority:
                fields["priority"] = priority.lower()
            if status:
                fields["status"] = status
            if depends_on is not None:
                dep_ids = _dependency_ids(depends_on)
                for dep_id in dep_ids:
                    if dep_id not in items_by_id:
                        return no_write(f"Dependency `{dep_id}` not found.")
                    if dep_id == todo_id:
                        return no_write("Cannot depend on itself.")
                    if _would_create_cycle(items_by_id, todo_id, dep_id):
                        return no_write(f"Adding dependency `{dep_id}` would create a cycle.")

                fields["depends_on"] = dep_ids
            # A whitespace-only assigned_agent clears the assignee; an empty one leaves it unchanged.
            if assigned_agent:
                fields["assigned_agent"] = new_agent
            if not fields:
                return no_write("No fields to update.")
            existing_restrictions = read_todo_turn_restrictions(item)
            next_restrictions = TurnRestrictions.combine((existing_restrictions, turn_restrictions))
            if (
                item.get("requester_id") == requester_id
                and existing_restrictions == next_restrictions
                and all(item.get(key) == value for key, value in fields.items())
            ):
                return no_write("No changes.")

            now = _now_iso()
            status_changed = bool(status) and item["status"] != status
            _apply_todo_fields(item, fields, requester_id, next_restrictions, now)
            if status_changed:
                item["completed_at"] = now if status == "done" else None
            data["updated_at"] = now
            unblocked_message = (
                _terminal_transition_message(data["items"], todo_id, next_restrictions)
                if status_changed and status in TERMINAL_STATUSES
                else ""
            )
            changes = ", ".join(
                f"title='{value}'" if key == "title" else f"{'assigned' if key == 'assigned_agent' else key}={value}"
                for key, value in fields.items()
            )
            return f"Updated `{todo_id}`: {changes}{unblocked_message}"

        return locked_update_json(path, do_update)

    def _apply_template(
        self,
        name: str,
        params: dict[str, str | int | bool],
        dry_run: bool = False,
    ) -> str:
        """Expand a reusable built-in or workspace template (with dependencies) into this thread's work plan.

        Args:
            name: Template name from `list_templates`.
            params: Template parameter key-value map.
            dry_run: Preview expanded tasks without modifying the plan.

        """
        template_roots = _visible_template_roots()
        rendered_template = _render_template_definition(
            name,
            params,
            template_roots=template_roots,
            budget=_TemplateBudget(),
        )
        if dry_run:
            return _format_template_preview(
                rendered_template["name"],
                rendered_template["version"],
                rendered_template["resolved_params"],
                rendered_template["todos"],
            )

        path, room_id, thread_id, agent_name = _current_scope()
        default_assignee = _default_assignee(agent_name)
        configured_agents = _configured_agent_names()
        assignees = [
            template_todo.get("assigned_agent") or default_assignee for template_todo in rendered_template["todos"]
        ]
        for assignee in assignees:
            assignee_error = _assignee_error(assignee, configured_agents)
            if assignee_error is not None:
                return assignee_error
        ctx = _runtime_context()
        requester_id = ctx.requester_id
        turn_restrictions = ctx.turn_restrictions.derived()

        def apply_template(data: dict[str, Any]) -> list[dict[str, Any]]:
            _ensure_thread_state(data, room_id, thread_id)
            existing_ids = {item["id"] for item in data["items"]}
            new_ids = [_short_id(existing_ids) for _ in rendered_template["todos"]]
            now = _now_iso()
            created = [
                todo_item(
                    new_id,
                    template_todo["title"],
                    priority=template_todo.get("priority", "medium"),
                    depends_on=[new_ids[dep_index - 1] for dep_index in template_todo.get("depends_on", [])],
                    assigned_agent=assignee,
                    requester_id=requester_id,
                    now=now,
                    turn_restrictions=turn_restrictions,
                )
                for new_id, template_todo, assignee in zip(new_ids, rendered_template["todos"], assignees, strict=True)
            ]
            data["items"].extend(created)
            data["updated_at"] = now
            return created

        created_items = locked_update_json(path, apply_template)
        return _format_template_apply_result(
            rendered_template["name"],
            rendered_template["version"],
            rendered_template["resolved_params"],
            created_items,
        )

    def _list_templates(self) -> str:
        """List available built-in and workspace todo templates with descriptions and parameter schemas when available."""
        templates: list[dict[str, Any]] = []
        remaining_workspace_bytes = _MAX_TEMPLATE_LISTING_BYTES
        template_roots = _visible_template_roots()
        for template_root in template_roots:
            templates_root = template_root.path.resolve()
            if not templates_root.is_dir():
                continue
            for path in template_root.template_paths(templates_root):
                try:
                    resolve_path_within_root(templates_root, path, symlinks="internal")
                except ValueError:
                    msg = f"Template '{path.name}' escapes templates dir via symlink"
                    raise ValueError(msg) from None
                try:
                    payload = template_root.read_bytes(path)
                    if template_root.source == "workspace":
                        remaining_workspace_bytes -= len(payload)
                        if remaining_workspace_bytes < 0:
                            logger.warning("Listing only the first workspace todo templates", template=path.name)
                            break
                    metadata = _load_template_metadata(path, payload.decode("utf-8"))
                except (OSError, ValueError):
                    if template_root.source == "workspace":
                        continue
                    raise
                # A workspace file of the same name, listed or not, is what apply_template uses instead.
                if template_root.source == "builtin" and not _builtin_applies(metadata["name"], template_roots):
                    continue
                schema = _PARAMS_SCHEMAS.get(metadata["name"]) if template_root.source == "builtin" else None
                templates.append(
                    {
                        "source": template_root.source,
                        "name": metadata["name"],
                        "version": metadata["version"],
                        "description": metadata["description"],
                        "json_schema": json.dumps(schema.model_json_schema(), sort_keys=True) if schema else None,
                    },
                )
        return _format_templates_table(templates)
