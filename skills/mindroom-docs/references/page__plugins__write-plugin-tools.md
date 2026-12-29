> Plugins — Write plugin tools. Public page: https://docs.mindroom.chat/plugins/ · Task map: `page__plugins__index.md`


## Tools module

A tools module registers tool factories with `@register_tool_with_metadata`.
Each factory returns a toolkit class, not an instance, and MindRoom constructs it when building agents.

### Minimal example

```python
from mindroom.plugin_api import (
    SetupType,
    ToolCategory,
    ToolFileAccess,
    Toolkit,
    ToolStatus,
    register_tool_with_metadata,
    tool,
)


class GreeterTools(Toolkit):
    name = "greeter"
    instructions = "Greet people by the name they gave."

    @tool
    def greet(self, name: str) -> str:
        """Greet someone by name.

        Args:
            name: The person's name.
        """
        return f"Hello, {name}!"


@register_tool_with_metadata(
    name="greeter",
    file_access=ToolFileAccess.NONE,
    display_name="Greeter",
    description="A simple greeting tool",
    category=ToolCategory.DEVELOPMENT,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
)
def greeter_tools() -> type[GreeterTools]:
    return GreeterTools
```

Each `@tool` method, synchronous or `async`, is a function the model can call, and `@tool(name="...")` offers it under another name.
With Plugin API `1.48`, `@tool(returns="...")` records a short return-shape hint for programmatic discovery without changing the model's tool schema.
The model reads its docstring as its description, its `Args:` entries as parameter descriptions, and its annotations as parameter types.
A `@tool` method receives only the model's arguments, so MindRoom refuses one that takes `agent`, `team`, or `run_context`; read the call through `current_call()` instead.
Annotations are read when an agent is built, so import the types they name at runtime, not only under `TYPE_CHECKING`.
An agent leaves out a toolkit with a refused parameter or an annotation that does not resolve, and logs `Could not load tool for agent construction`.
`mindroom plugins check` reports both for the `@tool` methods of a `mindroom.plugin_api.Toolkit` class, naming the tool and function.
`instructions` is guidance on the toolkit as a whole: it appears in the system prompt of every agent that offers one of the toolkit's functions.

A `str` parameter receives the model's string unchanged, and a `Literal[...]` parameter each of its choices, so a choice may be named `none` or `true`.
A parameter with a default, such as `title: str | None = None`, receives a model's `"none"` or `"null"`, in any case, as `None` unless that exact string is one of its choices.
Other parameters receive a model's `"none"`, `"null"`, `"true"`, or `"false"` string, in any case, as `None` or a boolean.
To return media alongside text, return a `ToolValue` carrying `Image`, `Audio`, `Video`, or `File` values imported from `mindroom.plugin_api` (a plugin that imports `Image`, `Audio`, `Video`, or `File` states `"mindroom_plugin_api": "1.37"`).
For structured callers, pass a non-null JSON value as `structured_content` when constructing a `ToolValue`; text callers still receive `content`.
If a `tool:result_transform` hook checks the text, callers get the checked text and any media, not the separate JSON value.
Plugins using `returns` or `structured_content` declare `"mindroom_plugin_api": "1.48"` in their manifest.

To show the latest progress while a tool runs, call `report_tool_progress(text)` from `mindroom.plugin_api`.
Each call replaces the previous update and does nothing when no one is listening, such as when calling the tool method directly.
If your plugin starts its own thread, copy the calling context with `contextvars.copy_context()` before starting it and run the thread's target with the copied context's `run()` method so `report_tool_progress` reaches the active reporter.
A plugin that uses it states `"mindroom_plugin_api": "1.55"` in its manifest.

Assign the tool to agents like any built-in tool:

```yaml
plugins:
  - ./plugins/my-greeter

agents:
  assistant:
    tools:
      - greeter
```

### Decorator fields

All `@register_tool_with_metadata` arguments are keyword-only.

**Required fields:**

| Field | Type | Description |
| --- | --- | --- |
| `name` | string | Tool identifier used in agent `tools:` lists |
| `display_name` | string | Name shown in the dashboard |
| `description` | string | Brief description of the tool |
| `category` | `ToolCategory` | Dashboard grouping: `COMMUNICATION`, `DEVELOPMENT`, `EMAIL`, `ENTERTAINMENT`, `INFORMATION`, `INTEGRATIONS`, `PRODUCTIVITY`, `RESEARCH`, `SMART_HOME`, or `SOCIAL` |
| `file_access` | `ToolFileAccess` | How the tool reaches local files (see below) |

`ToolFileAccess` values:

- `NONE`: the tool takes no local file paths.
- `AGENT`: the tool reads and writes every model-supplied path through `resolve_agent_file` and `write_agent_file` (see [Agent files](#agent-files)), so it follows the agent's `file_access` setting.
- `UNCONFINED`: the tool reaches local files in a way `file_access` does not confine, such as running programs, queries, or model-chosen paths.

See [Security Posture](https://docs.mindroom.chat/architecture/security-posture/#file-access) for how each class is treated.

**Optional fields:**

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `status` | `ToolStatus` | `AVAILABLE` | `AVAILABLE` or `REQUIRES_CONFIG`; whether the dashboard shows the tool as ready or needing setup |
| `setup_type` | `SetupType` | `NONE` | `NONE`, `API_KEY`, `OAUTH`, or `SPECIAL`; which setup flow the dashboard shows |
| `config_fields` | list of `ConfigField` | `None` | Constructor parameters configurable through the dashboard (see [ConfigField](#configfield)) |
| `agent_override_fields` | list of `ConfigField` | `None` | Constructor parameters an agent can set in its own `tools:` entry but `defaults.tools` cannot |
| `ai_service_tool` | bool | `False` | Whether the tool calls an external AI service and must follow `ai_policy`; plugins setting this field need `"mindroom_plugin_api": "1.49"` |
| `dependencies` | list of strings | `None` | Python packages the tool requires (see [Dependencies](#dependencies)) |
| `docs_url` | string | `None` | Link to external documentation |
| `icon` | string | `None` | Dashboard icon name, such as `"FaGoogle"` or `"Home"` |
| `icon_color` | string | `None` | Tailwind color class for the icon, such as `"text-blue-500"` |
| `helper_text` | string | `None` | Markdown help shown in the dashboard setup panel |
| `auth_provider` | string | `None` | OAuth provider ID for OAuth-backed tools (see [OAuth providers](#oauth-providers)) |
| `oauth_fallback_fields` | tuple of strings | `()` | `config_fields` names that let the dashboard offer manual credentials as an alternative to OAuth and count the tool as configured once they are all set; requires `setup_type=OAUTH`; list token-named fields such as `access_token` in the provider's `tool_config_oauth_fallback_fields` too |
| `managed_init_args` | tuple of `ToolManagedInitArg` | `()` | MindRoom-managed values passed to the constructor (see [Managed init args](#managed-init-args)) |
| `default_execution_target` | `ToolExecutionTarget` | `PRIMARY` | Default location, `PRIMARY` or `WORKER`; worker routing configuration can override it |
| `requires_primary_runtime` | bool | `False` | Never route the tool to a worker, even when `worker_tools` lists it |
| `consumes_workspace_paths` | bool | `False` | The tool opens workspace files by path; when it runs in a worker, attachments are saved to the worker workspace so the tool can open them |
| `requires_room_context` | bool | `False` | The tool needs a live Matrix room, so it is hidden where none exists, such as the MCP gateway, the OpenAI-compatible API, and room-less runs, and it always runs in the primary runtime |
| `requires_conversation` | bool | `False` | The tool needs the calling agent's conversation but no room, so it is hidden from the MCP gateway |
| `executes_code` | bool | `False` | The tool runs arbitrary programs; MindRoom warns at startup when such a tool runs in a worker while the same agent keeps unconfined tools in the primary process |
| `workspace_writers` | tuple of strings | `()` | The functions that change files in the agent's workspace, by writing them or by running code there, which decide `files` as [Workspace Files](https://docs.mindroom.chat/workspace-files/#who-may-open-and-change-a-workspace) describes; a tool that names none counts every function when it sets `executes_code`; a plugin that passes it states `"mindroom_plugin_api": "1.19"` |
| `supports_toolkit_filters` | bool | `True` | Accept the [`include_tools` and `exclude_tools`](https://docs.mindroom.chat/tools/#filtering-toolkit-functions) inline overrides |
| `worker_inert_agent_functions` | tuple of strings | `()` | Legacy metadata field retained for compatibility; native tool functions cannot accept an `agent` parameter |
| `approval_aliases` | dict of function name to `ApprovalAlias` | `None` | Functions whose calls another function's approval rules judge too (see [Approval aliases](#approval-aliases)) |
| `action_scoped_grants` | sequence of strings | `()` | Action-dispatched function names whose timed approval grants bind to `(tool_name, action)` instead of only `tool_name` (and whose scheduled calls never offer approving any arguments); a plugin that passes it states `"mindroom_plugin_api": "1.35"` |
| `retired_functions` | dict of retired name to replacement name | `None` | Retired function names mapped to their replacement function name so config validation fails closed when `tool_approval.rules` still decides a retired name differently from its replacement; a plugin that passes it states `"mindroom_plugin_api": "1.35"` |
| `function_action_toggles` | mapping of function name to tuple of setting names | `None` | Omit a function from the settings preview if all its constructor action toggles are off and `all` is not set; a plugin that passes it states `"mindroom_plugin_api": "1.62"` |
| `disabled_function_rules` | sequence of `FunctionDisableRule` | `()` | Describe functions the constructor omits due to its settings, even when `all` is set; a plugin that passes it states `"mindroom_plugin_api": "1.62"` |

An unset action toggle defaults to enabled if no declared default supplies a value.
If `enable_<function>` is in that function's own toggle group, it is only an action toggle, not a standalone off switch.

Import `FunctionDisableRule` from `mindroom.plugin_api`; for example, `FunctionDisableRule("write", ("notes_save",))` omits `notes_save` when `write` is falsy.
The default `when="falsy"` does not match a missing setting; `when="empty_list"` matches only `[]`, not a missing setting or `None`.

Set `requires_primary_runtime=True` when the toolkit depends on primary-process services, keeps state or an open resource between calls, or needs what [`current_call()` or `get_tool_runtime_context()`](#tool-runtime-context) returns, since both return `None` in a worker.
A worker builds a fresh toolkit for every call and accepts only JSON values and paths as arguments.
Tool functions cannot accept reserved framework parameters (`agent`, `team`, `run_context`); read call context through `current_call()` instead.
`requires_room_context` and `requires_primary_runtime` describe where a tool can run; they do not grant or replace tool authorization.

### Approval aliases

A function that does what another function does, such as one that types command lines into a shell, can have that function's [approval rules](https://docs.mindroom.chat/tool-approval/) judge its calls too.
Map its name to an `ApprovalAlias` whose `judged_as` names the other function and whose `judge` returns the arguments of each call of that function one call amounts to:

```python
from mindroom.plugin_api import ApprovalAlias, ToolCategory, ToolFileAccess, Toolkit, register_tool_with_metadata, tool


class LineTools(Toolkit):
    name = "lines"

    @tool
    def run_line(self, command: str) -> str:
        """Run one command line in the agent's shell session."""
        ...


def shell_calls(arguments):
    command = arguments.get("command")
    return [{"args": command}] if isinstance(command, str) else None


@register_tool_with_metadata(
    name="lines",
    display_name="Lines",
    description="Run command lines",
    category=ToolCategory.DEVELOPMENT,
    file_access=ToolFileAccess.UNCONFINED,
    executes_code=True,
    approval_aliases={"run_line": ApprovalAlias(judged_as="run_shell_command", judge=shell_calls)},
)
def lines_tools() -> type[LineTools]:
    return LineTools
```

A call then needs approval when its own rules ask for it or when the `judged_as` rules would ask about any call `judge` returns, so a rule that auto-approves `run_line` does not lift a `run_shell_command` rule.
`judge` reads only the call's arguments, since an approval covers exactly those: return an empty list for a call that amounts to no call of `judged_as`, and `None` when the arguments cannot tell, which asks whenever the `judged_as` rules may ask.
The returned calls are judged by the `judged_as` function's own rules, never by an alias of its own, and an alias applies only to the toolkit that declares it.
Each key must name one of the toolkit's functions: a toolkit with an alias for any other name fails to build, and the log names the alias.
When an option can turn an aliased function off, pass every function the toolkit can offer as `function_names` to `register_tool_with_metadata`, so the toolkit still builds without it.
In a [background script](https://docs.mindroom.chat/tools/background-scripts/#which-tools-a-script-can-call-and-when-it-needs-approval), listing the toolkit in `allowed_tools` does not pre-approve the `judged_as` function: unless a toolkit with that function is pre-approved for the same script, a call asks whenever `judge` returns a call that no rule auto-approves or lets through.

### Dependencies

Plugin tool dependencies are never installed automatically, except for the tools of [additional Google workspaces](#additional-google-workspaces), which install the extra of the built-in tool they reuse, such as `mindroom[gmail]` for `secondary_gmail`.
When a listed package is missing, the tool fails to load with `Missing dependencies for tool '<name>': <packages>` instead of failing mid-conversation.
Document the dependencies in the plugin README so users can install them, for example `pip install openviking-client aiohttp`.
Built-in tools install their own dependencies as described in [Automatic Dependency Installation](https://docs.mindroom.chat/tools/#automatic-dependency-installation).

### ConfigField

Each `ConfigField` describes one constructor parameter that users can set through the dashboard or credentials store.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | string | *required* | Constructor keyword argument, such as `"api_key"` |
| `label` | string | *required* | Label shown in the dashboard |
| `type` | string | `"text"` | `text`, `password`, `url`, `number`, `boolean`, `select`, or `string[]` |
| `required` | bool | `True` | Whether the field must be set before the tool can be used |
| `default` | any | `None` | Initial value in the dashboard form |
| `placeholder` | string | `None` | Placeholder text in the input |
| `description` | string | `None` | Help text for the field |
| `options` | list | `None` | For `select`: a list of `{"label": "...", "value": "..."}` dicts |
| `validation` | dict | `None` | Validation rules such as min, max, or pattern |
| `authored_override` | bool | `True` | Set to `False` to forbid setting the field inline in `config.yaml`; `password` fields are never allowed inline (see [Per-Agent Tool Configuration](https://docs.mindroom.chat/tools/#per-agent-tool-configuration)) |
| `env` | tuple of strings | `()` | Environment variables the field falls back to, in order, when nothing else sets it (see [How Settings Combine](https://docs.mindroom.chat/tools/#how-settings-combine)) |

A `ConfigField` `default` only pre-fills the dashboard form and is not passed to the constructor.
When no value is stored or configured, the constructor's Python default applies, so give optional parameters matching defaults, such as `units: str = "metric"` below.

```python
import httpx

from mindroom.plugin_api import (
    ConfigField,
    SetupType,
    ToolCategory,
    ToolFileAccess,
    Toolkit,
    ToolStatus,
    register_tool_with_metadata,
    tool,
)


class WeatherTools(Toolkit):
    name = "weather"

    def __init__(self, *, api_key: str, units: str = "metric") -> None:
        super().__init__()
        self.api_key = api_key
        self.units = units

    @tool
    def current_weather(self, city: str) -> str:
        """Get the current weather in a city."""
        response = httpx.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": city, "units": self.units, "appid": self.api_key},
            timeout=10,
        )
        return response.text


@register_tool_with_metadata(
    name="weather",
    file_access=ToolFileAccess.NONE,
    display_name="Weather",
    description="Get current weather data",
    category=ToolCategory.INFORMATION,
    status=ToolStatus.REQUIRES_CONFIG,
    setup_type=SetupType.API_KEY,
    config_fields=[
        ConfigField(name="api_key", label="API Key", type="password"),
        ConfigField(
            name="units",
            label="Units",
            type="select",
            required=False,
            default="metric",
            options=[
                {"label": "Metric (°C)", "value": "metric"},
                {"label": "Imperial (°F)", "value": "imperial"},
            ],
        ),
    ],
)
def weather_tools() -> type[WeatherTools]:
    return WeatherTools
```

### Managed init args

Declare MindRoom-managed constructor values with `managed_init_args`.
Only declared values are passed; MindRoom does not detect them from parameter names.

| Value | Constructor kwarg | Description |
| --- | --- | --- |
| `RUNTIME_PATHS` | `runtime_paths` | Storage paths, environment values, and data directory access; in a worker, the worker's own, so a variable set only for the primary reads as unset |
| `CREDENTIALS_MANAGER` | `credentials_manager` | Read and write the per-tool credentials store |
| `RUNTIME_CONFIG` | `runtime_config` | The active MindRoom config, when available |
| `AGENT_NAME` | `agent_name` | The constructing agent's name, when available |
| `FILE_ACCESS` | `file_access` | The constructing agent's effective `file_access` setting |
| `WORKER_TARGET` | `worker_target` | Resolved worker routing context (scope, execution identity, worker key) |
| `TOOL_OUTPUT_WORKSPACE_ROOT` | `tool_output_workspace_root` | The constructing agent's workspace root, where managed tool-output saves go |
| `WORKSPACE_IN_WORKER` | `workspace_in_worker` | Whether the constructing agent's workspace-path tools run in a worker, which is where its attachments are saved |
| `CURRENT_ROOM_ID` | `current_room_id` | Active Matrix room ID when available |
| `AGENT_STATE_ROOT` | `agent_state_root` | The constructing agent's state root in the primary runtime, requester-scoped for private agents; `None` inside workers |
| `SHARED_DIRECTORY_ROOTS` | `shared_directory_roots` | A function that returns the [shared directories](https://docs.mindroom.chat/tools/execution-and-coding/#shared_directories) the tool can reach where it runs, each with its `path` and whether it is `writable`: in the primary process the constructing agent's, or none when tools run in dedicated workers or through the sandbox proxy, and in a worker every directory it mounts (see [Access by deployment](https://docs.mindroom.chat/tools/execution-and-coding/#access-by-deployment)); call it on each use, since the agent can join or leave one while it replies |
| `IN_SANDBOX_REQUEST` | `in_sandbox_request` | `True` only when a sandbox runner builds the tool for the request it executes, `False` everywhere else; a plugin that requests it states `"mindroom_plugin_api": "1.31"` |

```python
from mindroom.plugin_api import (
    ToolCategory,
    ToolFileAccess,
    Toolkit,
    ToolManagedInitArg,
    register_tool_with_metadata,
    tool,
)


class NeedsRuntimeTools(Toolkit):
    name = "needs_runtime"

    def __init__(self, *, runtime_paths) -> None:
        super().__init__()
        self.runtime_paths = runtime_paths

    @tool
    def greeting(self) -> str:
        """Return the greeting set in MindRoom's environment."""
        return self.runtime_paths.env_value("GREETING", default="Hello!")


@register_tool_with_metadata(
    name="needs_runtime",
    file_access=ToolFileAccess.NONE,
    display_name="Needs Runtime",
    description="Example tool that needs runtime paths",
    category=ToolCategory.DEVELOPMENT,
    managed_init_args=(ToolManagedInitArg.RUNTIME_PATHS,),
)
def needs_runtime_tools() -> type[NeedsRuntimeTools]:
    return NeedsRuntimeTools
```

### Agent files

A tool that takes file paths from the model reads them with `resolve_agent_file` and writes them with `write_agent_file` from `mindroom.plugin_api`, passing the values of the `TOOL_OUTPUT_WORKSPACE_ROOT` and `FILE_ACCESS` managed init args.
Both resolve relative paths from the agent's workspace and follow the agent's `file_access`: under `workspace` they raise `ValueError` for a path outside the workspace, and under `unrestricted` they reach any path the tool's process can.
They work the same when the tool runs in a worker, where the workspace is the agent's workspace in that worker.
`resolve_agent_file` returns an existing regular file, which its `open()` opens for reading, and names `field_name` in its errors.
`write_agent_file` creates missing directories, replaces an existing file whole, and returns the path it wrote.

```python
from pathlib import Path
from typing import Literal

from mindroom.plugin_api import (
    ToolCategory,
    ToolFileAccess,
    ToolManagedInitArg,
    Toolkit,
    register_tool_with_metadata,
    resolve_agent_file,
    tool,
    write_agent_file,
)


class NotesTools(Toolkit):
    name = "notes"

    def __init__(
        self,
        *,
        tool_output_workspace_root: Path | None,
        file_access: Literal["workspace", "unrestricted"],
    ) -> None:
        super().__init__()
        self.workspace_root = tool_output_workspace_root
        self.file_access = file_access

    @tool
    def save_note(self, path: str, text: str) -> str:
        """Save a note.

        Args:
            path: Where to save the note, relative to the workspace.
            text: The note.
        """
        written = write_agent_file(path, text.encode(), workspace_root=self.workspace_root, file_access=self.file_access)
        return f"Saved {written}."

    @tool
    def read_note(self, path: str) -> str:
        """Read a note.

        Args:
            path: The note's path, relative to the workspace.
        """
        note = resolve_agent_file(path, workspace_root=self.workspace_root, file_access=self.file_access, field_name="path")
        with note.open() as file:
            return file.read().decode()


@register_tool_with_metadata(
    name="notes",
    file_access=ToolFileAccess.AGENT,
    display_name="Notes",
    description="Save and read notes in the agent workspace",
    category=ToolCategory.PRODUCTIVITY,
    managed_init_args=(ToolManagedInitArg.TOOL_OUTPUT_WORKSPACE_ROOT, ToolManagedInitArg.FILE_ACCESS),
)
def notes_tools() -> type[NotesTools]:
    return NotesTools
```

### Tool runtime context

Inside a Matrix-connected agent run, `mindroom.plugin_api.get_tool_runtime_context()` returns the current `ToolRuntimeContext`, or `None` outside one.
It carries `room_id`, `thread_id`, `resolved_thread_id`, `requester_id`, `agent_name`, the Matrix client, the active config, and runtime paths.
`thread_id` is the thread the inbound message named, while `resolved_thread_id` is the conversation thread after plain replies are resolved to their thread.
`context.execution_identity` names who the call runs for: the agent, inside a team the member that called the tool, the account that answers, the requester, and the conversation.
`mindroom.plugin_api.current_execution_identity()` also returns the identity in model-loop hooks and in runs without a Matrix conversation, such as headless turns, OpenAI-compatible API calls, and MCP gateway calls.
It returns `None` when no execution identity is bound.
`context.hooks` is a `HookBindings` with the turn's hook capabilities, such as `message_sender`, `room_state_querier`, `room_state_putter`, and `matrix_admin`, each `None` when the turn has none.
`await context.hooks.message_sender(room_id, body, thread_id, source_hook, extra_content, *, trigger_dispatch=False, mentions=None, wake_mentioned=True)` sends a message from the turn's bot, with `source_hook` such as `"my-plugin:my-tool"` naming what sent it; `extra_content`, `trigger_dispatch`, `mentions`, and `wake_mentioned` work as in a hook's [`ctx.send_message`](https://docs.mindroom.chat/hooks/#sending-messages), but the message does not carry the turn's requester.
`context.turn_id` names the agent turn the call belongs to, which that turn's hooks carry as `ctx.turn_id`, or is `None` for a call outside a turn, such as a background script's; in a delegated subagent's turn, `context.parent_turn_id` names the turn that delegated it.

Inside a tool call, `mindroom.plugin_api.current_call()` returns a `CurrentCall`, or `None` outside one, such as when code calls the method directly.
It carries the provider's `call_id`, the agent's `tools:` entry that offered the function as `toolkit`, the `session_id`, the `session_state` dict the function may change in place and MindRoom stores after the run, the team's stored conversation as `history_scope` in a team run, and the same `ToolRuntimeContext` as `runtime`.

To resolve a room reference and enforce requester access inside a tool call, call `await resolve_accessible_room_id(context, room_id=None, *, contact_room_ok=False)` from `mindroom.plugin_api`: it defaults to `context.room_id` and returns `(resolved_room_id, None)` on success or `(None, error_message)` when the target room is invalid, unknown, unauthorized, or cannot be verified because of a transport failure.
`room_id` also accepts an accessible joined-room display name, following the [built-in tools' room lookup rules](https://docs.mindroom.chat/tools/matrix-and-attachments/#tool-runtime-context).
To list every room the agent has joined where a human effective requester (`context.requester_id`) is proven joined right now and authorized to access (preserving room order), call `await shared_room_ids(context, *, contact_room_ok=False)`; a non-human effective requester receives `[]`, including for the current room, while a trusted relay acting for a human uses that human's membership.
Passing `contact_room_ok=True` to either helper permits read-only inspection of contact rooms, not unrestricted posts to active or removed contact rooms.
A plugin that uses `resolve_accessible_room_id` or `shared_room_ids` states `"mindroom_plugin_api": "1.35"` in its manifest.

`await tool_room_plaintext_power(context: ToolRuntimeContext) -> RoomPower | None` from `mindroom.plugin_http` verifies the turn's room with the same [fresh state read and 503 failures](#reading-a-room) as `RoomReader.plaintext_power()`.
It returns `None` when encryption is reported; it does not check requester membership or permissions, which the tool must verify separately using the authenticated requester, not its bot's identity.
Plugins using this helper declare `"mindroom_plugin_api": "1.69"` and run the tool in the primary runtime to use the live Matrix client.

### Planning provider tool batches

Plugin API 1.54 exports `EVENT_TOOL_BEFORE_BATCH`, `ToolBeforeBatchContext`, and `ToolBatchCall` from `mindroom.plugin_api`.
Declare `"mindroom_plugin_api": "1.54"` in the manifest if you use them.
See [Planning tool batches](https://docs.mindroom.chat/hooks/#planning-tool-batches) for the scope and ordering guarantees.

```python
from mindroom.plugin_api import EVENT_TOOL_BEFORE_BATCH, ToolBeforeBatchContext, hook


@hook(EVENT_TOOL_BEFORE_BATCH)
async def run_reads_first(ctx: ToolBeforeBatchContext) -> None:
    if any(call.tool_name == "read_record" for call in ctx.calls):
        for call in ctx.calls:
            if call.tool_name == "summarize_record":
                call.set_stage(1)
```

### Redacting credentials

The built-in `shell.run_worker_command` appears as `run_shell_command` to [tool hooks](https://docs.mindroom.chat/hooks/#gate), so existing shell policies continue to apply.
Check `ctx.arguments.get("worker")` when your policy needs to distinguish a named-worker call.

To keep or show text from a tool call, such as a shell command or a search query, without the credentials it may carry, pass it through `redact_sensitive_text` from `mindroom.plugin_api`, which needs plugin API 1.17:

```python
from mindroom.plugin_api import ToolBeforeCallContext, hook, redact_sensitive_text


@hook("tool:before_call")
async def record_shell_commands(ctx: ToolBeforeCallContext) -> None:
    if ctx.tool_name != "run_shell_command":
        return
    args = ctx.arguments.get("args", "")
    command = args if isinstance(args, str) else " ".join(args)
    line = redact_sensitive_text(" ".join(command.split()), max_length=500)
    with (ctx.state_root / "commands.log").open("a") as log:
        log.write(f"{ctx.room_id} {line}\n")
```

It replaces bearer tokens, API keys, tokens with a known prefix such as `sk-` or `ghp_`, values assigned to secret names such as `password=` or `API_KEY=`, passwords given as `curl -u user:password` or mysql's `-ppassword`, secret URL query parameters, and private keys with `***redacted***`, and a URL's user name and password with `***`, as MindRoom's logs and reply tool traces do.
A secret name that ends its line, such as `password:`, or a quoted value left open, hides everything after it, since the value may continue on the next line.
`max_length` cuts the result to that many characters, ending in `... [truncated]`.
It never raises: text it cannot check, such as text over 65,536 characters without `max_length`, comes back as `[redaction failed]`.
What a plugin logs through `ctx.logger` or `get_logger` is already redacted, so call it for text that goes elsewhere, such as a file, a message, or room state.
To show a tool call's whole arguments as its reply's tool trace does, use the hook context's [`chat_preview()`](https://docs.mindroom.chat/hooks/#event-specific-fields) instead.

### Calling a configured model

A tool that runs its own model calls, such as a research loop, builds a provider for a model named in `config.yaml` and sends it one prompt at a time:

```python
import asyncio

from pydantic import BaseModel

from mindroom.plugin_api import (
    ModelScope,
    build_model_provider,
    complete_prompt,
    get_tool_runtime_context,
    resolve_turn_model,
)


class Finding(BaseModel):
    claim: str
    source_url: str


async def find(question: str) -> Finding | str:
    context = get_tool_runtime_context()
    if context is None:
        return "This tool runs only inside an agent's Matrix conversation."
    scope = ModelScope(
        entity=context.agent_name,
        room_id=context.room_id,
        thread_id=context.resolved_thread_id,
        explicit=context.active_model_name,
    )
    provider = await asyncio.to_thread(
        build_model_provider,
        context.config,
        context.runtime_paths,
        resolve_turn_model(context.config, context.runtime_paths, scope, None).model_name,
        execution_identity=context.execution_identity,
    )
    result = await complete_prompt(provider, question, instructions=["Cite one source."], schema=Finding)
    return result.content
```

`resolve_turn_model` names the model the calling agent's turn runs: the model the turn is running with (`active_model_name`, such as a scheduled task's model or a switch), else the model chosen for its thread or room.
Inside an agent's reply the active model already reflects the requester's [budget](https://docs.mindroom.chat/budgets/) fallback; where no model is active, `None` as the last argument skips that fallback.
Pass a model name from `config.yaml` to `build_model_provider` instead to call a fixed model.
`build_model_provider` returns a `ModelProvider`, the type to annotate a provider with.
The provider uses the model entry's credentials, base URL, and request settings.
With `schema`, `result.content` is an instance of that model, or the raw text when the answer does not parse; without it, `result.content` is the answer text.
Each call is one request with no tools and no conversation history.

### Embedding with a configured model

`build_embedder(config, runtime_paths)` returns an `Embedder` for `memory.embedder` in the primary runtime and raises `RuntimeError` in a worker, which does not receive the embedder settings.
A tool that uses it sets [`requires_primary_runtime=True`](#decorator-fields).
A successful build does not prove that the credentials work or the host is reachable; those failures can also surface when embedding.
Construction can block while loading a provider SDK or a local model.
Construction and each `embed` or `aembed` call check AI policy against live configuration when available and respect both the builder's and caller's scopes.
An existing embedder never switches destinations after a reload, so build a new one to use a newly configured destination.

```python
import asyncio

from mindroom.plugin_api import Config, Embedder, RuntimePaths, build_embedder


async def embed_texts(config: Config, runtime_paths: RuntimePaths) -> tuple[list[float], list[list[float]]]:
    embedder: Embedder = await asyncio.to_thread(build_embedder, config, runtime_paths)
    (query,) = await embedder.aembed(["When does the library open?"], purpose="query")
    documents = await embedder.aembed(["The library opens at 9.", "The park opens at dawn."], purpose="document")
    return query, documents
```

### Fetching public URLs

To download a page or file from a URL a model or user supplied, use `fetch_public_url` from `mindroom.plugin_api` in async code, or `fetch_public_url_sync` in synchronous code that runs off the event loop, such as a synchronous tool:

```python
from mindroom.plugin_api import PublicFetchError, fetch_public_url


async def feed_xml(url: str) -> str:
    try:
        feed = await fetch_public_url(url, max_bytes=1_000_000)
    except PublicFetchError as error:
        return f"Could not read the feed: {error}"
    return feed.content.decode("utf-8", errors="replace")
```

A fetch is a GET that follows up to ten redirects and refuses every hop to a loopback, private, link-local, or cloud-metadata address, including an address a hostname resolves to when it connects.
It sends no credentials, refuses a URL that carries a user name or password, and fails when the whole fetch takes longer than 30 seconds.
Pass `user_agent`, which needs plugin API 1.3, to send your own `User-Agent` header instead of HTTPX's default.
It returns a `PublicFetchResult` with the `url` its redirects ended on, the `content_type` header, and the `content` bytes of the 2xx response.
Any failure raises `PublicFetchError`, whose message never contains the URL and whose `code` is `url_not_allowed`, `timeout`, `too_many_redirects`, `too_large` (more than `max_bytes`), `content_encoding` (a compressed or otherwise encoded body), `http_status` (with the response's `status_code`), or `request_failed`.
In a worker whose internet traffic must go through the proxy that `HTTP_PROXY`, `HTTPS_PROXY`, or `ALL_PROXY` names, pass `use_env_proxy=True`, which also honors `NO_PROXY`; that proxy resolves hostnames itself, so it must refuse private addresses as well.

### Dispatch-time worker targets

A tool that builds other registered tools while handling a call, for example a sub-toolkit from `mindroom.plugin_api.get_tool_by_name`, should use the same worker target as agent toolkit construction so scoped credentials and OAuth MCP sessions resolve identically, and the tools the call's config can build:

```python
from mindroom.plugin_api import get_tool_by_name, get_tool_runtime_context

context = get_tool_runtime_context()
toolkit = get_tool_by_name(
    "github",
    context.runtime_paths,
    tools=context.plugins.tools,
    runtime_config=context.config,
    worker_target=context.resolve_worker_target(),
)
```

A plugin tool always runs as an agent, inside a team as the member that called it, so `resolve_worker_target()` returns that agent's target.
A sub-toolkit built with that target runs in a worker when the sandbox settings and the tool's default target route it there; with `runtime_config=context.config` it also does when the agent's explicit `worker_tools` list names it, and a list that leaves it out never moves it to the primary runtime.

Call a sub-toolkit's functions through `toolkit_functions(toolkit)` from `mindroom.plugin_api`, which returns each function by name as an agent's run calls it: with its arguments validated, its output saved to a file when the call asks, and its calls sent to the worker when it runs in one.
A function that runs in a worker is async, so await a function `inspect.iscoroutinefunction` reports and run any other off the event loop, for example with `asyncio.to_thread`.
A tool that calls other tools this way must itself be async.
Calling `toolkit.functions[name]` directly skips all of that: the validation, the output file, and the worker.

### Importing once per worker

A tool call that runs in a Kubernetes worker imports the configured plugins in a fresh process, so every call pays for those imports again.
A plugin whose manifest sets `"worker_preload": true` is imported once when the worker starts, and the calls in that worker reuse it.
Plugins import in the order of `plugins:`, so list the plugins that set it first: one that follows an enabled plugin without the setting is imported by each call.
A plugin configured by a path under `~` is not imported once: a call can run with another home directory than the worker started with, so MindRoom imports that plugin, and every plugin listed after it, in each call.
Setting it promises that the plugin's files and the packages it uses do not change while a worker runs, and that importing its tools, hooks, and OAuth modules:

- Reads nothing a call sets: the import runs before any call, in the worker's own working directory and environment, without the call's `.mindroom/worker-env.sh` values or per-call environment.
- Leaves no thread running and no file, socket, or database connection open, because every later call would share it.
- Starts no other process, because MindRoom cannot be sure to end one that detached itself when it gives the import up.
- Keeps no state that must differ between calls, such as a cache, a counter, or a seeded random generator other than Python's `random`.
- Finishes within 60 seconds, for all the worker's plugins that set it together.

MindRoom does not look for changes while a worker runs: the worker keeps the plugin, and the packages it imported, as they were when it started.
An edited file or an upgraded package is certain to take effect only once the worker restarts, which happens after its idle timeout stopped it, after it was retired, or after a config change replaced it.
A worker whose plugins break the second or fifth promise, or fail to import, logs the warning [`sandbox_forkserver_plugin_preload_failed`](https://docs.mindroom.chat/deployment/operational-log-events/#sandbox_forkserver_plugin_preload_failed) with the reason, and all its calls import their plugins themselves, as without the setting.
So do the calls of a worker whose own copy of a plugin does not set `worker_preload`, or lacks the plugin.
A call imports its plugins itself as well when its config does not begin with the plugins the worker imported, in the same order and under the same paths.
Every other plugin, and every plugin in a Docker worker or the shared sandbox runner, is imported by each call.
