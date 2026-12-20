> Plugins — Automations & plugin testing. Public page: https://docs.mindroom.chat/plugins/ · Task map: `page__plugins__index.md`


## Automations

An automation is a check a plugin runs on each agent's cron schedule; when the check finds work, the agent answers a visible prompt, and code steps decide what happens after each answer.
Use one for recurring agent maintenance whose trigger or follow-up needs code, such as the built-in [`prompt_curation`](https://docs.mindroom.chat/scheduling/#prompt_curation) and [`dreaming`](https://docs.mindroom.chat/scheduling/#dreaming), which use this same API.
Operators enable it per agent under [`automations:`](https://docs.mindroom.chat/scheduling/#automations).

### Minimal example

`mindroom.plugin.json`:

```json
{"name": "weekly-digest", "hooks_module": "hooks.py"}
```

`hooks.py`:

```python
from datetime import UTC, datetime
from functools import partial

from mindroom.plugin_api import Ask, AutomationContext, Done, automation, read_regular_file_within_root


# The digest lives in the agent's file memory, so skip agents without it.
@automation("weekly_digest", requires_file_memory=True)
def check(ctx: AutomationContext) -> Ask | None:
    if not ctx.workspace.is_dir():
        return None
    target = ctx.options.get("target", "digest.md")
    # A stamp only this run asks for tells its result apart from last week's file.
    stamp = f"Digest {datetime.now(UTC):%Y-%m-%d %H:%M}"
    prompt = f"Summarize this week's threads into `{target}`, and end the file with the line `{stamp}`."
    return Ask(prompt, new_thread=True, then=partial(after_run, ctx, target, stamp))


def after_run(ctx: AutomationContext, target: str, stamp: str, config, thread_id: str, timed_out: bool) -> Done:
    # The run ending says nothing about success: check the result before claiming it.
    try:
        written = read_regular_file_within_root(ctx.workspace, target).decode()
    except (OSError, ValueError):
        written = ""
    if stamp not in written:
        return Done(f"⚠️ The digest run ended without writing `{target}`.")
    return Done(f"Digest written to `{target}`.", resolve=(thread_id,))
```

`config.yaml`:

```yaml
plugins:
  - path: plugins/weekly-digest
agents:
  mind:
    display_name: Mind
    memory_backend: file   # weekly_digest requires file memory
    tools: [filesystem]    # the agent writes the digest
    automations:
      - {name: weekly_digest, cron: "0 9 * * 1", options: {target: digest.md}}
```

### The check and its steps

- `@automation(name, requires_file_memory=False)` marks a synchronous check; the name starts with a lowercase letter and continues with lowercase letters, digits, and `_`, must not be `prompt_curation`, `dreaming`, or `exploration`, and must be unique across loaded plugins, or the later registration is ignored with a warning.
  Set `requires_file_memory=True` when the automation maintains file memory, so it never runs for an agent without the file backend.
- The check returns `None` when there is nothing to do, which posts nothing and calls no model, or an `Ask(text, new_thread=..., then=...)` that the agent answers.
- `then(config, thread_id, timed_out)` runs after that answer and returns the next `Ask` or a `Done(notice, resolve=..., on_loop=...)` that posts `notice` in the thread, marks the listed threads resolved, and runs `on_loop` on the event loop.
  Bind anything a step needs from the check with `functools.partial`.
- `timed_out` is true when no answer ended within an hour of the prompt being posted; `False` only means the answer ended, which includes a failed run, so check the result before reporting success.
- The check's `Ask` and every later `Ask` with `new_thread=True` get their own thread and session, even for an agent with `thread_mode: room`; a later `Ask` with `new_thread=False` follows up in the current thread.
  Every thread an automation starts is tagged `automation`; generated topic tags only go on threads without tags, so automation threads get none.
- `Ask(..., new_thread=True, summary="...")` pins that text as the title of the thread the prompt starts, so no generated summary replaces it; without it, the thread gets the usual automatic summary unless `Done` resolves it first.
  `summary` with `new_thread=False` raises `ValueError`, since only the step that starts a thread titles it.

`AutomationContext` fields:

| Field | Description |
| --- | --- |
| `agent_name` | The agent the automation runs for |
| `config` | The config when the automation fired; steps receive the current one |
| `runtime_paths` | Storage and config paths of this MindRoom runtime |
| `entry` | The agent's entry for this automation |
| `options` | The entry's `options`, set per agent, read-only |
| `settings` | The plugin's `settings`, set once per plugin, read-only |
| `requester_id` | For a [private agent](https://docs.mindroom.chat/scheduling/#automations), the requester whose instance this run maintains; `None` for a shared agent |
| `execution_identity` | The identity that resolves that requester's instance, for helpers that take one; `None` for a shared agent |
| `workspace` | The workspace root, which may not exist yet: a shared agent's own workspace, or for a private agent the requester's private root |
| `state_dir` | The automation state directory of the agent, or of the requester's instance, in MindRoom storage outside the workspace; name your files after your automation and create the directory when you first write |

### What MindRoom guarantees

The rules for [scheduling](https://docs.mindroom.chat/scheduling/#automations) and [memory auto-flush](https://docs.mindroom.chat/memory/#file-auto-flush-worker) apply to plugin automations as they do to the built-ins.
For plugin code, MindRoom also guarantees:

- Checks and steps run off the event loop, so ordinary replies and other agents are not held back by them.
- The one-hour limit applies to the agent's answer, not to a check or step that hangs.
- `OSError` and `ValueError` from a check or step post a warning in the room and end the chain; other exceptions are logged.
- `automation_threads(runtime_paths)` from `mindroom.plugin_api` returns the threads automations started, so an automation that reads exported conversations can skip them.
- A chain finishes with the code that started it; after a plugin reload, the next fire uses the new code on the same schedule, but resources the old module kept, such as tasks in module-level variables, may already be cancelled.

### Helpers the built-ins use

Agent workspaces can contain files worker code wrote, so read and write them without following links: `read_regular_file_within_root`, `write_file_within_root`, and `open_directory_within_root` from `mindroom.plugin_api` do that.
To write memory files, use `mindroom.memory.write_scope_markdown_file`, and to make changed memory searchable at once, return `Done(..., on_loop=partial(refresh_agent_memory_search, agent_name, root, config, runtime_paths, ctx.execution_identity))` with `refresh_agent_memory_search` from `mindroom.memory`.
[`prompt_curation.py`](https://github.com/mindroom-ai/mindroom/blob/main/src/mindroom/automations/prompt_curation.py) and [`dreaming.py`](https://github.com/mindroom-ai/mindroom/blob/main/src/mindroom/automations/dreaming.py) are complete examples: a single prompt with a re-check, and a proposal reviewed in a second thread before code applies it.

## Testing plugins

`mindroom.plugin_testing`, from plugin API 1.16, loads a plugin in its own tests as MindRoom starts it and drives its routes, tools, and hooks without a homeserver or a model.
It patches nothing: client sessions, room membership, and each agent's [access](https://docs.mindroom.chat/authorization/#responder-access) decide as in a deployment, from the config the test gives, so a test that needs another sender grants them access there.
It imports no test runner; with pytest, a fixture wraps `load_plugin`, and async tests such as these need `pytest-asyncio`.
This example tests a plugin named `greeter` whose tool greets with its `greeting` setting, whose `message:received` hook answers `Got: <body>`, and whose route `GET /rooms/{room_id}/hello` greets a member:

```python
from pathlib import Path

import pytest

from mindroom.plugin_testing import TurnRefused, load_plugin

ROOM = "!lobby:example.org"
ALICE = "@alice:example.org"
CONFIG = {"agents": {"helper": {"display_name": "Helper", "tools": ["greeter"], "access": {"users": [ALICE]}}}}


@pytest.fixture
def plugin(tmp_path):
    with load_plugin(Path(__file__).parents[1], tmp_path, config=CONFIG, settings={"greeting": "Howdy"}) as loaded:
        loaded.add_room(ROOM, members={ALICE: "Alice", "@bob:example.org": "Bob"})
        yield loaded


def test_route(plugin):
    assert plugin.client(ALICE).get(f"/api/plugins/greeter/rooms/{ROOM}/hello").json() == {"hello": ALICE}
    assert plugin.client("@carol:example.org").get(f"/api/plugins/greeter/rooms/{ROOM}/hello").status_code == 403


@pytest.mark.asyncio
async def test_tool(plugin):
    result = await plugin.call_tool("greeter", "greet", {"name": "Ann"}, agent="helper", sender=ALICE, room=ROOM)
    assert (result.status, result.value) == ("ok", "Howdy, Ann!")


@pytest.mark.asyncio
async def test_hook(plugin):
    room = plugin.add_room("!side:example.org", members={ALICE: "Alice"})
    await plugin.fire("message:received", agent="helper", sender=ALICE, room=room.room_id, body="hi")
    assert [sent.text for sent in room.sent] == ["Got: hi"]
    with pytest.raises(TurnRefused):
        await plugin.fire("message:received", agent="helper", sender="@bob:example.org", room=ROOM, body="hi")
```

| Call | What it does |
| --- | --- |
| `load_plugin(path, tmp_dir, *, config=None, settings=None)` | Loads the plugin at `path` with `settings` for the `with` block, keeping its data under `tmp_dir`, and yields a handle with `config` and `runtime_paths`. `config` is what a `config.yaml` holds, without `plugins`; one without `models` gets a `default` model that nothing calls. A config that does not validate or a plugin that fails to load, even only its routes, origin, or lifecycle module, raises, naming why, and the block's end restores the plugins loaded before it. |
| `add_room(room_id, members, *, power_levels=None, direct=False, history_visibility="shared", key=None)` | Adds a room MindRoom reads and returns it. `members` maps each joined user to their display name, `key` is the room key an agent's `rooms` or `members_of_rooms` names, and `direct` marks the members' joins as a direct message's. The room has exactly these members: an agent, a team, or MindRoom's own account is in it only when `members` lists its Matrix ID. Test rooms have no name, so MindRoom also counts a room of two members, such as a person alone with an agent, as direct. The room's `sent` lists what hooks and `RoomMessenger` posted there, each with `text`, `thread_id`, `source` (`<plugin>:<event>`), `content`, and `mentions`. |
| `client(user_id=None)` | Returns a FastAPI `TestClient` of the plugin's routes, signed in as `user_id` when given, which works until the block ends. Its `websocket_connect` offers that session as `client_stream` expects, from an allowed origin. |
| `sign_out(user_id)` | Ends the user's client sessions, so their clients answer 401. |
| `await call_tool(tool, function, arguments, *, agent, sender, room)` | Runs one call as `agent` runs it for `sender` in `room`, through the `tool:*` hooks and with `current_plugin_context`, and returns its `status` (`ok`, `failed`, `declined`, ...), `value`, and `failure_text`. It raises `LookupError` for a tool or function the agent lacks and `PermissionError` for a function that may need approval. |
| `await fire(event, *, agent, sender, room, body="", **fields)` | Runs `message:*`, `system:enrich`, `turn:authored`, or custom hooks for the sender's message and returns the enrichment items, transformed draft, context, public authored reply, or `None` as appropriate. |

`fields` are the event context's own inputs, such as the target entity and members for enrichment or the draft, result, or cancellation information for a response hook.
A custom event takes `payload` and `source_plugin` and can emit further custom events as a tool call can.
For `turn:authored`, pass `model_route` and an async completion fake as described in the [authored-turn contract](https://docs.mindroom.chat/hooks/#authored-turns).
`call_tool` and `fire` raise `TurnRefused` and run nothing unless `sender` is joined to `room` and `agent` would answer them there.
Each `call_tool` and `fire` starts from a new message of `sender`'s, which roots a thread as it would live: in thread mode `resolved_thread_id` is that message's ID, and in room mode it is None.
A sender is a person: for a bridge alias, hooks see the person it stands for as `envelope.requester_id` and the alias as `envelope.sender_id`, and tools run for the person; an agent's or bot account's ID raises `ValueError`.
A fired message mentions no one and carries no attachments.
Adding a room again replaces it, so a test changes who is joined by adding the room again with its new members.
A room never added is one no MindRoom bot is in, so a signed-in caller of a route that checks room membership gets 503 for it.
An agent's Matrix ID, to make it a room's member or a relay's mention, is its key in `entity_directory(plugin.config, plugin.runtime_paths)` from `mindroom.plugin_api`.
Once read, whether a room is a direct message is kept for a few minutes, as running agents keep it, but never shared with another `load_plugin` block.
MindRoom's environment lookups for the plugin, such as `runtime_paths.env_value`, read only a `.env` file in `tmp_dir`; plugin code that reads `os.environ` still sees the test's own environment.

The kit does not run agent turns, models, conversation history, workers, tool approval, OAuth flows, MCP server tools, automations, the plugin's `lifespan`, the main app's middleware, such as its response security headers and request size limit, or more than one plugin at once.
It does not fire other built-in events aside from those listed for `fire`.
Hooks get no `matrix_admin` and cannot `put_room_state`; `RoomReader.set_modes` answers 503 and changes nothing because the kit's rooms take no state writes.
A call to the Matrix client other than its member and state reads raises `AttributeError` naming the call.
