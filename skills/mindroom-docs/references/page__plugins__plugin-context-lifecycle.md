> Plugins — Plugin context & lifecycle. Public page: https://docs.mindroom.chat/plugins/ · Task map: `page__plugins__index.md`


## Plugin context

A plugin's HTTP routes and tools read their own plugin's settings, state directory, and config from a `PluginContext`.
A route gets it from `plugin_context` in `mindroom.plugin_http`, as a FastAPI dependency or by calling it with the request or websocket:

```python
# routes.py
from typing import Annotated

from fastapi import APIRouter, Depends

from mindroom.plugin_api import PluginContext
from mindroom.plugin_http import plugin_context, require_client_user

router = APIRouter()


@router.get("/greeting", dependencies=[Depends(require_client_user)])
async def greeting(ctx: Annotated[PluginContext, Depends(plugin_context)]) -> dict[str, str]:
    return {"greeting": ctx.settings.get("greeting", "hello")}
```

Each call returns the context of the config MindRoom serves at that moment, so a long-lived websocket calls `plugin_context(websocket)` again to see a later config reload; a reload that changes `plugins:`, such as this plugin's `settings`, closes the websocket instead, and the reconnected client reads the new settings.

A tool calls `current_plugin_context(plugin_name)` from `mindroom.plugin_api` with its plugin's manifest `name`, during a Matrix conversation, a headless turn, or an OpenAI-compatible API request whose API key is [mapped to a user](https://docs.mindroom.chat/openai-api/#requester-identities-and-delegation).
Anywhere else, such as in the MCP gateway or a worker, it raises `RuntimeError`, so a tool that uses it sets [`requires_primary_runtime=True`](#decorator-fields).
A plugin that uses its context states `"mindroom_plugin_api": "1.4"` in its manifest, so an older MindRoom skips it with a clear reason.

| Member | Value |
|--------|-------|
| `plugin_name` | The plugin's manifest `name` |
| `settings` | The `settings` of the plugin's entry in `config`, as a read-only mapping whose nested values are the context's own copy, so no change reaches the config |
| `config` | The config the request or tool call runs under |
| `runtime_paths` | The runtime's paths |
| `state_root` | The plugin's [state directory](https://docs.mindroom.chat/hooks/#plugin-state), the one its hooks get as `ctx.state_root` |
| `is_active()` | Whether the config MindRoom runs now still loads the plugin |

A context keeps the settings of the config it was made under, and a tool's context has its turn's or request's config.
Once a config reload disables or removes the plugin, `is_active()` returns `False` and `settings`, `config`, and `state_root` raise an error.
A route that meets that error answers 503 with `Plugin '<name>' is not active: the current config does not load it.`, and a websocket that meets it closes with code 1013 and that reason, though the reload that disables the plugin closes its websockets with 1012 first.

## Plugin lifecycle

A plugin runs start and stop code from the module its manifest names as `lifecycle_module`, which defines `lifespan(lifecycle)` returning an async context manager.
Code before its `yield` starts the plugin, and code after it stops the plugin, so use it to open connections, start background tasks, or launch child processes, and to close them again.
This keeps a ticker running across reloads without a gap, and stops it once the plugin is disabled or MindRoom stops:

```python
# lifecycle.py
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from mindroom.plugin_api import PluginLifecycle


async def tick(log_path: Path) -> None:
    while True:
        with log_path.open("a") as log:
            log.write("tick\n")
        await asyncio.sleep(60)


@asynccontextmanager
async def lifespan(lifecycle: PluginLifecycle):
    state = lifecycle.process_state
    previous = state.get("ticker")
    state["ticker"] = asyncio.create_task(tick(lifecycle.context().state_root / "ticks.log"))
    if previous is not None:
        previous.cancel()
    yield
    if lifecycle.stop_reason != "reload":
        state.pop("ticker").cancel()
```

| Member | Value |
|--------|-------|
| `plugin_name` | The plugin's manifest `name` |
| `context()` | The plugin's [context](#plugin-context) under the config MindRoom serves now; it raises once that config no longer loads the plugin |
| `process_state` | A dict that every start of this plugin shares for as long as the MindRoom process runs; a reload cancels no task kept in it |
| `stop_reason` | Set before the stop code runs: `"reload"` when the plugin's new lifespan already started and can take over `process_state`, `"disabled"` when no new lifespan did because a config change removed or disabled the plugin or its new code failed to load or start, and `"shutdown"` when MindRoom stops, after its agents have stopped |
| `register_event_source(source)` | Registers an [`EventSource`](#event-sources) on the primary runtime's reactive trigger service, returns its `EventSourceEmitter`, and auto-unregisters it when the lifespan stops |

MindRoom starts each plugin's lifespan once the plugin loads at startup, in the process that runs the agents.
`mindroom plugins check`, `mindroom config validate`, and `mindroom doctor` import the lifecycle module but never run `lifespan`, and workers never run it either.
The plugin's routes, tools, and hooks can import the lifecycle module, such as `from .lifecycle import STATE`, to use what its lifespan set up, and they share one copy of it with the lifespan.
Any of the plugin's modules can import another the same way and gets the copy MindRoom serves, and so does importing a [package plugin](#python-package-plugins)'s module by its package name, such as `from my_plugin.hooks import STATE`.
Importing a module by its package name gives a separate copy for a directory plugin and for a plugin inside another plugin's directory, and so does importing a module by its bare name, such as `import hooks`, from a plugin that puts its own directory on `sys.path`.
A worker that loads a module importing the lifecycle module imports it too.
Every plugin reload, and every config reload that changes `plugins:`, runs every plugin's code again, so it restarts every lifespan, including those of plugins that did not change.
The new lifespan starts while the old one still runs, so hand over what only one holder can have, such as a listening port or a lock file, through `process_state` instead of opening it again, or the new start fails.
The plugin's new tools, hooks, and routes are live while its new lifespan starts, so code that uses what the lifespan sets up handles it not being there yet.
A start or stop that raises or takes longer than 10 seconds logs `Plugin lifespan failed to start` or `Plugin lifespan failed to stop` with the plugin's name, and MindRoom cancels one that overran and carries on; a lifespan whose start failed never runs its stop code.
A lifecycle module that fails to import or defines no `lifespan` logs `Plugin lifecycle module failed to load; running no lifespan` with the reason, and `mindroom plugins check` fails on it.
Either failure costs the plugin only its lifespan, and its tools, hooks, and routes keep working, except that a lifecycle module that fails to import also fails a module that imports it: MindRoom then skips the plugin when that is its tools or hooks module, and serves no routes when it is its routes module.
A plugin with a lifecycle module states `"mindroom_plugin_api": "1.8"` in its manifest, so an older MindRoom skips it with a clear reason.

## Model stages

Set top-level `model_stage` to `plugin:<manifest name>` to enable one model stage for configured model calls, including helper calls and fallback models.
The default is `null` (no stage).
The selected plugin must be enabled and loadable; configuration validation, startup, and reload refuse a missing or broken selection.
A model call in a process that has not loaded the selected plugin also fails instead of bypassing it.
A knowledge refresh child that is already running may finish with the model stage it started with.

The manifest declares `"mindroom_plugin_api": "1.75"` and a `model_module` with a synchronous `create_model_stage(settings, state_root)`.
At runtime, MindRoom loads a model module only for the selected stage unless another plugin capability uses the same module.
`mindroom plugins check` imports the declared model module and validates the factory signature without calling it.
The factory receives plugin settings and its private state directory once when preparing a publication, and returns a synchronous binder taking the configured model name, provider, and model identity.
Use string mapping keys in plugin settings, since a knowledge refresh child receives them as JSON.
Invalid settings fail preparation without replacing the published generation; plain configuration validation does not initialize plugin state.
The binder returns `None` to leave the model unchanged, or a `ModelStage` pair of a stream stage and a `RequestProjection`.
A model with a bound stage exposes no native history route, so MindRoom uses its ordinary history and compaction instead of planning or replaying provider checkpoints.
A bound stage also defaults Responses requests to `store: false` for explicit replay, without changing an authored storage setting.
The stage is responsible for projecting the history it passes to the adapter.
A stage takes an inner `ModelProvider` and a `ModelRequest`, and returns an async iterator of `StreamEvent` values from `inner.stream(request)` with any stage-specific changes.
`RequestProjection(rewrite, inputs=None)` applies the same deterministic request rewrite for sizing and identity without performing network I/O.
Pass `inputs` when state affects the rewrite.
A rewrite of an earlier message must not depend on later messages unless `inputs` returns those dependencies, because usage anchors can reuse the earlier prefix without rechecking its rewritten text.
The stage runs after media preparation and before adapter dispatch; compose `request.on_send` for checks that need the rendered body.
Only `ModelStageError` guarantees refusal without retry or failover.
Convert only the stage's own unexpected failures in its stream and `on_send` to `ModelStageError` with safe text; let errors from `inner.stream(request)` through unchanged so provider retries and failover still work.
Import these types and the `Message`, `TextDelta`, `ReasoningDelta`, `ReasoningReset`, `StreamProgress`, `ToolCallReady`, and `TurnCompleted` values from `mindroom.plugin_api`.
The same module exports `arguments_object(value)` to parse tool arguments, `is_text_mime_type(mime_type)` to recognize text attachments, and `file_text(data)` to decode text file bytes.
