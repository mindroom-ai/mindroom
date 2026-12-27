> Plugins — Plugin API, structure & manifest. Public page: https://docs.mindroom.chat/plugins/ · Task map: `page__plugins__index.md`


## Plugin API versions

`PLUGIN_API_VERSION` in `mindroom.plugin_api` is the version, as `(major, minor)`, of what this page and [Hooks](https://docs.mindroom.chat/hooks/) let plugins use: the manifest format, and the names they say to import from `mindroom.plugin_api` and the other modules they name.
A change that only adds to the API bumps the minor version, so a plugin written for an earlier minor of the same major keeps working.
Plugin API 1.76 adds the [`delegation:before_dispatch`](https://docs.mindroom.chat/hooks/#policy) policy hook, with `DelegationBeforeDispatchContext` and `DelegationDispatch` exposing the resolved dispatch facts.
A plugin that uses this hook declares `"mindroom_plugin_api": "1.76"` in its manifest.

Plugin API 1.75 adds [model stages](#model-stages), including the `model_module` manifest field and the types and helpers for rewriting requests and streaming events.

Plugin API 1.74 adds the optional `ProviderCall.claude_explicit_profile` flag, which marks usage from an explicitly selected Claude Code login without recording its path or account.

Plugin API 1.73 adds [model request and answer hooks](https://docs.mindroom.chat/hooks/#model-request-and-answer-hooks) and `required=True` for [`tool:before_call`](https://docs.mindroom.chat/hooks/#gate).
A plugin that uses any of these declares `"mindroom_plugin_api": "1.73"` in its manifest.

Plugin API 1.72 adds [`tool_approval_arguments`](#deciding-approvals-from-a-plugin), [`answer_interactive_question`](#answering-interactive-questions-from-a-plugin), and [`ResponseResult.interactive_prompt` and `revision_event_id`](https://docs.mindroom.chat/hooks/#message-objects).
Plugin API 1.71 adds optional `ProviderCall.codex_usage_scope`, an opaque key for retained personal Codex usage attribution.
It does not contain requester IDs, connection names, or credentials.
Plugins that create provider attempts can leave it unset.
Plugin API 1.70 adds [`runtime_room_reader`](#reading-a-room) for trusted background room reads.
Plugin API 1.69 adds verified plaintext power reads for [routes](#reading-a-room) and [tools](#tool-runtime-context), and the [requester identity helpers](#people-agents-and-administrators).
Plugin API 1.68 adds [`OAuthDiscoveryConfig.client_registration`](#oauth-providers), an opt-in registration preference of `"auto"`, `"dcr"`, or `"cimd"`.
Plugin API 1.67 adds [memory backends](#memory-backends), [reply memory exposures](https://docs.mindroom.chat/hooks/#reply-memory-exposures), and [multi-type room state snapshots](https://docs.mindroom.chat/hooks/#room-state-and-recent-messages).
Plugin API 1.66 adds optional `ProviderCall.request_tokens`, the known individual token counts when one dispatch combines multiple billable requests.
Plugin API 1.65 adds [`RoomReader.human_members()`](#reading-a-room) to list joined people eligible for notifications.
Plugin API 1.64 adds [`RoomMessenger.notify_members()`](#http-routes) to notify joined people without waking agents.
Plugin API 1.63 adds [idempotent EventSource notices](#idempotent-notices).
Plugin API 1.62 adds `function_action_toggles`, `disabled_function_rules`, and `FunctionDisableRule` to [tool registration](#decorator-fields).
Plugin API 1.61 adds the optional `access_verifier` argument to `OAuthProvider`, along with `OAuthAccessVerificationContext` and `OAuthAccessVerificationResult`.
Plugin API 1.60 adds [EventSource delivery receipt lookup](#delivery-receipts).
Plugin API 1.59 adds [`query_room_state_events` and `RoomStateEvent`](https://docs.mindroom.chat/hooks/#room-state-and-recent-messages) and the optional [`requester_id` on hook sends](https://docs.mindroom.chat/hooks/#sending-messages).
A breaking change, one that removes or changes anything a plugin uses, bumps the major version.
Anything a major bump removes or changes is first deprecated for at least 30 days, announced in this section with the date from which it may go.
The hook filter `agents=(ROUTER_AGENT_NAME,)` is deprecated since plugin API 1.33 and may go from 2027-01-01; a hook says [`scope="room"` or `scope="service"`](https://docs.mindroom.chat/hooks/#the-hook-decorator) instead.

A plugin states the version it needs as `mindroom_plugin_api` in its manifest, such as `"1.2"` for major 1 at minor 2 or later.
MindRoom checks it before running any of the plugin's code and skips a plugin that needs another major or a later minor, logging `Failed to load plugin, skipping` with a reason such as `Plugin 'my-plugin' needs plugin API 1.3, but this MindRoom provides 1.2: upgrade MindRoom`.
`mindroom plugins check` fails with the same reason, so `mindroom plugins install` and `mindroom plugins update` refuse such a plugin too.
A plugin without `mindroom_plugin_api` loads on every version.

## Plugin structure

```
my-plugin/
├── mindroom.plugin.json   # Required manifest
├── tools.py               # Tool factories (optional)
├── oauth.py               # OAuth providers (optional)
├── memory.py              # Memory backend factory (optional)
├── routes.py              # HTTP routes (optional)
├── origin.py              # Pages on hosts of the plugin's own (optional)
├── hooks.py               # Event hooks and automations (optional)
├── lifecycle.py           # Start and stop code (optional)
└── skills/                # Skill directories (optional)
    └── my-skill/
        └── SKILL.md
```

Only the manifest `name` is required; a plugin may provide any combination of tools, hooks, automations, OAuth providers, a memory backend, HTTP routes, a lifespan, and skills.
Import MindRoom's plugin entry points from `mindroom.plugin_api`; only `GoogleCloudToolkit`, the memory helpers, the HTTP route helpers, and the [testing kit](#testing-plugins) stay in the modules their sections name.
`mindroom.plugin_api` also exports the types to annotate with: `Config` and `RuntimePaths` for the `config` and `runtime_paths` that hooks, tools, and automations receive, `HookContext` for any hook's context, `HookMessageSender` and `HookMatrixAdmin` for `message_sender` and `matrix_admin`, and `ToolTraceEntry` for the entries of a response draft's `tool_trace`.
Other `mindroom` modules can change in any release.

## Manifest format

```json
{
  "name": "my-plugin",
  "mindroom_plugin_api": "1.33",
  "tools_module": "tools.py",
  "oauth_module": "oauth.py",
  "hooks_module": "hooks.py",
  "routes_module": "routes.py",
  "lifecycle_module": "lifecycle.py",
  "origin_module": "origin.py",
  "skills": ["skills"],
  "reserved_namespaces": ["com.example.my_plugin."],
  "worker_preload": false
}
```

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `name` | string | **yes** | Plugin identifier using only lowercase ASCII letters, digits, `-`, and `_`; must be unique among configured plugins; `__headless__` is reserved |
| `mindroom_plugin_api` | string | no | Plugin API version the plugin needs, as `"MAJOR.MINOR"`; see [Plugin API versions](#plugin-api-versions) |
| `tools_module` | string | no | Relative path to the module with `@register_tool_with_metadata` factories |
| `oauth_module` | string | no | Relative path to the module defining `register_oauth_providers(settings, runtime_paths)` |
| `model_module` | string | no | Relative path to the module defining `create_model_stage(settings, state_root)`; see [Model stages](#model-stages) |
| `memory_module` | string | no | Relative path to the module defining async `create_memory_backend(settings, runtime_paths)`; see [Memory backends](#memory-backends) |
| `hooks_module` | string | no | Relative path to the module with `@hook` functions and `@automation` checks; when omitted, `tools_module` is scanned for them |
| `routes_module` | string | no | Relative path to the module defining `router`, a FastAPI `APIRouter` served under `/api/plugins/<name>/`; see [HTTP routes](#http-routes) |
| `lifecycle_module` | string | no | Relative path to the module defining `lifespan(lifecycle)`, the plugin's start and stop code; see [Plugin lifecycle](#plugin-lifecycle) |
| `origin_module` | string | no | Relative path to the module defining `router`, a FastAPI `APIRouter` served on the plugin's own hosts, and optionally `async def serves(label)`; see [Origins of your own](#origins-of-your-own) |
| `skills` | list of strings | no | Relative directories containing skill subdirectories |
| `reserved_namespaces` | list of non-empty strings | no | Prefixes of the Matrix event types and content keys that only the plugin writes; see [Reserved namespaces](#reserved-namespaces) |
| `worker_preload` | boolean | no | `true` imports the plugin once per Kubernetes worker instead of in every tool call; default `false`; see [Importing once per worker](#importing-once-per-worker) |

Every declared module file and skill directory must exist.
Unknown fields are ignored.
Pointing `tools_module` and `hooks_module` at the same file is allowed.
