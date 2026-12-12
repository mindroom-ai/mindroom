# Pluggable memory backends

**Date:** 2026-12-11

**Status:** Proposed for one core PR against `800fc712ab30b32fa483775248e17fdb54fa159e`.

## Decision

A deployed plugin can supply the storage behind MindRoom's existing recall, `memory` tool and completed-conversation handoff.
A plugin is not a second memory tool, a prompt hook impersonating recall, or a replacement for the reply runner.
Use one backend protocol for file, Mem0 and plugin implementations, one selection per caller, and explicit ownership of each open instance by the serving runtime.
Keep the existing memory facade as the policy and dispatch boundary.

The provider owns storage, visibility, ordering, extraction, duplicate handling and the meaning of its identifiers.
Core supplies facts about the invocation, a live state reader when one exists, and an opaque record of what reached a turn.
Core does not interpret provider-specific settings, scope hints or exposure tokens.
This change adds no storage engine, access model, indexer, worker service, extra model call or dependency.

## Selection and registration

```json
{
  "name": "notebook",
  "mindroom_plugin_api": "1.67",
  "memory_module": "memory.py"
}
```

```yaml
plugins:
  - path: ./plugins/notebook
    required: true
    settings:
      collection: notes
memory:
  backend: plugin:notebook
agents:
  writer:
    display_name: Writer
  editor:
    display_name: Editor
    memory_backend: file
```

- Keep `mem0` as the global default, `file`, `none`, the `memory: none` shorthand and per-agent inheritance.
- `plugin:<name>` uses the unique, enabled manifest name, not the package, path, Python module or a registration alias.
  There is exactly one provider per plugin, so a second backend name, decorator, import-time registration table and collision rules would buy nothing.
  Use the manifest name alphabet `[a-z0-9_-]+`, disallow the reserved local-hook name `__headless__`, and do not trim, case-fold or guess misspellings in a selector.
  The namespace permits a plugin named `file` without overriding `file`.
- `memory_module` is an optional relative module path, parsed and resolved like `oauth_module`.
  The entry point is **`async def create_memory_backend(settings: dict[str, Any], runtime_paths: RuntimePaths) -> MemoryProvider`**.
  Look up that named function on the loaded module, not on every import and not on `tools_module` by default.
  Its arguments are the matching enabled entry's existing `plugins[].settings` and this runtime's paths, in that order.
  Treat settings as read-only input; do not put them in capabilities, another config block, errors, telemetry or worker projections.
- The factory returns a ready, concurrent-use instance; **`await backend.aclose()`** releases its resources.
  The factory cleans up its own partial initialization if it raises; the host closes every successfully returned instance.
  Use ordinary module-level imports for dependencies shared with sibling plugin modules so the staged load binds them together.
  Do not open connections at import time or depend on a post-publication `lifespan` having run.

This follows the existing named OAuth/lifecycle entry points rather than hook discovery.
The manifest actually has `tools_module`, `hooks_module`, `oauth_module`, `routes_module`, `origin_module` and `lifecycle_module`.
Automations are discovered with hooks, event sources register through a lifespan, and HTTP uses routes/origin modules; there are no separate `automations_module`, `event_sources_module` or `http_module` keys here.

### Validation is not activation

1. Pure config construction checks syntax and plugin-team consistency, without resolving paths or importing plugins.
   The dashboard schema describes the new string alternative and both editors use a minimal shared `MemoryBackendSelect` to display, edit and preserve it without a new discovery API.
2. At runtime config validation, check referenced names against enabled, resolved manifests declaring `memory_module` in the **candidate**, not the published generation.
   Check the global choice even if overridden, concrete and generated agents, personal templates and per-user overrides, including the existing expansion probes.
   Keep config-relative/package resolution, duplicate name checks, API-version checks and the existing optional-plugin tolerance at their current owners.
   A projection marked as a sandbox runner validates syntax, not memory registrations.
   Candidate tool validation must not instantiate a backend or import an extra storage SDK just to build a tool catalog.
3. A staged primary load, `mindroom config validate`'s existing second pass, `mindroom plugins check`, and a headless load import the declared module and check the named async factory.
   A broken module follows the usual plugin skip path; an enabled `required: true` entry that would be skipped fails the load, even if not selected.
   **A selected backend is mandatory even if its plugin is optional.**
   A skipped, missing, disabled, incompatible or non-providing selection is a configuration error naming the selector and field, never an empty store or an implicit Mem0 choice.
   Preserve the CLI's nonzero, readable validation error instead of leaking an exception from the automation-reference pass outside its current `try`.
   Checks do not connect to a database; plugin-specific settings and connectivity are the factory's responsibility at activation.
4. On a fresh load, before publication enter every selected provider once, in configured plugin order, even if several agents share it.
   A failed start rejects the candidate, closes already-started siblings in reverse order and leaves the serving config, hooks and memory intact.
   Do not require tokens or a live provider for `config validate` or `plugins check`.

### Team selection: no built-in migration

Resolve effective member selectors, including inheritance, in `team_memory_backend(config, members, *, team_name=None)`.
Only add a rule for plugin participation:

| Effective selectors | Team writer |
| --- | --- |
| Only built-ins | Preserve `config/resolution.py:204–207` exactly: a single distinct value stays itself, otherwise `mem0`, including `file` plus `none`. |
| All `plugin:notes` | `plugin:notes`, regardless of which members inherited it. |
| `plugin:notes` plus **any** different selector | Reject, including `none`, a built-in with storage or another plugin. Never route this mixture to Mem0. |

Check configured teams after the existing membership/private-agent checks and repeat the rule in the resolver for direct calls, including in-memory edits.
Report e.g. `Team 'research' mixes memory backends: writer=plugin:notes, editor=file. All members must use plugin:notes or use only built-ins.`
Pass the configured name when known; a direct call without a name can list matching configured rosters for diagnostics or identify an unnamed roster explicitly.
Defer unresolved offline personal members until expansion rather than treating a missing member as a global choice in a plugin team.
An ad hoc collaboration still has no shared save or new membership restriction.

Do not change the existing Vertex AI validation, built-in destination audits, health probes, per-member scope readers or sorted team scope IDs.
For example, an installation with global `mem0` and `file` overrides for `email` and `openclaw` needs no edits.
There is no data migration or cross-backend search on a switch.

## Serving lifetime

Separate **code** from **connections**.
`_LoadedPlugin` carries the factory, `ConfigPlugins` enumerates enabled factories with their entries, and a small `memory/runtime.py` owner holds the open instances and their close callbacks.
Bind the owner to a serving copy of `PluginGeneration`, not to the config model, module cache, weak config-view cache, `plugin_process_state`, or a new global mapping.
For the primary, publish **only** the final serving copy via `_commit_plugins`, never the raw prepared generation or a second copy made after publishing.
`dataclasses.replace(generation, memory=owner)` deliberately shares `_hooks`, `_hooks_lock`, loaded plugins and module objects with the input.
After commit, `_PUBLISHED is generation`, `self._plugin_generation is generation`, and `config_plugins(config, paths).generation is generation` must all hold: the weak config-view cache and `release_plugins` compare identity, not equality.
The orchestrator owns retirement; a view is a lookup path, not an independent lifetime.
A policy-only `model_copy` may retain a binding, but an unrelated runtime or mismatched provider entry may not borrow it.
The headless no-plugin fast path can return a view of an existing publisher; retire only an owner the invocation actually opened.

| Path | Ownership rule |
| --- | --- |
| Primary startup | Prepare modules, validate the actual generation and open its selected providers before `_commit_plugins`; unwind any pre-commit failure, including cancellation later in initialization. |
| Watch/manual or `plan.plugin_changes` | Full module reload: stage fresh code and providers under the update serialization before fleet teardown. Commit the serving copy, hooks and watcher baseline synchronously. |
| Selector-only config change | If `not plan.plugin_changes` but the **set of referenced memory plugin names** changes, reuse the installed modules. Stage a new `MemoryRuntime` retaining the intersection, open only additions, and publish a generation copy through `_commit_plugins`, including removal of the last name. Never re-import modules. |
| Same referenced names and unchanged plugins | Validate the candidate against loaded factories and reuse the same generation and owner, even when agents exchange selections. |
| Replacement/shutdown | Retire the previous owner immediately after commit, before fallible follow-up. At shutdown start stop accepting rebinds, then respect the existing background/fleet drain and release the exact owned generation only when the fleet no longer owns resources. Never retire the serving copy because later reload work failed. |
| Headless session/team/workflow | `load_headless_plugins` is additive and currently takes the worker-style loader path. Import memory modules explicitly there, but never publish a session's pools. Bind a private generation copy inside the shared `_requester_context` lifetime and close it on exit or failed setup. Concurrent sessions may share imported code, not settings-bound instances. Preserve the primary-ownership refusal and do not start general daemon lifespans. |
| Plugin testing | When configured to use the backend, open and close it on `plugin_testing.load_plugin`'s blocking portal loop, restoring the prior publication even on failure. A validation-only load never opens it. |
| Worker | `refresh_plugins` and `preload_plugins` do not import memory entry points, call factories, resolve providers, or run plugin lifespans. Keep only today's names/paths/enabled bits in the projection. A plugin sharing a Python module with its worker tools is responsible for that module's imports. |

Do not hold the synchronous plugin import lock across an `await`.
Primary preparation deliberately restores the installed modules before async activation; the staged factory itself is captured by object reference.
Include the memory entry point's path and mtime in headless reuse decisions, including a change to or from a file also used by another entry point.
Watcher roots are already scanned as trees.
`PluginLifespans.apply_published()` runs **after** publication, tolerates failed starts, and is absent in headless runs, so it cannot be the readiness gate for selected storage.

`publish_plugins` compares module identities, so the selector-only copy cancels zero module tasks.
Keep the prior watcher baseline for unchanged code and let `PluginLifespans._apply_published` adopt the copy without restarting services or closing websockets when the loaded-plugin mapping is identical.
On a **full** code reload `publish_plugins` requests cancellation at commit of unfinished tasks held by replaced plugin modules (globals and one-level containers, subject to the existing process-state exemption; `tool_system/plugins.py:683–692,1464–1514`).
It does not scan every running coroutine by source file.
Providers must not depend on module-owned background tasks surviving a code reload; own resources on the returned instance and clean them up in `aclose()`.

### Carrying instances and resolving an in-flight call

Use a small loop-local reference count **per open instance**, not one counter for all providers.
Each referencing runtime and each active borrow holds one reference; register each runtime's releases on its `AsyncExitStack` in configured order.
Selector-only staging takes references to retained instances without touching the old owner's registrations.
On failure release the candidate's references in reverse order: only newly opened instances close, and nothing is removed from the serving runtime.
After publication mark the old owner retired before yielding and release its references; a removed instance closes exactly once after its last borrow, including a borrow begun two selector changes earlier.
Keep cleanup cancellation-draining, with no polling, second registry, or new deadline; a close failure is reported, not a publication rollback.

`MemoryRuntime` never reads `_PUBLISHED`.
Once retired, `owner.backend(...)` and new borrows on that owner raise `MemoryBackendUnavailableError`; a call already borrowed completes on its original instance.
At the **facade** in `memory/functions.py`, before lookup/borrow, handle just one case specially:

1. If the pinned owner is retired **and** `plugins.generation.primary_owned`, look up the current generation through `config_plugins(config, runtime_paths).generation` (the existing `_PUBLISHED` accessor).
   Never refresh a non-primary headless/detached view, an unbound view or an active owner, and never catch an operation refusal or outage to retry it.
2. Require a live primary generation for the same runtime and matching `runtime_paths`, not stopping, with **that exact `plugin:<name>`** still selected and open.
   Use the current serving owner's bound entries for lookup, not the old settings on a config-derived view.
   Otherwise raise unavailable; do not consult a new agent default, create an instance, or fall back to a built-in.
3. Keep the original caller, team, identity, reader, hint, turn ledger and policy context; only the implementation of the pinned selector changes.
   Apply the same rule to capability reads, tools, automatic recall and a queued conversation save after reload, with no suspension between lookup and borrow.
   A write that has entered a provider is never replayed.

## Public API 1.67

Export the following from `mindroom.plugin_api`, with one minor bump from `(1, 66)` to `(1, 67)`.
`MemoryProvider` is the protocol; the config module's `MemoryBackend` remains the selector type.
Put the lightweight protocol, context, capabilities, exposure, add outcome and failures beside the backend-neutral types, not in `_backend.py` with the concrete storage imports.
Use the existing `MemoryResult`, `MemorySearchOutcome`, `MemoryEntrypointContext` and `MemoryNotFoundError` from `memory/shared.py` unchanged.
Importing either submodule first runs `memory/__init__.py`, which eagerly imports `file_backend` today.
Resolve its two documented file helpers lazily, retaining their signatures and keeping storage out of `plugin_api` and the loader.
Also export the existing `ToolExecutionIdentity` as an annotation type; `Config`, `RuntimePaths` and `RoomStateEvent` are already public.

```python
@dataclass(frozen=True)
class MemoryCapabilities:
    stores_conversations: bool = False
    supports_entrypoint_context: bool = False
    supports_scope_hint: bool = False

@dataclass(frozen=True)
class MemoryAddResult:
    status: Literal["created", "updated", "duplicate", "similar"]
    similar: tuple[MemoryResult, ...] = ()

@dataclass(frozen=True)
class MemoryExposure:
    backend: str
    token: str

@dataclass(frozen=True, kw_only=True)
class MemoryCallContext:
    backend: str
    caller: str | tuple[str, ...]
    config: Config
    runtime_paths: RuntimePaths
    identity: ToolExecutionIdentity | None
    operation: Literal["add", "search", "list_all", "get", "update", "delete", "store_conversation", "load_entrypoint_context"]
    session_id: str | None
    requester_id: str | None
    team_name: str | None = None
    scope: str | None
    room_state_events_querier: HookRoomStateEventsQuerier | None
    room_state_snapshot_querier: HookRoomStateSnapshotQuerier | None = None
    turn_id: str | None = None
    _exposures: list[MemoryExposure] | None = field(default=None, repr=False, compare=False)
    _frozen_exposures: tuple[MemoryExposure, ...] | None = field(default=None, repr=False, compare=False)

    @property
    def exposures(self) -> tuple[MemoryExposure, ...] | None: ...

    @property
    def agent_name(self) -> str | None: ...
    @property
    def room_id(self) -> str | None: ...
    @property
    def thread_id(self) -> str | None: ...
    async def query_room_state_events(self, room_id: str, event_type: str) -> dict[str, RoomStateEvent] | None: ...
    async def query_room_state_snapshot(self, room_id: str, event_types: Sequence[str]) -> dict[str, dict[str, RoomStateEvent]] | None: ...
    def expose(self, token: str) -> None: ...

class MemoryProvider(Protocol):
    @property
    def context_label(self) -> str: ...
    @property
    def capabilities(self) -> MemoryCapabilities: ...
    async def add(self, ctx: MemoryCallContext, content: str, *, metadata: dict[str, Any] | None = None) -> MemoryAddResult: ...
    async def search(self, ctx: MemoryCallContext, query: str, *, limit: int, editable: bool = False, recall: bool = False) -> MemorySearchOutcome: ...
    async def list_all(self, ctx: MemoryCallContext, *, limit: int) -> list[MemoryResult]: ...
    async def get(self, ctx: MemoryCallContext, memory_id: str) -> MemoryResult | None: ...
    async def update(self, ctx: MemoryCallContext, memory_id: str, content: str) -> None: ...
    async def delete(self, ctx: MemoryCallContext, memory_id: str) -> None: ...
    async def store_conversation(self, ctx: MemoryCallContext, messages: list[dict[str, str]]) -> None: ...
    async def load_entrypoint_context(self, ctx: MemoryCallContext) -> MemoryEntrypointContext: ...
    async def aclose(self) -> None: ...

class MemoryPolicyError(RuntimeError): ...
class MemoryBackendUnavailableError(RuntimeError): ...
```

All operations are async, including entrypoint loading; move the existing blocking file read into the file adapter's `run_blocking_until_complete` call.
Keep `memory/functions.py`'s named arguments for its AI-policy decorators and callers, but replace the long internal `ResolvedMemoryBackend` surface rather than maintaining parallel protocols or a forwarding adapter per operation.
The resolver must branch explicitly on `none`, `file`, `mem0` and a validated plugin selector, with no catch-all Mem0 return.
Disabled memory retains its empty/no-op facade results and is excluded from the resolved tool set.

### Call semantics

- Core constructs a fresh context for each operation, never a mutable field on a shared backend or agent build.
  `_exposures` is internal plumbing, not a plugin input; call `expose` rather than retaining or mutating the list.
  `backend` is the full selector; `caller` is a single agent name or a sorted immutable tuple of team members for a team save.
  `operation` is the provider method name (`search` also covers `recall=True`).
  `agent_name` returns the single name or `None`, never an arbitrary first member.
  `team_name` is the configured team name supplied at a team save, never inferred from the members; it is `None` for single-agent operations, including member tools.
  Entity membership and private storage identity remain distinct from the requester and the account that posts a reply.
- Use the operation's execution identity, not a context's team transport or the last user in a message body.
  `room_id` is the identity's room and `thread_id` is `resolved_thread_id` or the source `thread_id`; the full identity retains both.
  `session_id` and `requester_id` come from that identity, with the handoff's explicit session and original requesting `user_id` when provided.
  A detached request without an execution identity may still supply its authenticated `requester_id`.
  Preserve an existing identity as issued (Matrix can supply the bot itself for an internal request), but use `None` for missing facts; never reverse-engineer room or requester from a session string.
- Search respects `limit`; `recall=True` is automatic recall and `editable=True` requests IDs usable for mutations.
  Return only ready-to-show rows, already filtered and ordered, before applying the limit.
  The host must not combine unrelated stores, rank again, or use read visibility as permission to edit.
  `MemoryResult` remains the existing total-false typed dictionary; supply `memory` for display and `id` for addressable results.
  A healthy miss is `[]` or `None`; a missing mutation target raises `MemoryNotFoundError(memory_id)`.
- Use `build_memory_messages` once at the conversation facade to redact the prompt and history and strip history tool markers before dispatch.
  The last user message contains the current prompt; file memory continues to condense that message only, Mem0 receives the same role/content sequence as today, and plugins need no private Matrix message types.
  Keep Mem0's helper-usage accounting and AI-policy scopes, and distinguish the original optional `user_id` used for history shaping from a synthetic sender.
  Explicit add/update text stays as supplied.
- Capability flags are promises that drive host decisions, not a negotiation protocol.
  File supports the static entrypoint and conversation writes for teams, Mem0 supports conversation writes, and neither accepts hints.
  File **agent** replies still use file auto-flush and are not handed off per turn.
  With `stores_conversations=False` the host never invokes the store method, including for a team.
  A provider can return normally without writing when nothing should be extracted; a refusal or outage is not a successful no-op.
  Implement disabled methods as no-ops returning `None` or an empty `MemoryEntrypointContext()`; stateless backends close with a no-op.

### Where live state comes from

Expose `HookRoomStateEventsQuerier` and `HookRoomStateSnapshotQuerier` through `mindroom.plugin_api`, with the same read semantics on hook and memory contexts.
Keep `query_room_state_events` permissive for existing callers; separate reads cannot guarantee that related types ever coexisted.
`query_room_state_snapshot` therefore groups one Matrix response by requested type and state key, including empty mappings for absent types.
Reject malformed envelopes, unclassifiable entries, invalid requested fields or duplicate requested keys as unavailable rather than manufacturing a partial result.
A steward retry replaces the whole snapshot; never fill gaps from another read.
Each invocation reads current state, not a cached NIO membership map or a capture made before ranking.
A successful empty mapping, `None` for no reader/Matrix failure, and a transport exception are different outcomes.
A provider requiring live state must refuse or report unavailable when it cannot establish what it needs; core must not invent a reader or treat absence as success.
Pin the destination, not an authorization decision: retained work still runs under the current principal policy, including the live check on Mem0 extraction destinations.

| Invocation | Source |
| --- | --- |
| `ai._prepare_turn_memory`, entrypoint refresh, all six explicit actions | Resolve `current_plugins(config, runtime_paths)` and take both readers from `get_tool_runtime_context().hooks` at invocation time. `ToolRuntimeSupport.build_context` pins the view and `HookBindings`; streaming binds it through `stream_in_context`, collected answers through `tool_runtime_context`. The constructor of `MemoryTools` gets identity, **not** a state reader. |
| Member, delegated, listening, minimal CLI and live voice tools | Use the actual rebound execution identity and the same turn's hook bindings where present. `member_tool_scope` keeps the transport and bindings. `detached_tool_scope` intentionally clears Matrix context. Do not fetch a different bot's ambient client. |
| Completed Matrix agent or configured team | At `response_runner.py:2312,2977` capture config, plugin view, identity and both live readers from `runtime.tool_context`; pass `configured_team_name` for the team and `None` for a solo agent. Replace the `!= "mem0"` gate/return in `reply_turn/locked_turn.py:289–290` with solo-file/disabled exclusions and `stores_conversations`. Preserve contact, automation, no-tools, job-follow-up, completion and configured-team-only gates. |
| Resumed approval tools | `approval/continuation_runner.py:1379–1399` in `_continue_entity_call` uses `self.deps.tool_runtime.build_turn_context(...)`. `ToolRuntimeSupport.build_turn_context` delegates to `build_context`, which sets `hooks=replace(self.hook_context.bindings(), registry=plugins.hooks)` at `tool_system/runtime_context.py:588`. Use both readers from `tool_context.hooks` during the resumed call. |
| Approval save and recovered FINAL | Take the plugin view and both readers from the serving bot, and the turn ID and final ledger from the continued reply. Recovery runs no model and must not require a rebuilt tool context. |
| RTC transcript reference | Pass the pinned plugin view and both readers bound to the call's client, with no turn ID or ledger. Preserve `source=matrix_rtc_call`, relative path and identity. Only file uses the workspace; plugins keep private-state/shared storage and receive the reference summary, not Mem0's full transcript. |
| Headless, OpenAI-compatible, MCP, direct facade and other detached work | Use the admitted detached plugin view when present, otherwise the matching serving view, and only the identity and optional reader actually supplied. A headless session has no Matrix reader. With no serving binding a plugin call is unavailable. File auto-flush is a file-only list/append caller and needs no reader. |

The bot's reader tries its own client and then the steward on a Matrix error response; a transport error propagates.
Do not reimplement this logic, pass a Matrix client to plugins, or add Matrix access to runners.
The tool is primary-local even with `worker_tools: [memory]`: `tools/memory.py` declares no factory, `AgentTools.runs_in_worker` excludes such tools, and `toolkit_builder.build_agent_toolkit` constructs `MemoryTools` directly before generic proxy routing.
`tool_system/catalog.py` is not a file at this revision.
`ToolPlacement`'s default target alone would not prove this boundary.

### Explicit writes, errors and recall

`memory(action=...)` gains one optional nonblank string `scope` on **add, search and list only**.
It is an advisory input, never a grant; reject a supplied hint on an unsupported backend with `Error: this memory backend does not support scope.` before lookup rather than silently saving somewhere else.
Do not add the hint to get/update/delete, automatic recall, entrypoint loading, RTC or automatic conversation storage.

Keep `_similar_memories` only for the two built-ins, including the Mem0 preflight checks before lookup and the recheck of live AI policy before writing.
A plugin add calls **only** `add`; a generic editable search could disclose information unrelated to the intended write or race a provider's duplicate check.
There is no `handles_similarity_check` switch.
`created` and `updated` report their respective successful writes, `duplicate` reports already present, and `similar` reports no write and a possible match.
Display only provider-returned, safe, editable `similar` rows and never claim a write for the latter two statuses.
Keep the existing built-in success text, limits and correction advice.

| Result | Required behavior |
| --- | --- |
| `MemoryPolicyError()` / `MemoryBackendUnavailableError()` | Fixed safe messages `Memory access denied.` / `Memory backend unavailable.`; no raw provider detail, row, scope hint or credentials. A missing instance or a retired binding without an eligible same-name primary replacement is unavailable, not disabled. |
| Automatic recall or static entrypoint refusal | Propagate the typed failure before model dispatch; no partial prompt, retry against another store, or conversion to a healthy miss. A provider deliberately allowing a memory-free turn returns a healthy empty outcome instead. |
| Explicit tool refusal | `_memory_tool_failure` handles the typed errors before embedder classification, logs the operation and safe category, and returns the corresponding existing action-specific failure prefix and fixed message. Never continue a refused add. |
| Post-response store or RTC failure | The facade raises; the owned background/RTC boundary records a safe failure with operation and selector, not the prompt. No secondary write, retry via Mem0 or reversal of an already delivered answer. Cancellation still propagates. |
| Unexpected provider exception | Translate at the plugin boundary to unavailable without exception text or chained traceback on model/log paths; preserve cancellation, typed failures and the existing missing-ID contract. Never relabel built-in failures. |
| `MemorySearchOutcome.degraded_reason` | Only an explicitly safe partial-search notice with usable results or a safe empty result, never a denial. Keep built-in embedder advice and degradation handling; do not prescribe core credential repairs for a plugin. |

### Prompt cache boundary

`search(..., recall=True)` contributes **only** to `MemoryPromptParts.transient_turn_context`, including any degradation notice.
A backend without `supports_entrypoint_context` contributes an empty `session_preamble`, no entrypoint read, no snapshot or stamp, and no compaction refresh.
A plugin opting in promises a stable, file-like entrypoint, with a real `source_path` for nonempty text, safe for every reuse of that conversation's prefix.
Use the existing preload cap, framing, lock, compaction and route invalidation rules; distinguish providers in the snapshot frame for plugin files without invalidating existing file snapshots.
Do not inline pathless, audience-dependent data as a static entrypoint; report a malformed nonempty static result as unavailable.
Dynamic material belongs in recall, even if it is not query-specific.
Keep `ai.py`'s Mem0 parallelism and file scaffold check; plugin recall uses the ordinary serial path without an extra scheduling flag.
Minimal, persona and worker-sandbox turns retain their existing skip rules, and a team leader gains no new synthetic recall pass.

Transient placement is **not** a history-erasure guarantee.
Replayed messages, summaries, saved tool results, displayed progress, provider caches and prior replies are separate surfaces.
A final response transform cannot retract already streamed text or revoke data the model has seen.

## Turn exposure

Use one append-only list per reply on `ToolRuntimeContext`, following the existing private mutable-field pattern for `_resolved_thread_ids`.
Bind it when building a reply, not when building a call-long voice toolbox or a standalone job context.
`ctx.expose(token)` appends `MemoryExposure(ctx.backend, token)` through a private per-call sink when this operation belongs to a reply.
There is no global map keyed by room, session, task or turn, and exposure is not result metadata.
Tokens are provider-defined, non-secret strings, not memory text, credentials, mutable objects or authority.
A provider records every contribution it releases, including recall, search, get, list, static entrypoint reads on **every** turn (also a kept copy) and any returned similar rows.
For a static entrypoint use a reference covering the entire reusable source, not a claim that the latest bytes were necessarily inlined.
Core preserves order and repetitions, not an interpretation of what might eventually be displayed.
`ctx.turn_id` identifies the turn seen by response hooks, including calls by team members and across approval resumes.
`ctx.exposures` returns an immutable copy of the live reply ledger, distinguishing `()` for a reply with no contributions from `None` for a detached call without a ledger.
Freeze the tuple for `store_conversation` at the completion handoff, not before recall and tools run or after the background task starts.
For a resumed or recovered FINAL, use the delivery ledger rather than the prefix from the last pause; a deferred save has no append sink.

Share the same list through `replace` views, parallel branches and member calls contributing to the answer; independent top-level replies get distinct lists.
Synchronous child work contributing through the same reply context shares the answer's list; independent later jobs and follow-ups get their own reply context, not a session-wide union.
Pass the reference to frozen `ResponseIdentity` when constructing the lifecycle; collected delivery has already left `tool_runtime_context`.
Declare `_memory_exposures: list[MemoryExposure] = field(default_factory=list, compare=False, hash=False, repr=False)` so mutation cannot affect identity comparison or hashing.
`BeforeResponseContext`, `FinalResponseTransformContext` and `AfterResponseContext` each gain keyword-only `memory_exposures: tuple[MemoryExposure, ...] = ()`.
`ResponseHookService` sets `memory_exposures=tuple(identity._memory_exposures)` at each actual dispatch (`response_lifecycle.py:963,986,1028`).
Whole and streamed answers retain their respective transform paths; `_emit_after_response` pairs the snapshot with the delivered Matrix ID at `ctx.result.response_event_id`, for sends and edits, without sidecar storage.
Keep `ResponseLifecycle.finalize`'s completion/visibility gate (`:1267–1281`); do not manufacture events or infer references from optional tool traces.

An approval resume keeps the same turn ID.
Snapshot the list beside retained attachments in native and CLI `PausedAttempt` creation, carry the full snapshot through `ApprovalContinuation` and `ApprovalAdvance`, and restore it into the list shared by the resumed tool context and delivery identity.
Use an optional `memory_exposures` array of `[backend, token]` pairs in existing approval `context_json`, absent meaning empty, not a table or general-purpose journal.
On a chained pause replace with the full accumulated snapshot rather than concatenating the old prefix again.
If resumed tools add references after the last pause, checkpoint the changed tuple in that claimed continuation before `deliver_final` can freeze a FINAL.
`_finalize_frozen_final` restores this snapshot into the new lifecycle identity for `message:after_response`, without re-running transforms, tools or recall.
Document that these references, like other continuation context, can be persisted in plaintext.
Do not serialize readers, providers or a live runtime object.
The ledger covers a reply's memory operations, not historical data provenance, arbitrary plugin I/O, or a durable log of all turns.

## Boundaries and acceptance

- Follow [security posture](../architecture/security-posture.md): plugins are trusted deployed Python, workers are the isolation boundary, and memory connections and settings stay primary-side.
  The worker's existing projection includes backend selector strings and plugin path/enabled only; do not add settings, hook bindings or execution callbacks.
- `config/resolution.py` still hides the tool only for `none`; file-specific automation eligibility, `automations/runner.py`, `Config.uses_file_memory`, knowledge-path overlap, `workspaces.py`, the default Mind starter in `agents.py`, semantic file knowledge, `_headless_config.py` and the `auto_flush.py` roster stay file-only.
  A template can independently scaffold files; that does not turn a plugin into file memory.
- `ai_policy_audit.py`, `embeddings/embedder_health.py` and `cli/doctor.py` must not infer Mem0, a core extractor or a shared embedder from plugin use.
  Keep independent knowledge/graph consumers and the built-in AI-policy checks.
  The separate `mem0` toolkit is not the memory facade.
  `legacy_team_memory.py` continues merging old files and only configured shared Mem0 member stores, never querying a plugin or moving data to it.
- Keep imports one-way: plugin API to lightweight contracts/shared types, execution owners to the facade, runtime lookup to the existing plugin view, no loader-to-concrete-storage dependency and no config-to-facade import.
  Update exact runtime edges, reverse visibility and symbol interfaces in `tach.toml`; annotation-only edges stay under `TYPE_CHECKING`.
- Prove the design with a real temporary plugin importing only `mindroom.plugin_api`, not mocks of its resolver: run the same CRUD and conversation contract as the built-ins, validate and reload it, keep an active borrow through selector changes, dispatch a later same-name primary call after code reload, open concurrent headless sessions, exercise Matrix tools and both delivery paths, and pause/resume a turn.
  Distinct requesters in the same room and repeated turns in one session must not share a ledger or a dynamic preamble.
