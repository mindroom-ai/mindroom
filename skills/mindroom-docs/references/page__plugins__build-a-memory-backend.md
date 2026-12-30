> Plugins — Build a memory backend. Public page: https://docs.mindroom.chat/plugins/ · Task map: `page__plugins__index.md`


## Memory backends

A plugin can supply one provider for automatic recall, the existing `memory` tool, and eligible completed conversations.
Select it as `plugin:<name>`, where `<name>` is the exact manifest name, not the path or module name.
See [Choosing a backend](https://docs.mindroom.chat/memory/#choosing-a-backend) and [Memory scopes](https://docs.mindroom.chat/memory/#memory-scopes) for global, per-agent, and team selection.

Declare `mindroom_plugin_api` and `memory_module` in `mindroom.plugin.json`:

```json
{
  "name": "notes",
  "mindroom_plugin_api": "1.67",
  "memory_module": "memory.py"
}
```

Enable and select it in `config.yaml`:

```yaml
plugins:
  - path: ./plugins/notes
    settings:
      label: Notebook
memory:
  backend: plugin:notes
```

### Minimal provider

This example keeps notes only in RAM and scopes them by agent name or configured team, so it shares an agent's notes across all its requesters and is not suitable for private agents.
A team turn saves one note that either member can find through search.

```python
# memory.py
from typing import Any
from uuid import uuid4

from mindroom.plugin_api import (
    MemoryAddResult,
    MemoryCallContext,
    MemoryCapabilities,
    MemoryEntrypointContext,
    MemoryNotFoundError,
    MemoryProvider,
    MemoryResult,
    MemorySearchOutcome,
    RuntimePaths,
)

type Scope = tuple[str | tuple[str, ...], str | None]


class Notes:
    capabilities = MemoryCapabilities(stores_conversations=True)

    def __init__(self, label: str) -> None:
        self.context_label = label
        self._notes: dict[str, tuple[Scope, str]] = {}

    def _save(self, ctx: MemoryCallContext, content: str) -> None:
        self._notes[uuid4().hex] = ((ctx.caller, ctx.team_name), content)

    def _visible(self, ctx: MemoryCallContext, scope: Scope) -> bool:
        if scope == (ctx.caller, ctx.team_name):
            return True
        caller, team_name = scope
        team = ctx.config.teams.get(team_name) if team_name is not None else None
        return team is not None and ctx.agent_name in team.agents and tuple(sorted(team.agents)) == caller

    def _editable(self, ctx: MemoryCallContext, memory_id: str) -> tuple[Scope, str]:
        note = self._notes.get(memory_id)
        if note is None or not self._visible(ctx, note[0]):
            raise MemoryNotFoundError(memory_id)
        return note

    async def add(self, ctx: MemoryCallContext, content: str, *, metadata: dict[str, Any] | None = None) -> MemoryAddResult:
        self._save(ctx, content)
        return MemoryAddResult("created")

    async def search(
        self, ctx: MemoryCallContext, query: str, *, limit: int, editable: bool = False, recall: bool = False
    ) -> MemorySearchOutcome:
        rows: list[MemoryResult] = [
            {"id": memory_id, "memory": content}
            for memory_id, (scope, content) in self._notes.items()
            if self._visible(ctx, scope) and query.casefold() in content.casefold()
        ][:limit]
        for row in rows:
            ctx.expose(row["id"])
        return MemorySearchOutcome(rows)

    async def list_all(self, ctx: MemoryCallContext, *, limit: int) -> list[MemoryResult]:
        rows: list[MemoryResult] = [
            {"id": memory_id, "memory": content}
            for memory_id, (scope, content) in self._notes.items()
            if scope == (ctx.caller, ctx.team_name)
        ][:limit]
        for row in rows:
            ctx.expose(row["id"])
        return rows

    async def get(self, ctx: MemoryCallContext, memory_id: str) -> MemoryResult | None:
        note = self._notes.get(memory_id)
        if note is None or not self._visible(ctx, note[0]):
            return None
        ctx.expose(memory_id)
        return {"id": memory_id, "memory": note[1]}

    async def update(self, ctx: MemoryCallContext, memory_id: str, content: str) -> None:
        scope, _ = self._editable(ctx, memory_id)
        self._notes[memory_id] = (scope, content)

    async def delete(self, ctx: MemoryCallContext, memory_id: str) -> None:
        self._editable(ctx, memory_id)
        del self._notes[memory_id]

    async def store_conversation(self, ctx: MemoryCallContext, messages: list[dict[str, str]]) -> None:
        if messages:
            self._save(ctx, messages[-1]["content"])

    async def load_entrypoint_context(self, ctx: MemoryCallContext) -> MemoryEntrypointContext:
        return MemoryEntrypointContext()

    async def aclose(self) -> None:
        self._notes.clear()


async def create_memory_backend(settings: dict[str, Any], runtime_paths: RuntimePaths) -> MemoryProvider:
    return Notes(str(settings.get("label", "Notes")))
```

### Activation and reloads

`create_memory_backend` receives the enabled entry's `plugins[].settings` and this runtime's `RuntimePaths`, in that order.
Treat settings as read-only and never log or expose them as capabilities, errors, or tool output.
Load dependencies, including sibling plugin modules, with module-level imports, and open connections in the async factory rather than at import time or in `lifespan`.
Return a ready `MemoryProvider` instance safe for overlapping calls and clean up any partial initialization if the factory raises.
A missing return or incomplete provider fails activation, even for an optional plugin selected as a backend.
MindRoom opens each selected provider once for the serving runtime, even if multiple agents share it, and awaits `backend.aclose()` once no runtime or in-flight call uses it.

`mindroom config validate` and `mindroom plugins check` import the declared module and check that the factory is async and accepts two positional arguments without calling it or checking connectivity.
Every configured selector, including an overridden global choice, must name an enabled, compatible, loadable provider, even if its plugin is optional.
MindRoom does not fall back to Mem0 or an empty store.
If activation fails, MindRoom closes the providers already opened for the candidate, fails startup or rejects the reload, and leaves any running config and providers in place.
Returning an invalid or incomplete provider signals a permanent contract error and stops startup retries.
Factory exceptions, including `MemoryBackendUnavailableError`, are treated as transient and allow startup to retry.

Changing just which providers are selected keeps the instances still selected, opens additions, and retires removals without re-importing plugin code or cancelling module tasks.
A full plugin reload calls `create_memory_backend()` for the new generation before calling `aclose()` on the retiring instance.
Allow both instances to be open briefly and avoid process-exclusive locks that would block the new instance.
MindRoom [cancels tasks held by replaced modules](#live-development-hot-reload) at the switch; keep provider-owned resources on the instance and clean them up in `aclose()`.
Calls already in flight finish on the old instance.
A later operation pinned to a retired primary binding can use the same selector on the live primary for the same runtime paths, without changing the original caller or retrying work that already entered a provider.
If that selector is no longer available, the operation fails rather than following a new default.
Headless sessions, team runs, and workflows own and close separate provider instances even when they share imported code, without running plugin lifespans or borrowing a primary replacement.
Workers do not activate memory providers.

### Calls and results

Each operation gets a fresh `MemoryCallContext`; `ctx.backend` is the full selector and `ctx.caller` is an agent name or, on a team save, a sorted tuple of member names.
`ctx.operation` names the provider method being called, such as `search` (including automatic recall), `load_entrypoint_context`, or `store_conversation`.
`ctx.team_name` is the configured team name supplied for a team save, not inferred from the roster, and is `None` for an agent's own operations, including member tools.
Use `ctx.agent_name` for a solo caller and `ctx.identity`, `ctx.requester_id`, `ctx.room_id`, `ctx.thread_id`, and `ctx.session_id` for the supplied execution facts.
The requester is not necessarily the calling agent, and absent facts are `None`, not values to infer from the session ID.
Treat `ctx.config` and `ctx.runtime_paths` as read-only.

`await ctx.query_room_state_events(room_id, event_type)` reads current Matrix state as a mapping of state keys to `RoomStateEvent` objects, with `{}` for a successful empty read, `None` if the read is unavailable, and a raised exception for transport failure.
Use [`await ctx.query_room_state_snapshot(room_id, event_types)`](https://docs.mindroom.chat/hooks/#room-state-and-recent-messages) when several types must come from the same Matrix response.
Headless calls have no Matrix reader, and other detached calls may lack one too.
If your policy needs live state, deny the operation or report unavailability when you cannot establish that state rather than treating a missing reader as permission.

All eight `MemoryProvider` operations are async, in addition to `aclose()`:

| Operation | Contract |
| --- | --- |
| `add(ctx, content, *, metadata=None)` | Return `MemoryAddResult`; the provider owns duplicate and similarity checks |
| `search(ctx, query, *, limit, editable=False, recall=False)` | Return `MemorySearchOutcome` with visible results in display order, filtered before `limit`; `editable=True` asks for results the caller can mutate and `recall=True` marks automatic recall |
| `list_all(ctx, *, limit)` | Return up to `limit` visible `MemoryResult` rows |
| `get(ctx, memory_id)` | Return a visible `MemoryResult` or `None` for a miss |
| `update(ctx, memory_id, content)` | Replace the content of an editable record |
| `delete(ctx, memory_id)` | Delete an editable record |
| `store_conversation(ctx, messages)` | Process redacted `{"role": ..., "content": ...}` pairs for an eligible completed conversation, with the current prompt in the last user message; may return without storing anything |
| `load_entrypoint_context(ctx)` | Return a reusable `MemoryEntrypointContext` for the session preamble |

Supply `memory` in each display row and an `id` when the row is addressable.
Core does not rerank or merge plugin results, and the provider must check mutation rights independently of read visibility.
For `MemoryAddResult`, use `created` or `updated` when a write succeeds, `duplicate` when the memory was already present, and `similar` when no write occurred but there are possible matches.
Return only safe, editable rows in `similar`; MindRoom does not run its own similarity search on a plugin add.

Set `context_label` to label recalled notes in the prompt and declare capabilities with `MemoryCapabilities`, whose three flags default to `False`:

| Flag | When enabled |
| --- | --- |
| `stores_conversations` | MindRoom hands eligible completed agent or configured team conversations to the provider |
| `supports_entrypoint_context` | MindRoom loads reusable entrypoint context and can refresh it on compaction |
| `supports_scope_hint` | The `memory` tool accepts a nonblank `scope` for `add`, `search`, and `list` and passes it as `ctx.scope` |

`scope` is an advisory provider input, not an access grant, and the tool rejects it when unsupported.
Implement unused optional methods as no-ops, returning `None` or `MemoryEntrypointContext()` as appropriate.

An empty result or missing read is not a refusal; raise `MemoryNotFoundError(memory_id)` for a missing mutation target, `MemoryPolicyError()` to refuse access, and `MemoryBackendUnavailableError()` for an outage.
The last two report `Memory access denied.` and `Memory backend unavailable.`, respectively; unexpected provider errors are reported as unavailable without their raw details.
Only put a safe notice in `MemorySearchOutcome.degraded_reason`, never a raw provider error or a substitute for enforcing access rules.
For scoped graph automatic recall only, an embedding-policy refusal may be reported as skipped recall, with no returned rows or exposures.

### Prompt reuse and reply references

`search(..., recall=True)` supplies only turn-local context, including any degradation notice.
Opt into `supports_entrypoint_context` only for stable, file-like text safe for every reuse of that conversation's cached preamble, and set a real `source_path` for nonempty text.
Keep dynamic or audience-dependent material in recall, not the preamble.
Turn-local placement does not erase replayed history, summaries, saved tool results, displayed progress, provider caches, or earlier replies, and a final transform cannot take back text already streamed or data already seen by the model.

A `MemoryPolicyError` or `MemoryBackendUnavailableError` raised during automatic recall or entrypoint loading, including an entrypoint reload after compaction, aborts preparation of a fresh reply before its model request is dispatched.
A skipped scoped graph recall instead lets the reply proceed with a notice that stored memories were not checked and without contributing any memory from that search.
A refusal from a tool during generation affects only that operation, and a deferred save failure does not undo a delivered reply.
These pre-generation checks do not cover resumed attempts that reuse stored prompts, prior history or summaries, or changes to the audience or policy after recall.

Call `ctx.expose(token)` for every contribution you return to a reply, including recall, search, list, get, and any similar rows returned by add.
For an entrypoint, record a reference to the entire reusable source on each turn it is read, even if MindRoom keeps its previous copy in the preamble.
`ctx.turn_id` matches the response hooks for the same turn, including team member calls and replies resumed after approval, and is `None` outside a turn.
`ctx.exposures` returns an immutable tuple of contributions so far, `()` for an empty reply ledger, or `None` when there is no reply ledger.
A deferred `store_conversation` receives the completed reply's frozen tuple, including contributions after approval, and `ctx.expose()` has no effect there or on detached calls.
Exposure records are provenance, not permission to publish.
Plugin API 1.71 does not provide a send-time authorization hook that rechecks reply memory against the live audience.
Use non-secret strings and see [Reply memory exposures](https://docs.mindroom.chat/hooks/#reply-memory-exposures) for the snapshots and approval retention.

### Scoped graph operations

Use `ScopedGraph` and `memory_state_root` from `mindroom.plugin_graph` in a memory provider that needs a scoped graph and its own explicit records.
`memory_state_root(ctx)` returns the resolved caller's `graph_memory/<opaque owner key>` subdirectory within primary state and denies access if a private requester cannot be resolved or the call is for a team.
The owner key distinguishes exact agent names even if their primary paths normalize to the same directory, and includes the resolved worker key only for a private agent.
Use a unique filename for your own records within that directory.

Create `ScopedGraph(runtime_paths)` in the memory factory and await `graph.aclose()` when the provider closes, after all graph operations finish.
It opens nothing until needed and uses separate physical graphs for individual scopes, disjoint from the historical knowledge graph.
`await graph.ingest(ctx, text)` learns from the text you supply using the configured `memory.embedder`.
Ingestion requires a configured `knowledge_graph.model` for extraction and a non-`None` `ctx.session_id` for usage attribution; if either is missing, it raises `MemoryBackendUnavailableError`.
Graph search and explicit note storage do not require either.
Graph ingestion treats the text as unattributed and does not infer an author from the requester or the calling agent.
It extracts relationships between identifiable entities rather than storing the supplied text for exact recall.
`await graph.search(ctx, query, limit=...)` returns current `(opaque_reference, text)` matches, using the configured embedder.
The operations check live scope and check AI policy before using a model, refuse with `MemoryPolicyError`, and report outages with `MemoryBackendUnavailableError`.
Search checks scope but returns `[]` for blank queries, nonpositive limits, or absent graphs without using the embedder or checking its policy, so it is not an embedding-policy probe.
An embedding-policy denial specifically raises `GraphEmbeddingDeniedError`, a `MemoryPolicyError` subclass from `mindroom.plugin_graph`, so automatic recall can report that it did not check stored memories without returning or exposing any memory results.
Scoped graph embedders are not probed at startup, and their failures are local to the operation rather than reported through runtime embedder health.
Propagate scope refusals and refusals from explicit operations without returning partial results or recording exposures.
Learning is not an exact write receipt: extraction may yield no facts, and later evidence may supersede facts.
The shipped [`graph_memory` provider](https://docs.mindroom.chat/memory/#backend-plugingraph_memory) uses this API; other providers using it access the same learned graph for a given physical scope and embedding generation.
