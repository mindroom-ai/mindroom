# External Triggers

Triggers let MindRoom wake an agent or team automatically in response to events—either from Matrix activity or from external systems—without keeping an agent turn alive or running a polling loop per watch.

Use them for:

- **Reactive triggers**, created with `triggers_write(action=...)` (`watch_room`, `watch_thread`, `watch_pr`, `watch_script`, `subscribe_event`), to watch Matrix rooms with optional cheap triage, react when a thread resolves or changes tags, watch GitHub PRs, run zero-LLM-while-idle scheduled Python/tool checks, or subscribe to shared external event sources such as GitHub or generic HMAC webhooks.
- **Direct signed triggers**, created with `triggers_write(action="create", ...)`, to give a dedicated watcher its own `POST /api/triggers/<trigger_id>` endpoint authenticated with an Ed25519 signature.
- **Single-use [agent callbacks](#agent-callbacks)**, created with the `callback_manager` tool, to give a background task a Bash/curl script that wakes the originating agent and thread once.

`triggers` is the canonical toolkit name and exposes two functions: read-only `triggers_read(action=...)` (`list`, `history`, `test`) and mutating `triggers_write(action=...)` (`watch_room`, `watch_thread`, `watch_pr`, `watch_script`, `subscribe_event`, `create`, `update`, `set_enabled`, `delete`, `rotate_key`).
`external_trigger_manager` remains a backward-compatible alias in `config.yaml`.
Both `triggers: {defer: true}` and `external_trigger_manager: {defer: true}` are supported when using [dynamic tools](https://docs.mindroom.chat/tools/dynamic-tools/).

Triggers are created and managed by tool calls in a live Matrix conversation, not in `config.yaml` (except shared [external event sources](#shared-external-event-sources), which admins declare under `triggers.event_sources`).
Trigger records are stored in the primary runtime's [control state](https://docs.mindroom.chat/deployment/storage/#data-persistence) (`reactive_triggers.db` for reactive triggers, alongside direct trigger records and replay claims).
Agent workers and sandbox runners do not receive the control state path.

## Silent Wakes

Pass `silent=True` when creating a reactive or direct signed trigger, or toggle it with `triggers_write(action="update", trigger_id=..., silent=...)`.
The wake itself is hidden and sends no typing indicator.
Outside contact rooms, its reply starts collapsed in MindRoom Chat while the agent works.
Open it to see ordinary progress, including tool calls when enabled, or to use Stop.
As with [silent scheduled delivery](https://docs.mindroom.chat/scheduling/#silent-delivery), a successful run has nothing to report if its final response is blank or has `NO_REPLY` in any case alone on its last non-blank line.
If the reply has shown no finding or approval, the provisional reply is removed and the run leaves a room-readable audit instead, except in contact rooms.
Findings, failures, and approvals stay visible on the same reply, and messages sent explicitly by tools still post normally.
A visible reactive or direct trigger (including a callback) posts its wake in the conversation.
See [Automation Replies](https://docs.mindroom.chat/streaming/#automation-replies) for when progress is shown and what happens if the run has nothing to report.

`silent=True` cannot be combined with `new_thread=True`, even when that is the event source's default.
Set `target_thread_id="room"` to run on the room timeline, or name a fixed thread.
The wake itself does not reopen an existing thread; a visible report or approval can reopen it.
A silent GitHub event subscription can use the scoped `watch_pr` exception only when it targets a fixed thread.

## Draft-only delivery

Pass `draft_only=True` on a reactive or direct trigger to keep the wake visible and let the agent draft a reply without tools, including provider-hosted tools. Draft-only triggers reject `silent=True` and `reopen_on_fire=False`. If you omit `reopen_on_fire` when enabling draft-only mode, it defaults to `True`. If an existing target thread cannot be reopened, the trigger does not post the wake.

## Configuration

The `mindroom config init` starter and new hosted instances give Mind the `triggers` tool with `defer: true`.
The shared `static_runner` used by hosted instances cannot run `watch_script`, but other trigger actions work.
Add `triggers` (or its alias `external_trigger_manager`) to other agents that may create and manage triggers.

```yaml
agents:
  ops:
    display_name: Ops
    role: Watch rooms and external systems and report actionable changes.
    model: default
    rooms: [lobby]
    tools:
      - triggers: {defer: true}

triggers:
  enabled: true
  reactive_enabled: true
  max_triggers_per_owner: 20
  max_reactive_triggers_per_owner: 50
  max_fires_per_hour: 60
  admin_users:
    - "@admin:example.org"
  event_sources:
    github:
      kind: github
      secret_env: GITHUB_WEBHOOK_SECRET
      allowed_repos:
        - mindroom-ai/mindroom
      allowed_events:
        - pull_request
        - pull_request_review
        - pull_request_review_comment
        - issue_comment
        - check_run
        - check_suite
        - workflow_run
        - release
        - issues
        - push
      subscribers:
        - "@alice:example.org"
```

`triggers` is optional; every field has a default.

| Field | Type | Default | Valid values | Meaning |
| --- | --- | --- | --- | --- |
| `enabled` | bool | `true` | | Master switch. When `false`, every direct trigger, callback, and shared event-source endpoint answers not found, `callback_manager` refuses to mint callbacks, and reactive trigger delivery is disabled. |
| `reactive_enabled` | bool | `true` | | Enables or disables reactive triggers (`watch_room`, `watch_thread`, `watch_pr`, `watch_script`, `subscribe_event`) and `POST /api/event-sources/{source_id}` independently of direct signed triggers. |
| `default_replay_window_seconds` | int | `300` | 30 to 3600 | Signature age accepted by new direct signed triggers that do not set their own window. |
| `max_replay_window_seconds` | int | `3600` | 30 to 3600 | Cap on any direct trigger's replay window. |
| `default_max_body_bytes` | int | `65536` | 1024 to 262144 | Request body limit for new direct triggers that do not set their own. |
| `max_body_bytes` | int | `262144` | 1024 to 262144 | Cap on any direct trigger's body limit. |
| `max_triggers_per_owner` | int | `20` | 1 to 1000 | Direct trigger records one owner may hold, including unused, unexpired callbacks. |
| `callback_ttl_seconds` | int | `86400` (24 hours) | 60 to 2592000 | Lifetime of a newly minted callback, in seconds. |
| `max_reactive_triggers_per_owner` | int | `50` | 1 to 1000 | Maximum active (enabled, unexpired) reactive triggers per owner. |
| `max_fires_per_hour` | int | `60` | 1 to 600 | Cap on the per-rule `max_fires_per_hour` rate limit for reactive triggers. |
| `admin_users` | list of Matrix IDs | `[]` | | Trigger-only administrators. |
| `event_sources` | mapping | `{}` | Keys matching `^[A-Za-z0-9_-]{1,64}$` | Named [shared external event sources](#shared-external-event-sources) served at `POST /api/event-sources/{source_id}`. |
| `github_pr_polling_enabled` | bool | `true` | | Enables poll-only GitHub PR watches, including existing watches; webhook-backed watches still work when this is off. |
| `min_github_pr_poll_interval_seconds` | int | `60` | 30 to 3600 | Minimum interval in seconds for polled PR watches. |
| `max_github_pr_watches_per_owner` | int | `20` | 1 to 200 | Maximum active GitHub PR watches per owner, within `max_reactive_triggers_per_owner`. |
| `script_check_enabled` | bool | `true` | | Enables or disables scheduled `script_check` triggers (`watch_script`). |
| `min_script_check_poll_interval_seconds` | int | `60` | 30 to 3600 | Minimum allowed `poll_interval_seconds` for `script_check` triggers. |
| `max_script_checks_per_owner` | int | `10` | 1 to 200 | Maximum active `script_check` triggers one owner may hold (within `max_reactive_triggers_per_owner`). |
| `script_check_runtime` | str | `auto` | `auto`, `monty`, `worker` | Runtime for new or replaced `watch_script` code. |
| `script_check_timeout_seconds` | int | `30` | 5 to 120 | Maximum wall-clock runtime per `script_check` tick. |
| `script_check_allowed_tools` | list of str or null | `null` | Non-empty toolkit names when set | Optional toolkit allowlist restricting which toolkits `script_check` ticks may call (in addition to the built-in restricted toolkit blocklist). |

Each default must not exceed its matching cap.
Lowering the replay window, body size, or firing rate cap also limits existing triggers.
Lowering a per-owner watch limit restricts new or re-enabled watches without turning off active ones.

Top-level `administrators` and `admin_users` can list, enable, disable, rotate, and delete any owner's triggers, can subscribe to any configured event source, and can target other agents, teams, and rooms.
Only a trigger's owner can rotate the key of a direct trigger for a [personal agent](https://docs.mindroom.chat/personal-agents/), a created agent, or a team that includes one, because a new key signs events that run as that owner.
`admin_users` grants only this trigger authority, not wider administrator rights.
Both lists match canonical identities after `authorization.aliases` resolution.
Every trigger function needs a human requester, so agents and bot accounts get no trigger authority, even when listed.

To stop users from creating or modifying triggers without review, add a [tool approval](https://docs.mindroom.chat/tool-approval/) rule for `triggers_write` (and `triggers_read` if inspection should also require approval).
`watch_script` and `update` with `source` or `path` also follow `script_write` approval rules and cannot use timed auto-approval grants.

## Reactive Triggers

Reactive triggers run inside the primary runtime's unified pipeline:

1. **Source adapter** observes new Matrix room messages, `com.mindroom.thread.tags` state transitions, GitHub PR polls/webhooks, scheduled `script_check` ticks, or incoming shared external events.
2. **Deterministic filter** checks room, thread, sender aliases, regex pattern, tag transition, or structured event fields with zero LLM cost.
3. **Optional tool-less triage** evaluates plain-English criteria using a cheap classifier or model before waking any agent.
4. **Atomic SQLite claim** enforces `UNIQUE(trigger_id, dedupe_key)` idempotency, cooldown, hourly rate limit, expiry, and `once=True` disablement inside `<control_state>/reactive_triggers.db`.
5. **Owner-scoped dispatch** posts a Matrix message mentioning the target agent with the owner's `prompt` and the event wrapped in `<untrusted_event_data>` boundaries.

A non-match or failed triage creates neither a Matrix message nor an agent turn, and never consumes a `once=True` trigger.

### Watching a room (`action="watch_room"`)

`triggers_write(action="watch_room", ...)` watches new visible messages arriving in a Matrix room.
At creation, MindRoom records the room's current journal head so older history is never replayed.
Messages stamped as trigger-originated (`reactive_trigger` or `external_trigger`) are always skipped to prevent loops.
By default (`include_bots=False`), bot and agent messages are skipped; pass `include_bots=True` to watch other configured MindRoom agents (or allowed external bots) while unconditionally blocking messages from the trigger's own target agent (or any member of a target team).

| Argument | Default | Meaning |
| --- | --- | --- |
| `prompt` | required | Instruction delivered to the woken agent when the rule fires (max 4,000 chars). |
| `room_id` | current room | Watched Matrix room ID or configured room alias; the owner must be joined to it. |
| `thread_id` | none | Restrict matching to messages inside this thread root. |
| `senders` | any | Optional list of Matrix sender IDs (matched with `authorization.aliases`). |
| `pattern` | none | Optional case-insensitive regex (max 256 chars), evaluated with a strict search timeout over the first 4,096 characters. |
| `include_bots` | `false` | When `true`, allow messages from other configured MindRoom agents (once the owner's source-room membership and authorization pass) and authorized external bots; messages from the target agent or target team members and trigger-generated messages are always skipped. Avoid creating mutual `include_bots=true` rules between two agents that reply to each other (`max_fires_per_hour` and `cooldown_seconds` cap runaway loops if both fire). |
| `triage_instructions` | none | Optional plain-English criteria for [cheap tool-less triage](#cheap-tool-less-triage) (max 1,000 chars). |
| `triage_judgment` | `judgments.default` | Alias in [`judgments`](https://docs.mindroom.chat/configuration/judgments/#judgment-backends); requires `triage_instructions`. |
| `triage_threshold` | `0.8` | Minimum probability from `0` to `1` to fire; ignored by LLM backends. |
| `target_agent` | current agent | Agent or team to wake; non-admins may target only agents they are authorized to address in `target_room_id`. |
| `target_room_id` | current room | Room where the wake message is posted. |
| `target_thread_id` | `"origin"` in watched room, else timeline | Fixed thread root ID, `"origin"` to reply in the triggering message's thread/root, or omitted. When `new_thread=False` and `target_thread_id` is omitted, `watch_room` defaults to `"origin"` if targeting the watched room, or the room timeline if targeting another room. |
| `new_thread` | `false` | Open a fresh thread per firing (or per `thread_key`); mutually exclusive with `target_thread_id`. |
| `thread_key` | none | Optional grouping key (requires `new_thread=True`) so repeated firings reuse one thread. |
| `once` | `false` | Disable the trigger automatically after one firing. |
| `max_fires_per_hour` | `10` | Per-rule hourly cap, bounded by `triggers.max_fires_per_hour`. |
| `cooldown_seconds` | `0` | Minimum seconds between consecutive firings. |
| `expires_in_hours` | none | Optional lifetime in hours (positive, up to `8760`). |
| `trigger_id` | auto (`tr_<12 hex>`) | Optional custom ID matching `^[A-Za-z0-9_-]{1,64}$`. |
| `description` | `""` | Human-readable purpose. |

### Watching a thread tag (`action="watch_thread"`)

`triggers_write(action="watch_thread", ...)` watches a thread's `com.mindroom.thread.tags` state event—for example, waking an agent in thread B as soon as thread A is marked `resolved`.

At creation, MindRoom reads the thread's current tag state into a checkpoint without firing.
If the tag is already in the requested state (`transition="added"` when already present, or `"removed"` when already absent), `watch_thread` succeeds, reports `already_in_state: true`, and fires only on a future transition.
Live tag updates fire immediately, and offline transitions that remain in the new state are reconciled on startup without double-firing.

| Argument | Default | Meaning |
| --- | --- | --- |
| `prompt` | required | Instruction delivered to the woken agent when the transition occurs. |
| `tag` | `"resolved"` | Tag name to watch in `com.mindroom.thread.tags`. |
| `transition` | `"added"` | `"added"` (`absent -> present`) or `"removed"` (`present -> absent`). |
| `room_id` | current room | Watched Matrix room containing the thread. |
| `thread_id` | current thread | Watched thread root event ID (required if called outside a thread). |
| `target_agent` | current agent | Agent or team to wake. |
| `target_room_id` | current room | Room where the wake message is posted. |
| `target_thread_id` | none | Fixed thread root ID to post into (mutually exclusive with `new_thread`). |
| `new_thread` | `false` | Open a fresh thread (or reuse `thread_key`). |
| `thread_key` | none | Optional grouping key (requires `new_thread=True`). |
| `once` | `true` | Disable automatically after one firing. |
| `max_fires_per_hour` | `10` | Per-rule hourly cap, bounded by `triggers.max_fires_per_hour`. |
| `cooldown_seconds` | `0` | Minimum seconds between consecutive firings. |
| `expires_in_hours` | none | Optional lifetime in hours (positive, up to `8760`). |
| `trigger_id` | auto (`tr_<12 hex>`) | Optional custom ID matching `^[A-Za-z0-9_-]{1,64}$`. |
| `description` | `""` | Human-readable purpose. |

### Subscribing to shared event sources (`action="subscribe_event"`)

`triggers_write(action="subscribe_event", ...)` attaches a reactive trigger to a named source configured under `triggers.event_sources` (such as GitHub PR merges, generic HMAC-SHA256 webhooks, or shared Ed25519 fan-out events). Call `triggers_read(action="list")` to discover which event sources you are authorized to subscribe to.
The requester must be listed in that source's `subscribers` (or be a trigger/platform administrator), and `kind` and `match` are validated against the source's `allowed_events`, `allowed_repos`, or `allowed_kinds`.

| Argument | Default | Meaning |
| --- | --- | --- |
| `source_id` | required | Key under `triggers.event_sources`. |
| `kind` | required | Normalized event kind to match (for example `"pull_request.merged"`, `"push"`, or a custom Ed25519 `kind`). |
| `prompt` | required | Instruction delivered to the woken agent when the event matches. |
| `match` | none | Optional dictionary of exact equality checks (`str`, `int`, or `bool`) against structured `event.data` fields (for example `{"repo": "mindroom-ai/mindroom", "number": 4198}`). Supports dotted keys for nested objects. |
| `triage_instructions` | none | Optional plain-English criteria for [cheap tool-less triage](#cheap-tool-less-triage). |
| `triage_judgment` | `judgments.default` | Alias in [`judgments`](https://docs.mindroom.chat/configuration/judgments/#judgment-backends); requires `triage_instructions`. |
| `triage_threshold` | `0.8` | Minimum probability from `0` to `1` to fire; ignored by LLM backends. |
| `target_agent` | current agent | Agent or team to wake. |
| `target_room_id` | current room | Room where the wake message is posted. |
| `target_thread_id` | none | Fixed thread root ID to post into (mutually exclusive with `new_thread`). |
| `new_thread` | `false` | Open a fresh thread (or reuse `thread_key`). |
| `thread_key` | none | Optional grouping key (requires `new_thread=True`). |
| `once` | `true` | Disable automatically after one firing. |
| `max_fires_per_hour` | `10` | Per-rule hourly cap, bounded by `triggers.max_fires_per_hour`. |
| `cooldown_seconds` | `0` | Minimum seconds between consecutive firings. |
| `expires_in_hours` | none | Optional lifetime in hours (positive, up to `8760`). |
| `trigger_id` | auto (`tr_<12 hex>`) | Optional custom ID matching `^[A-Za-z0-9_-]{1,64}$`. |
| `description` | `""` | Human-readable purpose. |

### Scheduled Python checks (`action="watch_script"`)

Use a [shared event source](#shared-external-event-sources) if the system can notify MindRoom instead of needing to be polled.
`triggers_write(action="watch_script", ...)` schedules a short Python `check()` that can call permitted tools and keep JSON `state` across checks and restarts.
For a continuous stream or socket connection, use a [background script](https://docs.mindroom.chat/tools/background-scripts/) instead.
When `check()` returns `None`, updated `state` is saved and **zero LLM tokens** are spent; when `check()` returns a `dict`, it enters the reactive trigger pipeline (optional cheap triage, deduplication, rate limits, cooldown, expiry, `once`, and `reopen_on_fire`).
See [Code Mode](https://docs.mindroom.chat/tools/code-mode/#choose-the-right-python-mode) for a comparison of all Python execution modes.

Set `triggers.script_check_runtime` to choose how new or replaced checks run.

- `auto`: keeps CPython on dedicated Docker or Kubernetes workers; otherwise tries Monty and uses CPython only if the source cannot load in Monty and existing placement permits CPython.
- `monty`: uses the Python subset from the `python-sandbox` extra on Linux and macOS, without a dedicated worker for the check itself.
- `worker`: uses CPython on a supported dedicated worker, or in Linux local mode when `defaults.allow_shell_without_worker: true` or explicit local mode permits it.

Monty checks cannot access the host filesystem or network directly; use permitted `tool()` calls instead.
The runtime is saved when the watch is created or its code is replaced and never changed during a tick; existing watches without a saved runtime keep using CPython.

`watch_script` reports the second consecutive poll failure; [`watch_pr`](#watching-github-pull-requests-actionwatch_pr) posts a passive notice on the first.
For a deterministic script failure, MindRoom can wake the executing agent if it is also the target, the rooms match, and the target is not draft-only.
The agent may diagnose the redacted error and propose a fix or disablement, but cannot edit the trigger; confirm the proposal in a human reply.
After two such wakes without a successful tick (including across edits and re-enables), further failures produce passive notices.
Transient failures are always passive, and the next successful poll reports recovery and restores the wake budget.
Health messages don't reopen threads or count as firings, and deferred checks, access denials, and GitHub rate limits don't start or end a failure streak.

```python
def check():
    page = json.loads(tool("gmail", "gmail_read", action="search_emails", query="from:alice is:unread"))
    msgs = page["emails"]
    seen = set(state.get("seen_ids", []))
    new = [m["id"] for m in msgs if m["id"] not in seen]
    state.set("seen_ids", [m["id"] for m in msgs])
    return {"items": new} if new else None  # None = 0 LLM tokens
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `prompt` | required | Instruction delivered to the woken agent when `check()` returns an event dict (max 4,000 chars). |
| `source` | none | Inline Python source defining top-level synchronous `def check():` (mutually exclusive with `path`; UTF-8, max 64 KiB). |
| `path` | none | Workspace file path to snapshot once at create time (mutually exclusive with `source`; max 64 KiB, never re-read from disk on ticks). |
| `poll_interval_seconds` | `300` | Seconds between ticks, clamped to `[triggers.min_script_check_poll_interval_seconds, 86400]`. |
| `triage_instructions` | none | Optional plain-English criteria for [cheap tool-less triage](#cheap-tool-less-triage) (max 1,000 chars). |
| `triage_judgment` | `judgments.default` | Alias in [`judgments`](https://docs.mindroom.chat/configuration/judgments/#judgment-backends); requires `triage_instructions`. |
| `triage_threshold` | `0.8` | Minimum probability from `0` to `1` to fire; ignored by LLM backends. |
| `target_agent` | current agent | Agent or team to wake (does not change which agent's credentials run `check()`). |
| `target_room_id` | current room | Room where the wake message is posted. |
| `target_thread_id` | current thread in current room, else timeline | Fixed thread root ID, `"room"` for the current room timeline, or omitted (mutually exclusive with `new_thread`). |
| `new_thread` | `false` | Open a fresh thread per firing (or per `thread_key`). |
| `thread_key` | none | Optional grouping key (requires `new_thread=True`). |
| `reopen_on_fire` | `false` | When `true`, removes the `resolved` thread tag before delivering the wake message; ignored on silent wakes. |
| `once` | `false` | Disable automatically after one firing. |
| `max_fires_per_hour` | `10` | Per-rule hourly cap, bounded by `triggers.max_fires_per_hour`. |
| `cooldown_seconds` | `0` | Minimum seconds between consecutive firings. |
| `expires_in_hours` | none | Optional lifetime in hours (positive, up to `8760`). |
| `trigger_id` | auto (`tr_<12 hex>`) | Optional custom ID matching `^[A-Za-z0-9_-]{1,64}$`. |
| `description` | `""` | Human-readable purpose. |

#### Common use cases

Users normally describe what they want in plain language in chat and let the agent author the `check()` function and call `triggers_write(action="watch_script", ...)`:

- **Email watching + cheap triage (`gmail`):** *"Whenever I get an unread email from my accountant or about an invoice, summarize it and draft a reply."* The check polls `tool("gmail", "gmail_read", action="search_emails", query=...)`, tracks `seen_ids` in `state` so idle ticks cost zero LLM tokens, and optionally attaches `triage_instructions` + a cheap `triage_judgment` to filter out noise before waking the main agent. Write tools configured to require approval under `tool_approval` (such as `gmail_send`) stay blocked inside the background tick, while the woken turn can still ask you to approve sending a reply.
- **Web page, price, or availability monitoring (`website`):** *"Check this booking or product page every 5 minutes and wake me only when it changes."* Hash or extract the target text from `tool("website", "website_read_url", url=...)`, compare against `state.get("last_hash")`, return `None` when unchanged, and pair with `once=True` or `cooldown_seconds`.
- **Smart home threshold alerts (`homeassistant`):** *"Alert me if the garage door stays open for more than 15 minutes."* Read `tool("homeassistant", "homeassistant_read", action="get_state", entity_id="cover.garage_door")`, compare Home Assistant's `last_changed` timestamp against the current UTC time, and track `alerted_for` in `state` so each open event alerts once:

  ```python
  from datetime import datetime, timezone


  def check():
      reading = json.loads(tool("homeassistant", "homeassistant_read", action="get_state", entity_id="cover.garage_door"))
      if reading.get("state") != "open" or not reading.get("last_changed"):
          return None
      last_changed = reading["last_changed"]
      opened_at = datetime.fromisoformat(last_changed.replace("Z", "+00:00"))
      minutes_open = (datetime.now(timezone.utc) - opened_at).total_seconds() / 60
      if minutes_open < 15 or state.get("alerted_for") == last_changed:
          return None
      state.set("alerted_for", last_changed)
      return {"title": "Garage door open >15m", "data": {"minutes_open": round(minutes_open, 1)}}
  ```

- **Ops, database, GitHub, calendar, and finance checks (`postgres`, `github`, `google_calendar`, `yfinance`):** Poll read-only SQL queue depth (`tool("postgres", "postgres_run_query", ...)`), GitHub issue searches (`tool("github", "github_read_issues_prs", action="search_issues_and_prs", ...)`), upcoming calendar changes (`tool("google_calendar", "google_calendar_read", ...)`), or price thresholds (`tool("yfinance", "yfinance_get", action="stock_price", ...)`), returning `None` until a threshold or diff triggers.
- **Cross-agent wakeups & thread workflows:** Any `watch_script` runs with the authoring agent's credentials, but can wake a different agent or team (`target_agent`), post into a fresh thread (`new_thread=True`, optional `thread_key`), or reopen a resolved thread (`reopen_on_fire=True`).

#### `check()` authoring contract

- **Entry point:** Provide exactly one of `source` or `path` (`<= 64 KiB` UTF-8). The module must parse cleanly and define a top-level synchronous `def check():` taking no required or positional arguments (`async def check()` is rejected). Creation and code replacement catch undefined names such as misspelled variables or missing imports.
- **Pre-bound globals:**
  - `tool(toolkit_name, function_name, **arguments)` or `tool("toolkit.function", **arguments)` invokes an owner-scoped MindRoom tool through the normal tool policy.
    Calls during module import/load outside `check()` are rejected.
  - `json` is pre-imported; use `json.loads(...)` for tools that return JSON strings, as in Code Mode.
  - `state` is dict-like and persists a strict finite-JSON object (`<= 32 KiB` UTF-8, string keys) across ticks.
    Inside `check()`, use `state[key] = value`, `state.update(...)`, or `state.setdefault("seen", []).append(item)`; edits to nested lists and dicts also persist.
    Module-load writes are rejected, and nested values read during module load are copies.
    Iterate over `state.keys()` in either runtime.
    In Monty, use `len(state.keys())` for size and `if state.keys():` to check for a non-empty state.
    Use `state.copy()` instead of `dict(state)`, and `state.pop(key)` or `state.delete(key)` instead of `del state[key]`.
  - `agent(...)` is blocked and raises `RuntimeError`; return a `dict` from `check()` to wake the target agent (or attach optional cheap triage).
- **Return values:**
  - `None` — quiet tick (**0 LLM tokens**); commits any updated `state`.
  - `dict` — emits one event with fixed `kind="script_check.match"` (strict finite JSON, `<= 64 KiB` serialized) and commits updated `state`.
    Five optional envelope keys are reserved in every returned dict and must be strings or `None`: `title` (`<= 500` chars), `summary` (`<= 2,000` chars), `text` (`<= 8,000` chars), `actor` (`<= 256` chars), and `dedupe_key` (`<= 256` chars).
    If `dedupe_key` is a string, it must be non-blank and is hashed into a stable deduplication ID across ticks.
    Without extra keys, optional `data` supplies `event.data` and must be a dict (or `None` for empty data); with extra keys, `event.data` keeps those keys and `data` (if present) as-is.
  - Any other return type (`bool`, `int`, `str`, `list`) or uncaught exception fails the tick without committing `state` and applies exponential backoff (capped at 1 hour).

#### Guardrails and security

- **Authoring authority:** `triggers` stays `executes_code=False`. Creating a `watch_script` trigger requires `triggers.enabled`, `reactive_enabled`, and `script_check_enabled`, an agent configured with `triggers` plus `script` or `workflow`, a direct-agent Matrix room turn (refusing team-transport authoring, unattended automation including router-relayed scheduled turns, event-source watch turns, tool-filtered turns, and personas without `script`/`workflow`; targeting a team via `target_agent` is still supported), and supported placement for the chosen runtime. An agent relying on `workflow` without `script` is refused (`workflow_approval_required`) whenever `workflow_write(action="start")` may require approval (grant `script` or allow unapproved `workflow_write` launch).
- **Non-interactive fail-closed tick execution:** Each tick rechecks policy, placement, executing-agent capability, and owner authorization in the source room. Ticks are bounded by `script_check_timeout_seconds`, with at most 4 concurrent ticks globally, 1 per owner, and 1 per trigger.
  Ready checks can run during startup room setup, but delivery of any resulting firings waits for setup to finish.
  Each tick requires the source agent to have completed its first Matrix sync and MindRoom to confirm that the agent should [stay in the source room](https://docs.mindroom.chat/rooms/#room-management); an admin force-join alone isn't enough.
  If the source room can't be confirmed, MindRoom defers the tick rather than counting it as a script failure.
  Both runtimes enforce a restricted-toolkit blocklist (blocking `triggers`, `script`, `workflow`, `delegate`, `terminal`, `desktop`, `scheduler`, `browser`, `browser_mcp`, `config_manager`, `oauth_connections`, `callback_manager`, `shared_directories`, and other sensitive toolkits) plus optional `triggers.script_check_allowed_tools`.
  Any tool call requiring live `tool_approval` or `ToolGate.CONFIRM` is denied immediately without posting Matrix approval cards or honoring transient `!auto_approve` windows.
  Any policy-, hook-, or approval-denied tool call fails the tick (`tool_denied` / `approval_required`) without committing `state` or firing even if caught inside `check()`.
  If an approval script fails to evaluate, the tick also fails closed without committing `state` or firing, but records `approval_evaluation_failed` without automatically waking the agent.
- **Private checkpoint storage and redaction:** Snapshotted source (`source_utf8`), captured execution identity (`identity_json`), and persisted `state_json` are stored only in the primary-only `script_check_checkpoints` table inside `<control_state>/reactive_triggers.db` and never returned by `triggers_read(action="list")`, `/api/rooms/{room_id}/triggers`, or `GET /api/client/triggers`. Replacing code or disabling and re-enabling preserves `state` and the auto-wake budget but clears the active error streak.
- **Worker requirements:** CPython on Docker needs `MINDROOM_SCRIPT_GATEWAY_URL` or `MINDROOM_PUBLIC_URL`; Kubernetes needs an isolated gateway (`MINDROOM_SCRIPT_GATEWAY_ISOLATED=true` plus `MINDROOM_SCRIPT_GATEWAY_URL`).
  CPython on workers does not support the shared `static_runner` backend or `private.per: user` agents.
- **Tick health:** Only the owner can see the last run time, consecutive errors, `last_error_code`, and the bounded, redacted `last_error_message` (when available) in `triggers_read` (`list` or `test`) and the room/client trigger listings.

### Cheap tool-less triage

When `triage_instructions` is set on `watch_room`, `subscribe_event`, or `watch_script`, MindRoom checks whether the event meets those instructions before firing the rule.
Set `triage_judgment` to a named [judgment backend](https://docs.mindroom.chat/configuration/judgments/#judgment-backends), or omit it on creation to use `judgments.default`.
A backend must exist to enable triage; `"disabled"` is not accepted.

Event content is placed inside explicit untrusted-data boundaries.
Triage is **strictly tool-less** and **fail-closed**: only a `True` decision can fire the trigger.
A `False` decision, a `None` result (abstention), or a permanent error (such as missing credentials, an invalid request, a safeguard refusal, a non-retryable HTTP 4xx, or a configuration error) drops the candidate immediately as `triaged_no`.
Transient failures such as timeouts, rate limits, capacity exhaustion, and temporary provider or transport errors leave the candidate pending and retry with exponential backoff. If the retry limit is reached, the firing is marked `failed`.
Neither path increments `fire_count` or consumes `once=True`.
If the selected alias is removed, including `default` for a rule that inherits it, triage fails closed with `unknown_judgment`; restore the alias or choose another one.

### Rate limits, cooldown, and expiry

- **`once`**: disables the rule atomically inside the SQLite claim transaction so retries or concurrent events cannot double-fire.
- **`max_fires_per_hour`**: counts `claimed` and `delivered` firings over the trailing hour; capped by `triggers.max_fires_per_hour`.
- **`cooldown_seconds`**: minimum elapsed time since `last_fired_at` before the next claim succeeds.
- **`expires_in_hours`**: sets an absolute Unix expiry timestamp after which the rule stops matching and firing.
- Disabled and expired rules do not count toward the active trigger cap, but making them active again requires a free slot.
- Finished firing records older than 30 days are pruned periodically.
- Consumed one-shot rules, closed PR watches, and expired rules are eligible for periodic pruning after 30 days of retirement, once their firing history has aged out.
- Manually disabled rules are kept.

## Shared External Event Sources

Admins can configure shared inbound event sources under `triggers.event_sources` so one webhook or signed emitter can fan out to multiple subscribed reactive triggers.

Every configured source is served at:

```text
POST /api/event-sources/{source_id}
```

For an authenticated delivery within the source's allowlists, MindRoom fans out the event to all enabled, unexpired, authorized matching rules and returns `202 Accepted`:

```json
{
  "accepted": true,
  "source_id": "github",
  "event_id": "delivery-123",
  "matched_rules": 2
}
```

See [Event source responses](#event-source-responses) for out-of-scope responses with `ignored`.

Verification authenticates the producer only.
At both `subscribe_event` creation and event fan-out, MindRoom checks that each rule's owner is listed in `subscribers` (or is an administrator) and enforces the source's allowlists.

### GitHub webhooks (`kind: github`)

Configure a GitHub webhook source with an HMAC-SHA256 secret stored in an environment variable (`secret_env` holds only the variable name, never the secret itself):

```yaml
triggers:
  event_sources:
    github:
      kind: github
      secret_env: GITHUB_WEBHOOK_SECRET
      allowed_repos:
        - mindroom-ai/mindroom
      allowed_events:
        - pull_request
        - pull_request_review
        - pull_request_review_comment
        - issue_comment
        - check_run
        - check_suite
        - workflow_run
        - release
        - issues
        - push
      subscribers:
        - "@alice:example.org"
      max_body_bytes: 262144
```

Subscribe to the same events in GitHub's webhook delivery settings; `allowed_events` only controls what MindRoom accepts.

| Field | Default | Valid values | Meaning |
| --- | --- | --- | --- |
| `kind` | `"github"` | `"github"` | Selects GitHub HMAC-SHA256 webhook verification and normalization. |
| `secret_env` | required | `^[A-Z_][A-Z0-9_]*$` | Environment variable name holding the GitHub webhook secret. |
| `allowed_repos` | required | Non-empty list of `owner/repo` | Fail-closed allowlist of repositories accepted by this source. |
| `allowed_events` | `["pull_request", "pull_request_review", "pull_request_review_comment", "issue_comment", "check_run", "check_suite", "workflow_run", "release", "issues", "push"]` | Non-empty GitHub `X-GitHub-Event` names | Allowlisted GitHub webhook event types. |
| `subscribers` | `[]` | Matrix user IDs | Non-admin users allowed to subscribe rules to this source. |
| `max_body_bytes` | `262144` | 1024 to 1048576 | Maximum accepted webhook body size in bytes. |

MindRoom verifies `X-Hub-Signature-256` with `hmac.compare_digest`, requires non-empty `X-GitHub-Delivery` (used as `event_id`) and `X-GitHub-Event` headers, checks `repository.full_name` case-insensitively against `allowed_repos`, and normalizes `event.data["repo"]` to the canonical spelling from `allowed_repos`.

Normalized GitHub events:

- **`pull_request`**: `kind = "pull_request.merged"` when `action == "closed"` and `pull_request.merged` is `true`, otherwise `pull_request.<action>`. Structured `data`: `repo`, `number`, `action`, `merged`, `branch`, `base_branch`, `author`, `sha`, `url`.
- **`pull_request_review`**, **`issues`**, **`release`**, **`check_suite`**: `kind = "<event>.<action>"` with structured `repo`, identifiers (`number`/`tag`/`id`), `action`, `author`, `state`/`conclusion`, and `url`.
- **`issue_comment`**: `kind = "issue_comment.<action>"` with structured `repo`, `number`, `action`, `author`, `comment_id`, `is_pull_request` (a boolean distinguishing PR conversation comments from issue comments), and `url`.
- **`pull_request_review_comment`**: `kind = "pull_request_review_comment.<action>"` with structured `repo`, `number`, `action`, `author`, `comment_id`, `review_id` (if present), `path` (the file under review), and `url`.
- **`check_run`**: `kind = "check_run.<action>"` with structured `repo`, `id`, `action`, `status`, `conclusion`, `branch`, `sha`, `check_suite_id`, `number`, and `url`.
  The `number` is the first associated PR number listed in the delivery, if any; GitHub may leave `pull_requests` empty for fork PRs.
  The untrusted `title` carries the check name, falling back to `output.title`.
  The untrusted `summary` carries `output.summary`, falling back to `output.title` when a check name is present.
  To wake only on specific check names, put that condition in `triage_instructions`.
- **`workflow_run`**: `kind = "workflow_run.<action>"` with structured `repo`, `id`, `action`, `workflow` (the workflow file path, such as `.github/workflows/deploy.yml`), `event` (what started the run, such as `workflow_dispatch` or `push`), `status`, `conclusion`, `branch`, `sha`, `run_number`, `actor`, and `url`. The run name is free text that a commit message or PR title can set, so it is the event's `title`; to wake only on some runs of one workflow by their name, such as one service's deploys, put that condition in `triage_instructions`.
- **`push`**: `kind = "push"` with structured `repo`, `ref`, `branch`, `after`, `pusher`, `url`.

Attacker-controlled free text (such as PR titles and bodies) is isolated in `title` and `summary` as untrusted data and is never placed into structured `match` keys.

!!! note "GitHub header-only replay properties"
    GitHub's webhook protocol computes `X-Hub-Signature-256` over the raw HTTP body only; it does not sign `X-GitHub-Delivery` or `X-GitHub-Event`, and it does not include a request timestamp or nonce.
    MindRoom uses `X-GitHub-Delivery` as each rule's `dedupe_key` (retained in SQLite until finished firings are pruned after 30 days), which deduplicates genuine GitHub redeliveries.
    Because headers and timestamps are unsigned by GitHub, keep the webhook endpoint behind TLS and keep the webhook secret private so an eavesdropper cannot replay a captured body under a fabricated `X-GitHub-Delivery` header.

### Generic HMAC-SHA256 webhooks (`kind: hmac`)

Configure a generic HMAC-SHA256 source for any webhook provider that signs the raw request body with a shared secret (such as Linear, custom services, or internal alert relays):

```yaml
triggers:
  event_sources:
    linear:
      kind: hmac
      secret_env: LINEAR_WEBHOOK_SECRET
      signature_header: Linear-Signature
      signature_prefix: ""
      kind_field: type
      event_id_header: Linear-Delivery
      allowed_kinds:
        - Issue
        - Comment
      subscribers:
        - "@alice:example.org"
      max_body_bytes: 262144
```

| Field | Default | Valid values | Meaning |
| --- | --- | --- | --- |
| `kind` | `"hmac"` | `"hmac"` | Selects generic HMAC-SHA256 webhook verification and normalization. |
| `secret_env` | required | `^[A-Z_][A-Z0-9_]*$` | Environment variable name holding the shared HMAC secret. |
| `signature_header` | `"X-Webhook-Signature-256"` | Valid ASCII HTTP header name | Header carrying the HMAC-SHA256 digest (matched case-insensitively). |
| `signature_prefix` | `"sha256="` | Any string (`""` for bare hex) | Prefix stripped before comparing the lowercase hex digest. |
| `kind_header` | none | Valid ASCII HTTP header name | Optional header holding the event `kind` (takes precedence over `kind_field`). |
| `kind_field` | `"kind"` | Non-empty JSON key or dot-path | JSON string field used as `kind` when `kind_header` is unset. |
| `event_id_header` | none | Valid ASCII HTTP header name | Optional header used as deduplication `event_id`; falls back to payload `event_id`/`id` or `sha256:<body-hash>`. |
| `allowed_kinds` | `[]` (any) | Non-empty strings | Optional allowlist of accepted `kind` values. |
| `subscribers` | `[]` | Matrix user IDs | Non-admin users allowed to subscribe rules to this source. |
| `max_body_bytes` | `262144` | 1024 to 1048576 | Maximum accepted webhook body size in bytes. |

Verified HMAC webhooks populate `event.data` with the parsed JSON object and extract optional string `actor`, `title`, `summary`, and `text` fields when present.

!!! note "HMAC headers are unsigned"
    Generic HMAC-SHA256 verification signs only the raw HTTP request body, not HTTP headers such as `kind_header` or `event_id_header`.
    For replay-sensitive sources, prefer `kind_field` and a body-level `event_id` (or `id`) field so event classification and deduplication are bound to the signed payload, and keep the endpoint behind TLS with a private shared secret.

### Shared Ed25519 fan-out (`kind: ed25519`)

Configure a shared Ed25519 source when one trusted watcher emits structured events that multiple users or rules should subscribe to:

```yaml
triggers:
  event_sources:
    ci:
      kind: ed25519
      public_key: "BASE64_OR_OPENSSH_ED25519_PUBLIC_KEY"
      key_id: "ci-main"
      allowed_kinds:
        - deploy.finished
        - build.failed
      subscribers:
        - "@alice:example.org"
      replay_window_seconds: 300
      max_body_bytes: 65536
```

| Field | Default | Valid values | Meaning |
| --- | --- | --- | --- |
| `kind` | `"ed25519"` | `"ed25519"` | Selects Ed25519 signature verification and nonce replay checks. |
| `public_key` | required | Raw base64, OpenSSH `ssh-ed25519`, or PEM | Ed25519 public key used to verify requests. |
| `key_id` | `"default"` | 1 to 128 chars | Expected `X-MindRoom-Trigger-Key-Id` value. |
| `allowed_kinds` | `[]` (any) | Event `kind` strings | Optional allowlist of accepted `kind` values. |
| `subscribers` | `[]` | Matrix user IDs | Non-admin users allowed to subscribe rules to this source. |
| `replay_window_seconds` | `300` | 30 to 3600 | Maximum accepted signature age in seconds. |
| `max_body_bytes` | `65536` | 1024 to 262144 | Maximum accepted request body size in bytes. |

Senders use the same `MINDROOM-TRIGGER-V1` signature format and JSON payload shape as [direct signed triggers](#sending-events), signing the request path `/api/event-sources/<source_id>`.

!!! tip "Always set `event_id` for Ed25519 fan-out"
    Include a deterministic `event_id` in every JSON payload sent to a shared Ed25519 event source (for example a CI job ID or upstream event ID).
    If `event_id` is omitted, MindRoom falls back to `X-MindRoom-Trigger-Nonce` as the rule `dedupe_key`.
    Because retries must be signed with a fresh nonce, omitting `event_id` means retried deliveries will not deduplicate across subscribed rules.

### Event source responses

| Status | Cause |
| --- | --- |
| `202` | In-scope event processed (`matched_rules` may be `0` if no rule matched or all matching rules already saw `event_id`), or authenticated out-of-scope delivery acknowledged with `matched_rules: 0` and `ignored` set to `event_not_allowed`, `repository_missing`, or `repository_not_allowed`. |
| `400` | Malformed webhook JSON, missing or malformed required headers or fields, or oversized `event_id`. |
| `401` | Invalid GitHub/`hmac` HMAC-SHA256 signature or invalid/expired Ed25519 signature. |
| `404` | Unknown `source_id`, or `triggers.enabled` / `reactive_enabled` is `false`. |
| `409` | Reused Ed25519 signature nonce. |
| `413` | Request body exceeds the source's `max_body_bytes`. |
| `422` | Invalid Ed25519 payload, including a missing or empty `message`. |
| `503` | Webhook secret env var missing/empty, configuration unavailable, or replay/reactive trigger store unavailable. |

MindRoom acknowledges authenticated deliveries outside `allowed_events`, `allowed_repos`, or `allowed_kinds`, and GitHub deliveries without a `repository` (such as organization-level events), with `202` and fires no rules, so senders such as GitHub organization webhooks do not record failed deliveries.

## Signed Trigger Setup Flow

For a dedicated single-target watcher that posts directly to `/api/triggers/<trigger_id>`:

1. Generate a signing key where the watcher runs.

   ```bash
   mindroom trigger keygen --private-key-file /etc/mindroom/triggers/campground.key
   ```

   The command prints `private_key`, `public_key`, and `public_key_fingerprint`.
   Keep the private key only in the watcher runtime.

2. In a Matrix conversation with the agent, give it the printed `public_key` and ask it to call `triggers_write(action="create", ...)`.

   ```json
   {
     "action": "create",
     "trigger_id": "campground",
     "public_key": "BASE64_PUBLIC_KEY_FROM_KEYGEN",
     "key_id": "campground-main",
     "description": "Campground availability watcher",
     "allowed_kinds": ["campground.availability"],
     "replay_window_seconds": 300,
     "max_body_bytes": 65536
   }
   ```

   The tool returns the endpoint path `/api/triggers/<trigger_id>` and the public key fingerprint, never key material.

3. Have the watcher send events with `mindroom trigger send` and the same `key_id`, as shown in [Sending Events](#sending-events).

### `action="create"` arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| `trigger_id` | required outside shared rooms | Endpoint name; ASCII letters, digits, `_`, and `-` only. Omit in shared rooms to let the server generate it. |
| `public_key` | required | Ed25519 public key as raw base64, an OpenSSH `ssh-ed25519 ...` line, or PEM. |
| `key_id` | `default` | Key ID the sender must present. |
| `description` | `""` | Human-readable purpose. |
| `target_agent` | current agent | Agent or team to wake; only administrators can choose another. |
| `target_room_id` | current room | Room to post in; only administrators can choose another. |
| `target_thread_id` | current thread (in current room) | Post every delivery into this existing thread, or pass `"room"` to explicitly post to the room's main timeline. |
| `new_thread` | `false` | Post each delivery as a new room-level message so the agent answers in a fresh thread with a fresh session. |
| `reopen_on_fire` | `false` | Automatically clear the `resolved` tag on a fixed target thread before delivering a trigger firing; ignored on silent wakes. |
| `allowed_kinds` | any | Accepted `kind` values; others are rejected. |
| `replay_window_seconds` | policy default | Maximum signature age, capped by policy. |
| `max_body_bytes` | policy default | Request body limit, capped by policy. |
| `heartbeat_interval_seconds` | off | Expected seconds (30–604800) between signed heartbeats or deliveries; reusable triggers only. |

`target_thread_id` and `new_thread` are mutually exclusive.
When `target_thread_id` is omitted and the target room is the current room, deliveries default to the current thread (or the room's main timeline when called outside a thread).
Pass `target_thread_id="room"` to force room-timeline delivery from inside a thread.

The requester who asks for the trigger becomes its owner and must be a human user, not a bot account.
An administrator who creates a trigger for another agent or room still owns it.
Shared agents and teams can only be targeted in rooms already configured for them.
A [private agent](https://docs.mindroom.chat/configuration/agents/#private-instances), [personal agent](https://docs.mindroom.chat/personal-agents/), or [created agent](https://docs.mindroom.chat/personal-agents/#created-agents-and-self-updates) creating its own trigger may also target its current room when no agent or team lists that room in `rooms`, such as a personal room.
Triggers never create rooms or make agents join rooms.

### Managing, inspecting, and testing triggers

`triggers_read(action=...)` and `triggers_write(action=...)` provide lifecycle, observability, and testing actions available to the trigger owner (and administrators where noted below; `update` is owner-only).

Both tools apply shared-room scoping in multi-user rooms. It also applies on shared-scope workers and in public, world-readable, or Space-joinable (`restricted` or `knock_restricted`) rooms, even with only one human present. Callers (including administrators) are limited to their own triggers in the current room and agent. `list` omits the global event-source catalog. Omit `trigger_id` on creation; the server generates it.

Private event watches that pause when their target room stops being private can still be managed by their owner from an unscoped DM or through the room-triggers API (`/api/rooms/{room_id}/triggers`).

- `triggers_read(action="list", include_disabled=True)` lists direct and reactive triggers. Outside scoped contexts, administrators can also list other owners' non-private triggers, but never their saved-private rules. `event_sources` shows metadata for sources the requester may subscribe to (never secrets or keys).
- `triggers_write(action="update", trigger_id=..., ...)` is **owner-only** and updates a reactive trigger in place (`prompt`, `description`, `pattern`, `senders`, `include_bots`, `match`, `poll_interval_seconds`, `triage_*`, `cooldown_seconds`, `max_fires_per_hour`, `expires_in_hours`, `reopen_on_fire`, `once`, `enabled`) while preserving `rule_uid`, `fire_count`, `last_fired_at`, room cursors, thread checkpoints, and thread-key bindings. For `watch_script` triggers, pass either `source` or `path` to replace the script in place during a direct human turn with the executing agent in the source room. Administrators can use `set_enabled` or `delete`, not edit another owner's rule. Pass `pattern=""` to clear the pattern, `senders=[]` to clear sender filtering, or omit (`None`) to keep existing values.
  Pass `triage_judgment=""` to use `judgments.default` again, or `triage_instructions=""` by itself to turn off triage.
- On a direct trigger, its owner can use `triggers_write(action="update", trigger_id=..., heartbeat_interval_seconds=...)` to change the interval or pass `0` to turn off monitoring.
- `triggers_write(action="set_enabled", trigger_id=..., enabled=False)` disables a direct or reactive trigger; pass `enabled=True` to re-enable it.
- `triggers_write(action="delete", trigger_id=...)` removes a direct or reactive trigger.
- `triggers_write(action="rotate_key", trigger_id=..., public_key=..., key_id="default")` replaces the signing key on a direct Ed25519 trigger.
- `triggers_read(action="history", trigger_id=None, limit=20)` returns recent reactive firing rows (ordered newest-first, `limit` clamped to `1..100`) with operational metadata (`status`, `triage_reason`, `error_message`, `matrix_event_id`, timestamps) and a compact event preview (text truncated to 240 chars). For a non-owner administrator, `history` returns operational metadata with `event: null` (redacted).
- `triggers_read(action="test", trigger_id=..., text=None, actor=None, kind=None, sample_data=None)` dry-runs deterministic matching and optional live triage on a reactive trigger without writing to SQLite, executing `script_check` Python code or tools, consuming `once`/cooldown/rate-limit quotas, or posting to Matrix.

### Watching GitHub Pull Requests (`action="watch_pr"`)

Use `triggers_write(action="watch_pr", repo="owner/repo", number=..., events=..., ...)` for native GitHub PR/CI watching on one open pull request (`events` defaults to `["activity", "ci", "merge", "close"]`, `include_bots=False` to ignore bot activity by default, `reopen_on_fire=True`, `auto_disable_on_close=True`, and `expires_in_hours=720`).

- **Delivery modes (`delivery_mode`):**
  - **`"webhook"`:** Selected automatically at creation when an authorized shared `github` webhook event source covers `repo` **and** its `allowed_events` covers every requested category (`"pull_request"` always; `"issue_comment"`, `"pull_request_review"`, and `"pull_request_review_comment"` when `"activity"` is watched; at least one of `"check_run"` or `"check_suite"` when `"ci"` is watched).
    Webhook-backed watches do not poll while idle and check the PR immediately when an in-scope webhook other than `ping` arrives for `repo`.
    On startup or restart, webhook-backed watches that are idle or waiting for CI to settle make one catch-up check for missed webhooks; watches in error or rate-limit backoff keep their schedule.
    Config hot reload does not trigger this check.
    Later revocation fails closed without falling back to periodic polling.
  - **`"poll"`:** Selected at creation when no covering webhook source exists and `triggers.github_pr_polling_enabled` is `true`.
    Each watch defaults to `poll_interval_seconds: 300`, clamped between `triggers.min_github_pr_poll_interval_seconds` and 86,400 seconds.
    Outside shared rooms, if an authorized source covers the repository but lacks required events, the success result includes `webhook_fallback_hint`; when polling is disabled, the error includes the same hint.
- **Draft-only default:** New polled watches default to `draft_only=True`; watches backed by a configured webhook default to `False`. Both accept an explicit override. To use `silent=True` on a polled watch, pass `draft_only=False`. The default prompt asks for a summary and either a draft for human review or confirmation before any action not already explicitly authorized.
- **Existing watches:** Watches keep their saved settings until updated. To enable draft-only mode on an existing watch, run `triggers_write(action="update", trigger_id=..., draft_only=True)`, pass `silent=False` if the watch is silent, and update any action-oriented saved prompt.
- **CI scope (`"ci"`):** Tracks GitHub Check Runs (fail-fast on failed runs and one `ci_passing` notification when all runs conclude with success, neutral, or skipped and no active Check Suite is pending); legacy GitHub Commit Statuses are not tracked.
  Creating a watch returns the seeded baseline in `ci`, plus an actionable `note` when checks already failed, passed, or completed without all passing, when the check list was truncated, or when `head_sha` was unavailable.
  During a rerun, an active Check Suite can keep `ci.status` at `"pending"` even when `pending_checks` is `0`, because that count measures Check Runs, not suites.
  A queued GitHub Actions Check Suite blocks `ci_passing` even with zero runs; an untouched queued third-party suite with no runs seen for that SHA does not.
  After first seeing a new head SHA, the watch waits at least `min_github_pr_poll_interval_seconds` before reporting `ci_passing`, giving GitHub Actions time to register checks.
  A new `ci_passing` notification is suppressed while the PR has merge conflicts or GitHub is still computing mergeability.
  Webhook-backed watches schedule follow-up checks while an otherwise passing result is waiting for mergeability to resolve, a new head to settle, or an active suite to finish.
  CI notifications fire only for subsequent transitions, not for the seeded baseline.
- **Auth modes (`auth_mode`):** Uses the watch owner's connected GitHub credentials (`"app"` or `"token"`), falling back to `"anonymous"` only when no owner credentials exist. Unreadable owner credential stores fail closed and never downgrade to anonymous requests.
- **Health notices:** Both delivery modes post passive failure and recovery notices for GitHub poll errors, even when the successful poll closes the watch.
- **Auto-disable (`pr_closed`):** When `auto_disable_on_close=True` (default), closing or merging the PR disables the watch with `disabled_reason="pr_closed"` once any terminal firing settles (or immediately if close/merge is not subscribed). Retired `pr_closed` watches do not consume `max_reactive_triggers_per_owner` or `max_github_pr_watches_per_owner`, and re-enabling enforces both quotas and silently re-seeds the checkpoint.

External event-source watch turns cannot change triggers, create or change schedules, run pre-approved calls, or mint callbacks. They can still use granted read tools, including listing schedules. Slack watch turns also cannot write to Slack.

A verified YAML GitHub event can grant one exception: `watch_pr` for the admitted requester and agent in the same room and thread, for an allowed repository, expiring within 720 hours and auto-disabling on close. Leave `target_thread_id` unset or use the current thread's root event ID. The live source must still authorize the subscriber and have the same repository allowlist. Webhook and poll deliveries from `watch_pr` cannot create another watch.

Denials carry into delegated turns, Matrix relays (including trusted bot messages seen by `watch_room`), scripts, workflows, and background job follow-ups. Those derived turns do not get the GitHub exception. A direct router handoff preserves the original binding without changing who or where it authorizes. Ordinary human room messages do not inherit a watch's restrictions.

## Sending Events

Send a signed event when the watcher detects a real change.

```bash
mindroom trigger send campground \
  --url http://127.0.0.1:8765 \
  --key-file /etc/mindroom/triggers/campground.key \
  --key-id campground-main \
  --kind campground.availability \
  --event-id reserveamerica:yosemite:site-42:2026-07-04 \
  --title "Campground site opened" \
  --message "Site 42 is available for July 4." \
  --data-json '{"campground":"Yosemite","site":"42","date":"2026-07-04"}'
```

`--url` defaults to `MINDROOM_URL`, then `http://127.0.0.1:8765`.
See [`mindroom trigger send`](https://docs.mindroom.chat/cli/#trigger-send) for every option.
Use `--no-verify-tls` only for local development against a trusted endpoint.

The JSON request body requires a non-empty `kind` and `message` (except `trigger.heartbeat` may omit `message`), and accepts optional `event_id`, `title`, `thread_key`, and `data` object; other fields are rejected.

### Signing requests without the CLI

A watcher can sign requests itself with the Ed25519 private key.
Sign the UTF-8 string below, joined with `\n`, where `<path>` is the request path such as `/api/triggers/campground` (or `/api/event-sources/<source_id>` for a shared Ed25519 event source), `<timestamp>` is Unix seconds, `<nonce>` is a fresh random string, and the last line is the lowercase hex SHA-256 of the exact body bytes.

```text
MINDROOM-TRIGGER-V1
POST
<path>
<timestamp>
<nonce>
<sha256-hex-of-body>
```

Send the base64 signature with the headers `X-MindRoom-Trigger-Key-Id`, `X-MindRoom-Trigger-Timestamp`, `X-MindRoom-Trigger-Nonce`, and `X-MindRoom-Trigger-Signature`.
The timestamp must not be in the future and must be within the trigger's replay window.

## Grouping Deliveries Into One Thread

On a `new_thread` trigger, every delivery opens a new thread.
That suits independent events but is noisy for a conversation that arrives as many events, such as replies in one support ticket.

Pass the same `thread_key` to group deliveries: the first delivery with a key opens a thread, and later deliveries with that key post into it, so the agent keeps one session for the whole conversation.

```bash
mindroom trigger send support-inbox \
  --key-file /etc/mindroom/triggers/support.key \
  --kind support.message \
  --event-id ticket-812:msg-3 \
  --thread-key ticket-812 \
  --message "Customer replied on ticket 812."
```

Choose a key that names the upstream conversation, not the message, such as a ticket ID, an upstream thread timestamp, or a direct-message channel ID.
A key stays bound to its thread for 7 days after its most recent delivery; after that, or after `triggers_write(action="rotate_key", ...)`, the next delivery with the key opens a new thread.
If two deliveries with a new key arrive together, one may receive `409 External trigger thread is being opened by another delivery`; retry it as a fresh signed request with the same `event_id` and it joins the thread.
`thread_key` has no effect on triggers with a fixed `target_thread_id` or without `new_thread`.

## Reusable Trigger Idempotency

Give the same external event the same `--event-id`, such as a reservation ID, Git commit SHA, release tag, webhook delivery ID, or a hash of the changed state.
After a successful delivery, a request with the same `event_id` is answered as a duplicate and posts nothing for the next 24 hours.
If `--event-id` is omitted, the CLI generates a random one, so repeated sends are not deduplicated.

To retry, send a fresh signed request with the same `event_id`; replaying identical request bytes and headers is rejected because each nonce is single-use.

`event_id`, `thread_key`, and the signature nonce are each limited to 256 bytes, so use short ASCII identifiers.
Each trigger holds at most 10,000 recent nonces, 10,000 recent `event_id` values, and 10,000 active `thread_key` values; beyond that, requests receive `429` until older entries expire.
Rotating a trigger's key or deleting the trigger forgets its delivered `event_id` values.

Deduplication requires every API process that accepts triggers to share one control-state filesystem.

## Delivery Requirements

A trigger delivers only when all of these hold:

- The trigger exists, is enabled, and `triggers.enabled` is true (plus `triggers.reactive_enabled` for reactive triggers).
- The owner is still allowed to talk to the target agent in the target room.
- The owner, or one of the owner's `authorization.aliases`, is currently joined to the target room; bot accounts do not count.
- The target agent or team is running and joined to the target room.
- For reactive `room_message` watches, the owner is also still joined to the watched source room and permitted to hear the sender.
- For reactive `external_event` subscriptions, the owner is still authorized in the source's `subscribers` (or is an administrator).
- For reactive `script_check` triggers, `triggers.script_check_enabled` is true, the executing agent still has `triggers` plus `script` or `workflow`, placement permits the saved runtime, and the owner is still authorized for the executing agent in the source room.

The triggered turn runs on behalf of the trigger owner.
For a private agent (`private.per`), the trigger wakes the owner's private instance, so a trigger created by `@alice:example.org` uses Alice's private state.
An administrator's trigger for a private agent wakes the administrator's private state.

## Troubleshooting Responses

A successful non-heartbeat request to a direct trigger (`POST /api/triggers/{trigger_id}`) returns `202` with `accepted: true`, the `event_id`, and the posted Matrix event ID, or `duplicate: true` when the `event_id` was already delivered.

| Status | Detail | Cause and fix |
| --- | --- | --- |
| `401` | `Invalid external trigger signature` | Wrong private key, `key_id` mismatch, missing signature headers, or a timestamp outside the replay window; check the watcher's clock. |
| `403` | `External trigger owner is not authorized for this target room` | The owner lost access to the target agent in that room. |
| `403` | `External trigger owner is not joined to the target room` | The owner left the room; rejoin it. |
| `404` | `External trigger not found` | Unknown, disabled, deleted, consumed, or expired trigger, triggers disabled in policy, or a wrong callback token. |
| `409` | `External trigger nonce has already been used` | The same signed request was sent twice; sign a new one. |
| `409` | `External trigger event is already in progress` | Another request with this `event_id` is still being delivered. |
| `413` | `External trigger body exceeds configured limit` | Shrink the body or raise `max_body_bytes`. |
| `422` | `External trigger kind is not allowed` | `kind` is not in the trigger's `allowed_kinds`; other `422` responses list invalid body fields. |
| `429` | `External trigger replay limit reached` | Too many recent events for one trigger; wait for older entries to expire. |
| `503` | `External trigger target runtime is not available` | The target bot is not running or not joined to the room yet, or it changed while the request waited for a reload; retry later. |

## Watcher Behavior

A polling watcher should store the last observed state and compare before sending.
A webhook watcher should deduplicate webhook delivery IDs before calling MindRoom.
Prefer [scheduled Python checks](#scheduled-python-checks-actionwatch_script) for polling that can run inside MindRoom.
Verify a direct trigger with a test delivery from the real watcher process, using the same unit and environment as production, not your shell.

A healthy watcher should send one heartbeat per configured interval without a regular delivery, not one per poll.
Run `mindroom trigger send <trigger_id> --key-file <key_file> --kind trigger.heartbeat` using the same URL and key ID as for regular deliveries.
A heartbeat needs no `--message` and does not wake the target agent.
MindRoom posts one alert if no heartbeat or event arrives within the interval plus a grace period (a quarter of the interval, from 30 seconds to 5 minutes).
`triggers_read(action="list")` shows the last heartbeat, last regular delivery, and whether a quiet alert is active.

## Security Modes

### Kubernetes Hardened Mode

Keep the trigger private key out of the agent's reach.
Run always-on watchers as a sidecar of the MindRoom runtime pod, a CronJob, or a separate deployment, and mount the private key only into that watcher container, never into `sandbox-runner` or the agent workspace.
A watcher script may live in the agent's workspace as long as the key does not.
A worker pod can send triggers when the watcher is meant to live only as long as that worker.
Set `MINDROOM_URL` to the MindRoom service URL or pass `--url`.
If the watcher calls `mindroom trigger send`, its image needs the `mindroom` CLI.

### Personal VM Or Unsandboxed Mode

On a personal VM, a cron job running as the MindRoom user can call `http://127.0.0.1:8765`.
This does not hide the private key from an agent with unsandboxed shell access as that same user.
To hide the key from agent code, run the watcher as a separate OS user or keep the agent's code tools in a sandbox.

## Agent Callbacks

Agent callbacks let an agent hand a background task a script that wakes the same agent in the same thread when the task finishes.

1. The agent starts a background Codex session or another long-running task.
2. It calls `mint_callback` with a short label for that task.
3. It includes the returned instruction in the background task's prompt.
4. The background task runs the script with a short result summary when it finishes.

### Configuration

Enable the tool on agents that launch background work:

```yaml
agents:
  orchestrator:
    role: Launch and supervise coding agents.
    tools:
      - callback_manager
```

Callbacks expire after `triggers.callback_ttl_seconds` and are removed automatically.
They stop counting toward `triggers.max_triggers_per_owner` as soon as they expire, are used, or are deleted.

### Tool Result

`mint_callback(label)` returns the `script_path`, its expiry time (`expires_at`, in Unix seconds), and an instruction like this:

```text
When finished, run: bash /path/to/callback_0123456789abcdef.sh "<short result summary>"
```

The script lives in the agent's workspace, and the path is where the agent's shell finds it in MindRoom, in a dedicated worker, or in a `static_runner` sandbox that mounts the agent workspaces, as the Kubernetes sidecar does.
The [Docker Compose `static_runner` sandbox](https://docs.mindroom.chat/deployment/sandbox-proxy/#sandbox-proxy-isolation_1) cannot see agent workspaces, so a background task started from a shell there cannot run the script.
The script needs only Bash and curl.
It posts the summary to the room and thread where the callback was minted, which wakes the agent.
After a successful delivery the callback is used up and the script deletes itself; if delivery fails, the script remains so it can be run again.
Minting a new callback also tries to clean up leftover scripts in the same workspace for callbacks that are no longer usable.
Legacy callbacks minted before expiry was supported have no `expires_at`; if unused, delete them manually with `triggers_write(action="delete", trigger_id=...)`.

### Network Access

The script calls the address of the MindRoom API server that was running when the callback was minted, including a non-default `--api-port`, or `http://127.0.0.1:8765` when none was running.
When the background process must reach MindRoom at another address, set `MINDROOM_URL` in MindRoom's own environment before the agent mints the callback, because the address is written into the script.
Point `MINDROOM_URL` only at a trusted MindRoom endpoint because the script sends its token there.

### Security

Each script contains a random bearer token that can only wake the agent, room, and thread captured when it was minted.
A missing or wrong token gets the same not-found response as an unknown trigger.
Callback deliveries pass the same [delivery requirements](#delivery-requirements) as signed triggers.
Use signed triggers for reusable integrations that need a stable identity.
