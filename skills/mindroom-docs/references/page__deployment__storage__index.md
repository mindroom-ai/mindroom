# Data Storage & Journal

This page covers where MindRoom keeps its data, what to back up, how to configure the event journal, and how to move or rebind the journal with `mindroom journal adopt`.

## Data Persistence

MindRoom stores data in `mindroom_data/` next to `config.yaml` by default; set `MINDROOM_STORAGE_PATH` to use another directory.

- `agent_state/agents/*/sessions/`, `agent_state/private_instances/*/*/sessions/`, and `teams/*/sessions/` - Conversation history (SQLite)
- `agent_state/agents/*/chroma/` - Per-agent Mem0 ChromaDB storage
- `agent_state/agents/*/mem0/` - Per-agent Mem0 history, which keeps the text of changed and deleted memories and the recent conversation messages Mem0 reads when it extracts memories
- `agents/*/workspace/` - Per-agent workspace files, including file-backed memory
- `team_memory/` - Team memory shared by each team's members: one Mem0 store all teams share (`chroma/`, `mem0/`), each team's records kept apart, and each team's `MEMORY.md` under `team_memory/team_<sorted_members>/`
- `private_instances/` - Private workspaces, one tree per requester scope; their primary-owned state lives in `agent_state/private_instances/`
- `shared_directories/` - [Shared directories](https://docs.mindroom.chat/tools/execution-and-coding/#shared_directories) at `shared_directories/<agent>/<name>/`; deleting one leaves an empty folder, and the directories of agents removed from the config stay until you delete them
- `knowledge_db/` - Knowledge base vector stores
- `knowledge_git/` - Git data of [Git-backed knowledge bases](https://docs.mindroom.chat/knowledge/#checkout-layout)
- `tracking/` - Primary authority records (including private-instance ownership) and durable response and callback state, including the SQLite event journal
- `control_state/` - Primary-only control records, such as [external triggers](https://docs.mindroom.chat/external-triggers/), [background script](https://docs.mindroom.chat/tools/background-scripts/) runs, and [`matrix_message`](https://docs.mindroom.chat/tools/matrix-message/#safe-send-retries) send receipts, unless [`MINDROOM_CONTROL_STATE_PATH`](https://docs.mindroom.chat/configuration/#environment-variables) points elsewhere
- `credentials/` - Credentials saved in the dashboard or by tools; keys from the environment are read at each start and not stored (see [Credentials from the Environment](https://docs.mindroom.chat/oauth-framework/#credentials-from-the-environment))
- `private_oauth/` - Per-user and per-agent connection credentials, such as OAuth tokens
- `egress_broker/` - Agent Keys CA, worker token signing key, and request log (see [Resetting broker state](https://docs.mindroom.chat/deployment/egress-broker/#resetting-broker-state))
- `budgets/` - Per-user caps set on the [Budgets](https://docs.mindroom.chat/budgets/#per-user-caps) page or through the Budget API
- `logs/` - Application logs
- `matrix_state.yaml` - The Matrix accounts and access tokens of MindRoom's agents, teams, owner account, and its internal `mindroom_user` account when configured, the rooms MindRoom manages, the space room ID, and the server emoji room ID
- `encryption_keys/` - Matrix E2EE keys (if enabled)
- `sync_continuity/` - Per-agent Matrix rooms still being joined and decrypted, kept across restarts

Set `MINDROOM_SESSION_STORAGE_PATH` to store sessions on a separate volume; memory stays under the storage directory. A separate session volume keeps its existing `agents/`, `private_instances/`, and `teams/` layout.
The session volume cannot be the main storage root, contain a worker-writable tree, or be inside one. This applies to both the configured path and its resolved target. On the main storage volume, worker-writable trees include `agents/`, `private_instances/`, `shared_directories/`, the static runner's `sandbox-runner/` scratch directory, and dedicated-worker scratch under `workers/` and any Kubernetes prefix set by `MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX`.

### Backups

Back up the whole storage directory, and keep `tracking/` on persistent storage.
When `MINDROOM_SESSION_STORAGE_PATH` is set in a container, mount that path on persistent storage and back it up too.
The [conversation storage v2 upgrade notes](https://docs.mindroom.chat/deployment/upgrades/#upgrading-to-conversation-storage-v2) cover the `<name>.db.pre-storage-v2` backups it leaves beside each conversation database and what a database restored from a backup taken before that upgrade needs when it converts again.
The [one-owner upgrade notes](https://docs.mindroom.chat/deployment/upgrades/#upgrading-to-one-owner-per-conversation-database) cover the `<name>.db.pre-storage-v4` backups that upgrade leaves.

`tracking/` keeps a small record of every handled event so restarts and resyncs never answer the same message twice.
These records are never pruned automatically, so size and monitor the volume for growth over the install's lifetime.
See [Bot Runtime Architecture](https://docs.mindroom.chat/architecture/bot-runtime/#durable-dispatch-boundary) to inspect the records or remediate a corrupted one.

### Incompatible session databases

If an upgraded MindRoom release requires session columns that an agent's or team's session database lacks, MindRoom moves that `sessions/` directory aside to `sessions.incompatible-<id>/` and starts a fresh conversation history.
The archive is kept intact for inspection or manual recovery; back it up and delete it when you no longer need it.

## PostgreSQL for sessions and workflows

SQLite is a good fit for a single local runtime with light traffic.
If concurrent session writes drive up tail latency, test PostgreSQL for sessions under representative load at your actual database network latency.
Network round trips can offset the gains, so evaluate workflows and the journal separately.
Keep PostgreSQL `synchronous_commit` on and start with a modest [connection pool](#connection-pools).
The [event journal](#event-journal) still has its own database settings and URL, and PostgreSQL does not replace [persistent local state](#data-persistence).
Run one runtime per journal and keep any PostgreSQL [workflow schema](#workflow-runs) bound to its journal.

Install the `postgres` extra and set a PostgreSQL connection URL in `MINDROOM_DATABASE_URL` in the runtime environment or in the `.env` next to `config.yaml`.
Selecting `postgres` without a usable URL prevents MindRoom from starting.
Set `database.database_url_env` (string, default `MINDROOM_DATABASE_URL`) to use a different variable for both stores, or set `session_storage.database_url_env` or `workflow_runs.database_url_env` to override it for one store (both default to `null`, which inherits the shared setting).
Use an uppercase variable name that is `DATABASE_URL` or ends in `_DATABASE_URL`.

```yaml
session_storage:
  backend: postgres
workflow_runs:
  backend: postgres
  database_url_env: WORKFLOWS_DATABASE_URL
```

This example reads the session URL from `MINDROOM_DATABASE_URL` and the workflow URL from `WORKFLOWS_DATABASE_URL`.
Restart MindRoom to apply changes to either store's effective database settings, including settings inherited from `database`.

### Connection pools

Set `database.pool` for shared pool settings.
Without a per-store pool block, the store inherits `database.pool`.
A `session_storage.pool` or `workflow_runs.pool` block replaces the shared block: omitted fields use built-in defaults, not the values in `database.pool`.
For example, leaving out `max_size` in a valid replacement block allows up to eight connections per pool, not eight across the installation.
The session and workflow stores share a pool only when their connection URLs and effective pool settings match, even if their schemas differ.
These settings do not configure the event journal.

| Field | Default | Valid values and effect |
| --- | --- | --- |
| `min_size` | `0` | Integer from `0` to `max_size`; minimum number of connections to keep open |
| `max_size` | `8` | Integer of at least `1`; maximum connections in this pool |
| `connect_timeout_seconds` | `10` | Positive finite number; time limit for establishing a connection, rounded up to whole seconds |
| `acquire_timeout_seconds` | `15` | Positive finite number; time limit for waiting for a pooled connection |
| `max_idle_seconds` | `300` | Positive finite number; how long surplus connections may remain idle |
| `max_lifetime_seconds` | `3600` | Positive finite number; how long a pooled connection may live before replacement |
| `statement_timeout_ms` | `30000` | Nonnegative integer; time limit per statement, with `0` leaving the server default in effect |
| `prepared_statements` | `true` | Boolean; disable for poolers that do not support automatic prepared statements |

For PgBouncer in transaction mode, set `statement_timeout_ms: 0` and configure the timeout on the PostgreSQL role.

## Conversation history and usage

Conversation history and its usage ledger use SQLite by default.
`session_storage.backend: postgres` selects PostgreSQL for agent and team history and for agent, team, and system usage.
Switching backends does not import existing SQLite history or usage, or merge PostgreSQL records back into SQLite if you switch back.
Keep the old SQLite files if you need to return to that ledger.
Memory auto-flush, knowledge graph ingestion, and exploration track their progress separately for each ledger, so switching back resumes the previous ledger's progress.

Set `session_storage.postgres_schema` to a dedicated schema for this installation; if unset, MindRoom uses `database.postgres_schema` or the connection's current schema.
Without `session_storage.expected_generation`, MindRoom can initialize an empty target and mint a new generation UUID.
To prevent an accidental switch to another ledger, set `session_storage.expected_generation` to the UUID in that schema's `ss_schema` singleton row.
Startup then refuses a missing or mismatched generation without initializing the target.

Back up the entire PostgreSQL schema, including `ss_schema`, along with the local storage directory and any separate state volumes.
Restore the schema with its generation intact.
The generation check identifies the ledger; it does not tell you how recent a backup is.

## Workflow runs

Workflow runs use SQLite by default.
With `workflow_runs.backend: postgres`, set `workflow_runs.postgres_schema` to a separate workflow schema for each orchestrator's event journal.
The schema setting is a lowercase identifier of up to 63 characters, matching `[a-z_][a-z0-9_]*` and excluding `pg_*` and `information_schema`.
It defaults to `null`, which uses `database.postgres_schema` or, if that is unset, the connection's current schema.
To pin the store, set `workflow_runs.expected_generation` to the UUID in that schema's `workflow_schema` singleton row.
Startup refuses a missing or different generation without initializing the target; the default `null` does not pin the store.

On startup the first orchestrator binds the schema to its journal, which owns the jobs and replies that drive workflow recovery.
An orchestrator with a different journal cannot start against that schema.
Keep the event journal, control-state volume, and workflow database together when moving or restoring an installation.
Restore the schema with its generation intact; a matching UUID does not tell you how recent a backup is.

Headless workflows still keep their ownership locks under `control_state/workflow_runs/locks/` with PostgreSQL.
If a headless pod is replaced without its control-state volume, the new pod cannot safely reclaim the old pod's abandoned runs: they remain live in the database and can count against the workflow quota.

## Event Journal

The event journal records which Matrix events were already handled and delivered, so restarts do not produce duplicate replies.
By default it is SQLite at `<storage>/tracking/event_journal.db`, a location that cannot be changed separately.
To use PostgreSQL, install the `postgres` extra (for example `uvx --from 'mindroom[postgres]' mindroom run`, or `--extra postgres` when syncing a source checkout), then select the backend and provide a connection URL:

```yaml
event_journal:
  backend: postgres
  database_url_env: MINDROOM_EVENT_CACHE_DATABASE_URL
```

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `backend` | `sqlite` or `postgres` | `sqlite` | Journal storage backend; a URL alone does not switch to PostgreSQL |
| `database_url_env` | string | `MINDROOM_EVENT_CACHE_DATABASE_URL` | Variable holding the PostgreSQL URL, read from the process environment or the config-adjacent `.env` (process environment wins); custom names must be `DATABASE_URL` or end in `_DATABASE_URL` |
| `database_url` | string or `null` | `null` | Inline PostgreSQL URL that takes precedence over the variable |

Changes to `event_journal` apply after restarting MindRoom.
Read [Journal binding](#journal) before pointing an existing install at a different database.



## Journal binding

Each install is bound to one event-journal database the first time it opens one, and records that binding in `<storage>/tracking/event_journal_binding.json`.
MindRoom refuses to start against any other journal, because another database would silently lose turn deduplication, delivery ownership, and recovery ownership.
A refused database is left untouched.

| Startup error contains | Cause | Fix |
| --- | --- | --- |
| `has never been used by this install` | The configured database is new or empty, usually because the connection URL points somewhere new. | Check `event_journal` and the variable named by `database_url_env` and point them back at the bound database; adopt only if you want to start the journal's history fresh. |
| `is a different journal from the one this install is bound to` | The configured database belongs to another install, usually because the connection URL points at it. | Point `event_journal` back at the bound database, or adopt deliberately. |
| `could not be read` or `does not name a generation` | The binding file is corrupt or truncated. | Delete `<storage>/tracking/event_journal_binding.json`, then run `mindroom journal adopt` against the database you want; the file holds nothing the database does not. |
| `Another MindRoom is already running with the storage at` | A second `mindroom run` uses the same storage root. | Stop the other process; one storage root runs one MindRoom. |
| `Another MindRoom runtime is already using this event journal` | Another storage root's runtime is bound to the same journal database. | Run one runtime per journal; two would both answer every message. |

A PostgreSQL journal is claimed with a session advisory lock, so its connection must be direct or session-pooled; a transaction-pooling proxy cannot hold it.
If that session or any other connection to the journal is lost, such as when the database restarts or closes an idle connection, MindRoom shuts down rather than keep running unclaimed or unable to use the journal; a process supervisor such as Kubernetes or systemd restarts it.
Leave `idle_session_timeout`, and a session pooler's client idle timeout such as PgBouncer's `client_idle_timeout`, off for MindRoom's database role, because each idle journal connection they close makes MindRoom restart.
After a runtime's host is lost without closing that session, a replacement is refused with `Another MindRoom runtime is already using this event journal` for about a minute on a direct connection, or for the pooler's client timeout behind a session pooler, until the old session is dropped; a supervisor's retries get through after that.

Do not adopt just because startup refused: a connection URL that drifted to a fresh database is the common cause, and adopting would abandon the real journal's history instead of finding it.



## Adopting a journal

`mindroom journal adopt` binds the install to the event-journal database configured right now.
It is the deliberate override of the startup refusal and the only fix for a lost or corrupt binding file.
Adopting the database the install was already using keeps its history, but adopting a different database abandons the deduplication, delivery, and recovery history in the previously bound journal.
It asks for confirmation when the install is already bound, unless `--yes` is passed.

Stop MindRoom before adopting, because a running MindRoom keeps writing to the journal it started with and adopting under it would split the install's history across two databases.
Adoption refuses with `Another process still has this install's event journal open` while MindRoom is running; a crashed MindRoom does not block it.
`--force` adopts anyway; use it only when you are certain nothing is running, for example when several hosts share one storage root over a network filesystem, where the running check does not work across hosts.

If adoption fails, for example because the database is unreachable, the previous binding stays in place.

### Moving a journal safely

A full copy of a journal database keeps its identity, so the binding accepts it without adoption.
This also means a stale copy is accepted without complaint, even though every turn since it was taken is missing, so copy only from a stopped install.

1. Stop MindRoom, and any `mindroom threads export --watch` running against the same storage root.
2. Copy or dump-and-restore the database in full.
3. Configure the destination PostgreSQL backend and URL, or move the SQLite journal together with its storage root.
4. Start MindRoom.

Adopt instead of copying only when you accept beginning the journal's history fresh.
