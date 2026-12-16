---
icon: lucide/waypoints
---

# Migration and compatibility boundaries

This page records the decisions behind MindRoom's handling of historical formats and which migrations its dependencies own.
It covers the current source and does not promise upgrades from every earlier release.
Each `# LEGACY_COMPAT:` source comment owns its rule's legacy format, release cutoff, handling, and coverage; list every rule, including the SaaS backend and scripts, from the repository root:

```bash
rg -n -F 'LEGACY_COMPAT:' --glob '*.{py,yaml}'
```

Paths below are relative to `src/mindroom/` unless they start with `scripts/` or `saas-platform/`.

## Supported upgrade floor and retirement workflow

MindRoom migrates storage automatically at startup, without a CLI step or a dashboard action.
New migrations converge local formats before their runtime owners start, even when those features are disabled.
Startup eagerly converges `tracking/memory_auto_flush.json`, `knowledge_graph/ingestion/kg_relate_*.json` (leaving previous-backend cursor files untouched), `tracking/*_responded.json`, `external_triggers/replay.json`, `mcp_gateway/oauth.sqlite3`, `sync_continuity/*.json`, and legacy Spotify OAuth credentials.
It also moves `reminders.sqlite3` into `tracking/`; a failed reminder migration withholds the storage stamp without stopping startup.
When multiple configured agents share a workspace, startup leaves history-dependent legacy cursors untouched and logs them as unresolved rather than guessing which agent's conversation database they track.
Startup can still remove stale cursor metadata that does not depend on conversation history.
Corrupt or unresolvable state is not replaced with a guess.
Startup also adopts verified local attachments, Slack watches, Git checkouts and Docker worker records without starting their feature services.
The script runtime opens and migrates both script store tables during construction, before it can accept calls.
Chroma conversion is scheduled from existing publications for configured shared bases, verified private bases and file-memory overlays; publication must succeed before legacy vectors are removed. Older private indexes in worker-writable storage are detected without reading their contents and rebuilt from source into primary-owned storage.

`src/mindroom/storage_format.py` owns the storage-root compatibility gate. `CURRENT_STORAGE_FORMAT_VERSION` is the stamp written to each primary or dedicated session volume, `MIN_SUPPORTED_STORAGE_FORMAT_VERSION` is the oldest format startup opens, and `BRIDGE_RELEASES` maps older formats to the release and format at the next hop. These are distinct from per-database schema versions and migration receipts.

1. The historical **Convergence Bridge** introduced the v1 stamp with `CURRENT=1`, `MIN=0`, and no required bridge hops.
2. The current runtime stamps v2. It moves primary agent state out of worker mounts and into `agent_state/` on the primary volume before opening conversation databases or merging team memory. Dedicated session volumes keep their existing paths.
3. `MIN` remains 0: v0 and v1 can converge directly to v2. Fresh and upgraded volumes receive the stamp only after startup migrations and event journal import finish without blockers. Background Chroma knowledge conversion does not gate the stamp.

The bridge hop also applies when restoring a backup older than the floor. See [Storage format and upgrade hops](../deployment/upgrades.md#storage-format-and-upgrade-hops).
Immutable Matrix events, unrecoverable compaction provenance, and multi-GB historical turn blobs stay untouched where rewriting is impossible or impractical. Configuration security guards stay in place and reject unsafe input rather than rewriting it.

## Matrix room state

Pending schedules converge when a joined room is restored, not when the local storage stamp changes.
The [schedule bridge](../dev/2026-12-15-schedule-upgrade-design.md) publishes a reusable slot before retiring its old state, because the homeserver cannot atomically replace two keys.
Retire this converter only after deployments have booted the bridge and a room-state check finds no unresolved pending sources or old writers; an installation's local format stamp cannot prove either.
Existing slots recover on the normal owner-only joined-room path, including slots with legacy IDs; removed-owner settlement still applies.
The bot-owned scheduler scan checks the room join before and after reading state, and detaches conversion of pending candidates from that same snapshot.
Shutdown drains both scans and conversion before the owning client closes.
Only a verified slot with an exact pending source can be started by the bridge on another live, joined owner's behalf, and the room lifecycle must positively expect to keep that owner.
Router-owned work uses the same retention check to elect an heir.
Without an eligible heir, the source stays pending for another validated room restore.
Remove this nomination, delegated admission and `scheduling/legacy_upgrade.py` with the converter, not the joined-room restore.
Until then, schedule lists, thread workflow and todo-poke suppression read both event types in one snapshot.
They keep a trusted unresolved source visible as pending without making it executable or editable; a matching verified slot, even if settled, hides the old source.
Cancellation can publish a terminal slot for a valid unresolved source without electing an heir or writing to the old key.
At retirement, remove the cancellation-only legacy fallback and the read-only `include_unresolved_legacy` projection, and drop the old event type from ordinary observational filters.
Opt-in settled history is independent of that cutoff.

## Dependency-owned migrations

- Nio owns its crypto store schema and preserves crypto and trust records; `matrix/legacy_crypto_upgrade.py` isolates only the pre-durable cutoff.
- `knowledge/indexing_config.py` owns knowledge index compatibility: a change to what the vectors mean (`_VECTOR_STORE_FORMAT`, the embedder, chunking, or corpus filters) rebuilds the index rather than migrating it, while a change to the collection file's table layout (`vector_store.SCHEMA_VERSION`) is migrated in place, so no vector is embedded again.
- Mem0 owns its history-table rewrite; `memory/config.py` puts each storage root's history database beside its Chroma store.
  The shared default-path history database that earlier releases left to Mem0 is not carried over: MindRoom never reads its operation history, and its recent-message rows are keyed by agent or team scope without the requester, so they cannot be assigned to one private instance.
  The merge of per-member team memory copies (`memory/legacy_team_memory.py`) leaves each member's history database in place, because it also holds the member's own history, so a team store's recent-message context starts empty once.
  It does not carry over Mem0's entity rows either: Mem0 writes them only when spaCy is installed, which MindRoom does not install, so where they exist a merged team fact ranks without the entity boost until an update links it again.

## Decisions and invariants

- An incompatible format is not a locked database, permission failure, missing key, full disk, or corrupt current schema; migration owners reject those failures instead of converting them into deletion, and reset is an explicit owner policy, never a generic exception fallback.
- Sparse readers may ignore unknown fields or drop malformed records that can be rebuilt, but conversation databases are not rebuildable caches, because they hold the conversation history the models see, so an incompatible one is archived.
- Conversation databases convert one way from the Agno layout to storage v2, with a byte-for-byte backup beside each that MindRoom never deletes and no supported downgrade, because keeping both layouts readable needed triggers and a reconversion that could not tell which conversations an older release wrote (see `docs/dev/2026-10-25-conversation-storage-rows.md`).
  A startup sweep attempts to convert every agent's, team's, and private instance's database and the system usage database before any bot or the API starts, so replies do not normally wait on conversion.
  The first store open still runs preparation, which also handles a database the sweep skipped or a backup restored with MindRoom stopped.
  Because session storage is outside worker mounts (under `agent_state/` on the primary volume), later opens skip preparation and its recovery lock if `path.stat()` reports a regular file (`S_ISREG`) with the same device and inode.
  A missing file or a changed device or inode triggers preparation again.
  A file deleted and recreated at its path before the next open, including by an open store's next operation, can keep its device and inode and then fails until restart, like a file rewritten in place.
  The sweep logs and skips a database it cannot read, lock, or convert so one bad database does not block startup; opening that database still surfaces the error.
  The earlier one-time steps (usage-ledger seeding, summary-row adoption, and Agno 2 run blobs and positions) run only inside the conversion, behind its format marker, because they recognize an old database by a missing table, and a converted one lacks the Agno tables too.
- A step that changes an already converted database bumps the layout version in `*_log_meta`, and the store open's entry and the startup sweep run it, because each knows whose database it opens.
  Layout version 3 is such a step: it sets an agent's session rows and their runs to name the agent, since the database alone cannot tell an agent's old display-name id from the owner that a team's agent rows or the system ledger's rows rightly name.
  Layout version 4 records that owner once, in the meta row, and drops the session rows' Agno kind and owner columns, because each database has exactly one owner, while per-row owners let a row of another kind, such as the agent row a team bot's interrupted first reply created, hide a conversation from its team and from the team's usage.
  The startup sweep takes a team database's owner from the team its rows name whose digest gives the database's name, since a team directory's name does not reverse to its scope; a database no row names holds no conversation, and converts at that scope's next store open instead.
  The same step moves `session_state` out of `session_data` into its own column, so a state write and a usage-totals write no longer each read and rewrite the other's object; it backs each database up first, as storage v2 did, because an older release started on the converted file archives its sessions directory.
  Layout version 5 fills each field a delegation child in a run's metadata lacks because the release that stored it predates the field, and startup rewrites subagent session files the same way before the sweep, because nothing deletes those copies, so defaults filled on every read could never retire; the step takes no backup, because a release at version 4 reads the rewritten rows and does not convert the database again.
  Layout version 6 rewrites the paused runs earlier releases stored, so no reader repairs them: a paused notice stored as a run's content, Agno's summary block inside a paused run's system message, and delegation calls that do not name the member run they wait on; the Agno-layout conversion ends with both rewrites.
  It takes no backup either, because a release at version 4 or 5 reads every rewritten row as the current one does and does not convert the database again.
  Layout version 7 makes the usage ledger the only usage owner, keeping the usage stored session totals held beyond their run rows as one `pre_ledger` row per session, and moves the owner's per-scope history state into one metadata value; it also runs at the end of an Agno-layout conversion, whose meta row records the current version directly, and takes no backup, because a release at version 6 still reads the database: it skips that row, marking the session's run detail unavailable, and finds no force flag or preserved seen ids (see `docs/dev/2026-10-29-persistence-owners.md`).
  The background readers' progress files also convert at startup and are not readable by that release, so going back restores or deletes them, as the upgrade notes describe.
  Layout version 8 stores each paused call once, as its tool row: every paused run's waiting requirements, the copies of its calls a run row and a paused team row kept beside them, fold into the paused tool rows they repeat, with the decisions and delegation answers that only the copies held, and a delegation call keeps its copy's id, which its child and hooks were kept under; the column is cleared.
  Earlier releases kept a resolved requirement across a resume, and a later call may reuse its call id, so a resolved copy folds into nothing and each waiting one takes the paused row its id already took, else the first one under its call id no other took.
  A paused team run then waits on its paused member rows, so the layout-6 rewrite reads a team's member runs from them too, which the Agno-layout conversion needs once it folds a paused row's copies as it decodes the row.
  The step takes no backup: a release at version 7 opens the database, but it cannot resume a run that was waiting for approval, a cost accepted instead of writing both shapes.
- A historical shape the conversion can rewrite, such as combined tool results, stored tool schemas, history copies, and legacy tool-call shapes, is normalized once by it instead of being read at every load; a shape it cannot rewrite stays a runtime reader.
- A paused run whose system message held Agno's summary block resumes with the block removed and the scope's summary as a history message, as a run a current release paused does, although its request then differs from the one it paused with.
  Keeping the paused request byte for byte needed a reader on every resume for as long as an approval can wait, up to 36500 days; the change costs one prompt-cache miss, and no provider documentation found binds a signed reasoning block to the system prompt before it.
- No paused run is closed for its age at the upgrade, although a support limit that lets runs paused more than 30 days earlier stop resuming was accepted: every legacy paused-run shape rewrites, so each run keeps the approval window it paused with and expires through the usual deadline when that window passes.
- Upgrades run while no reply is in flight, so reply records adopt no stream, queued delivery, or resume an earlier release left.
  Pending approvals cannot be ruled out, so the reply-records upgrade cancels them; no continuation therefore rebuilds historical context, origin, or tool-call visibility.
- The one-row-per-call approval conversion keeps pending approvals instead, because every fact a decision or resume reads already exists in the old rows; only a background job's pending call is denied, as the restart that runs the conversion denies every job still waiting (see `docs/dev/2026-10-27-approval-records-design.md`).
- The Nio ownership cutoff drops unfinished journal work from before it, including interactive tables, the old response outbox and delivery tables, and approval transport, instead of an additive conversion chain that archives, translates, or tombstones it.
- Provider, Matrix protocol, dependency, and cancellation adapters are current behavior, not legacy compatibility, because they remain necessary even after a database reset.
- Usage diagnostics, thread model overrides, invited rooms, and the tag vocabulary cache deliberately use weak retention, so their old formats get no conversion chain.
- Authoritative SaaS account, subscription, instance, payment, usage, audit, and grant data stays under the explicit SQL migrations in `saas-platform/supabase/migrations/`.
- `scripts/local_mindroom_provisioning_service.py` imports its old `state.json` itself instead of through a `legacy_` module, because the service deploys as one standalone file.
- `egress/policy.py` keeps the older allowlist path environment name as current behavior, not legacy compatibility, because it is a deny-safe alias.
- Private-storage migration support can be removed only once an explicit supported upgrade floor requires an intermediate release that contains it, because installations skip releases and restore older backups, so a fixed number of releases is not enough.
  Later releases must keep rejecting unsupported historical layouts and direct operators to that intermediate upgrade.

## Limitations

- An old invited-room ledger that fails validation is not moved below `tracking/`, so that entity leaves the rooms it kept on its first room pass after the upgrade.
- Downgrading below conversation storage v2, or below layout version 4, means restoring each database's backup of that conversion, which loses every write made since the upgrade.

See [Upgrade and reset limits](../deployment/upgrades.md#upgrade-and-reset-limits) for the operator view.
