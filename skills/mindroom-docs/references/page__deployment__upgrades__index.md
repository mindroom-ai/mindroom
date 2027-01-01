# Upgrade Notes

Use this page when upgrading an existing deployment across a release that needs operator action.
Each section names the change, what to do before or after the upgrade, and what does not carry over.
Always back up configuration and persistent storage before replacing the running version, and never run two backend versions against the same storage at once.

## OpenAI audio model retirements in early 2027

Update explicit OpenAI pins in the speech settings below before the shutdown dates in the [OpenAI deprecation calendar](https://developers.openai.com/api/docs/deprecations); upgrading MindRoom does not replace those pins.
Leave self-hosted model IDs such as `whisper-1` and custom aliases unchanged; if a proxy forwards an alias to OpenAI, check the model it maps to upstream.

### Where to check

- In the dashboard's [Tools tab](https://docs.mindroom.chat/dashboard/#tools), check saved settings in each applicable scope, then check inline overrides in [`defaults.tools` and `agents.<name>.tools`](https://docs.mindroom.chat/tools/#how-settings-combine): [`matrix_voice_message`](https://docs.mindroom.chat/tools/matrix-and-attachments/#matrix_voice_message) `model`, and [`openai`](https://docs.mindroom.chat/tools/ai-and-generation/#openai) `text_to_speech_model` and `transcription_model`.
  The dashboard edits those inline settings under [Settings → Tools and workers](https://docs.mindroom.chat/dashboard/#settings) for defaults and under [Agents → Tools](https://docs.mindroom.chat/dashboard/#agents) for individual agents.
- For generated personal agents, check [`personal_agents.<template>.agent.tools` and `personal_agents.<template>.users.<user>.tools`](https://docs.mindroom.chat/personal-agents/#configuration) in [Settings → Personal rooms](https://docs.mindroom.chat/dashboard/#settings) or YAML.
  A per-user `tools` list replaces the template's entire list; generated agents are read-only in the dashboard.
- In the dashboard's [Voice tab](https://docs.mindroom.chat/dashboard/#voice) or YAML, check [`voice.stt.model`](https://docs.mindroom.chat/voice/#configuration-reference) and `calls.profiles.<name>`: `model` on [Realtime profiles](https://docs.mindroom.chat/voice-calls/#realtime-profile-fields), and `stt.model` and `tts.model` on [cascaded profiles](https://docs.mindroom.chat/voice-calls/#cascaded-profile-fields), not the cascaded profile's top-level `model` (the chat model alias).

### What to replace

| OpenAI shutdown | Use | Retiring OpenAI IDs | Recommended destination |
| --- | --- | --- | --- |
| Jan 6, 2027 | Text-to-speech | `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts`, `gpt-4o-mini-tts-2025-03-20`, `gpt-4o-mini-tts-2025-12-15` | `gpt-realtime-2.1-mini` |
| Jan 20, 2027 | Realtime | `gpt-realtime`, `gpt-realtime-2025-08-28`, `gpt-4o-realtime` | `gpt-realtime-2.1` |
| Jan 20, 2027 | Realtime | `gpt-realtime-mini`, `gpt-realtime-mini-2025-12-15`, `gpt-4o-mini-realtime` | `gpt-realtime-2.1-mini` |
| Jan 20, 2027 | Transcription | `gpt-4o-mini-transcribe-2025-03-20` | `gpt-transcribe` |
| Feb 26, 2027 | Transcription | `whisper-1`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, `gpt-4o-mini-transcribe-2025-12-15`, `gpt-4o-transcribe-diarize` | `gpt-transcribe` |

These are migration destinations for the speech settings above, not necessarily OpenAI's direct replacements: the published replacement for `gpt-4o-mini-transcribe-2025-03-20` is `gpt-4o-mini-transcribe-2025-12-15`, which also retires on February 26, 2027.

When moving TTS to Realtime, check the [OpenAI tool's supported formats and voices](https://docs.mindroom.chat/tools/ai-and-generation/#openai), [Matrix voice-note formats, voices, and `ffmpeg`/`ffprobe` requirements](https://docs.mindroom.chat/tools/matrix-and-attachments/#matrix_voice_message), and [cascaded TTS options and speaking-rate limits](https://docs.mindroom.chat/voice-calls/#cascaded-profile-fields).

### Transcription compatibility

- **OpenAI toolkit:** The toolkit requests `response_format="text"`, but the [OpenAI transcription endpoint](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create) documents `json` for `gpt-transcribe`, so verify compatibility before changing or clearing `transcription_model`.
- **`voice.stt`:** MindRoom expects JSON and passes the `extra_kwargs` options below through as request fields.
  When switching to `gpt-transcribe`, remove any `extra_kwargs.response_format` override or set it to `json`, and remove legacy fields such as `timestamp_granularities`, `known_speaker_names`, and `known_speaker_references`.
- **Cascaded call STT:** Set only options supported by the LiveKit adapter in `stt.extra_kwargs`, not raw API fields such as `response_format` or `known_speaker_names`.

`gpt-transcribe` does not return diarized speaker labels or word- or segment-level timestamps, so use a separate transcription workflow if you need them.

## Requester-only goal waits

On first startup, the new backend adds goal-wait columns and builds a receipt index in the SQLite or PostgreSQL event journal.
Before upgrading, stop all writers and take a coordinated offline backup of configuration and persistent storage, including the event journal.
Do not mix backend versions, downgrade in place, or allow automatic rollback, even if no requester-only waits have been used: older backends cannot read goal rows with the added columns.
To roll back, stop all writers, preserve a separate offline copy of the upgraded state, and restore the coordinated pre-upgrade backup before running the older backend.
The pre-upgrade backup does not include work done after it was taken.

## Scheduled named-shell commands

After upgrading to [explicit named-worker commands](https://docs.mindroom.chat/tools/execution-and-coding/#named-workers), `run_shell_command` no longer accepts `worker`, `resource_profile`, `sandbox`, `mount_dir`, or `mount_read_only`, even with values such as `{"worker": null}` or `{"sandbox": false}`.
For an ordinary shell task that included any of those arguments, cancel it and reschedule with `run_shell_command` without the removed arguments, obtaining fresh approval if required.
For a task that selected a named worker, cancel it and reschedule with `run_worker_command`, then have the requester approve the new task.
The old approval cannot transfer to either replacement task, even if it allowed any arguments.

## Timed approvals for plugin worker commands

If an existing plugin exposes a function named `run_worker_command`, timed approval grants and offers for that function do not carry across the upgrade, even if they were scoped to an action.
Choose one-time approval on an otherwise-current pending card, or request fresh approval.

## External call transcription

Mixed Core versions within one deployment are unsupported: the old Core can interpret an external start as a native join.
Before upgrading, close call transcript ingress over both direct HTTP and Matrix HTTP, stop all writers, and take a coordinated offline backup of configuration and persistent volumes, including `call_transcripts/` with its SQLite companion files.
Reopen ingress only after all Core processes serving the deployment are on the new version.
Do not downgrade in place or allow automatic rollback to an older Core against the upgraded transcript database, even with HTTP closed: the older background worker can settle external calls as native calls.
To roll back, stop all writers and restore the coordinated pre-upgrade backup before starting the older Core.

## Workflow reviewer skips

Once a reviewer skip has been used, keep a skip-capable backend for that storage, even after the run ends.
Do not downgrade in place or allow automatic rollback to a backend without skip support: ordinary resume can dispatch the same reviewer again, and recovery after interruption can lose a queued amendment.
If rollback is required, stop all writers and restore the coordinated offline pre-upgrade backup of configuration and persistent storage before starting the older backend.
Restoring storage does not undo external effects.

## Workflow session forks

New delegation snapshots include a fork policy field even when its value is `null`.
Older backends cannot read those snapshots, even for ordinary jobs paused for approval, and cannot enforce fork policy pins.
Do not mix backend versions, downgrade in place, or allow automatic rollback, even if no workflow has used a fork.
Before upgrading, stop all writers and take a coordinated offline backup of configuration and persistent storage.
If rollback is required, stop all writers and restore that backup before starting the older backend.
Restoring storage does not undo external effects.

## Room Files, share queue, and standing sharing rules removal

Before upgrading or recovering data, stop all writers and make offline copies of the full `tracking/room_files/` and `sharing/` directories from the storage root, including the index, blobs, and any SQLite companion files.
Recover from the copies. Do not restart the old backend against the original data to recover files: startup maintenance can purge expired Trash.
The upgrade leaves both stores untouched; the new backend no longer serves or cleans them up, and standing rules no longer send anything automatically.
For offline file recovery, use the copied `index.sqlite3`: join `entries` and `versions` on `room_id` and `entry_id`, and use `versions.sha256` to find the file at `blobs/<first two hex digits>/<full digest>`.
For drafts, open the copied `sharing.db` with `sqlite3 -readonly` and read `title`, `content_markdown`, `status`, `shared_event_id`, `target_room_id`, and `target_thread_id` from `share_items`, filtering `owner_user_id` by the verified owner's Matrix ID and any aliases configured for that owner.
Both `sending` and `failed` can mean delivery is unconfirmed: `failed` can indicate an expired deduplication window, not a failed delivery.
Check the original Matrix room or thread for delivery before resending; never replay an unconfirmed send.
Remove `room_files` and `sharing` from toolkit lists and delete approval rules specific to their functions.
In each agent's `listen.tools`, remove both toolkit IDs and any `room_files.<function>` or `sharing.<function>` entries.
If `listen.tools` becomes empty, remove the whole `listen` block to stop listening in all its configured rooms, or explicitly list another permitted tool the agent already has to keep listening. Omitting just `listen.tools` defaults to `memory` and `react`.
If `defaults.tools` becomes empty, keep `tools: []` under `defaults`; omitting it restores `scheduler`.
Remove the `room-files` and `sharing` package extras if used, then run the new release's `mindroom config validate`.
Per-agent workspace files, Matrix attachments, and message forwarding are unaffected.

## Automatic startup migrations and upgrade hops

MindRoom migrates storage automatically when it starts. There is no migration command to run and nothing to click.
When a future release declares a higher supported upgrade floor, it will direct older deployments to the designated bridge release. Start MindRoom once on that bridge release and let startup finish before upgrading further. Follow the same hop when restoring a backup from before the floor.

Startup adopts eligible local attachments, Slack watches, Git checkouts, and Docker worker records without requiring those features to run.
If you restore `attachments/` from a backup without restoring `tracking/`, restored records are repaired on first load; delete `tracking/attachment_records_checked.json` to check them at the next start instead.
Legacy knowledge indexes, including verified private knowledge and file-memory indexes, are queued for conversion at startup and can finish in the background.
Private knowledge bases created before v2026.10.53 lack the primary's owner mirror; MindRoom adopts them on the requester's next verified turn rather than trusting worker-writable storage at startup.
Per-room overrides from v2026.11.511 or earlier (`tracking/room_*.json`) move to Matrix room state on each room's first turn.

Before upgrading beyond the bridge, watch the `knowledge_refresh` completion logs (`Knowledge refresh subprocess completed`) and confirm every semantic `publication.json` has a nonempty `settings.vector_store`.
If multiple configured agents share a workspace, startup logs unresolved legacy cursors that depend on conversation history and leaves them unchanged rather than guessing which agent's history they track.
Keep the pre-upgrade backup and investigate these warnings before advancing past the bridge.

The bridge moves legacy Spotify tokens out of the `spotify` credential document and into the OAuth database, leaving tool settings in place. If you roll back to a release that reads tokens from that document, the Spotify connection will need to be re-established there unless you restore its pre-bridge credentials backup.

## Storage format and upgrade hops

MindRoom records each storage volume's format in `tracking/storage_format.json`. The stamp records the format, the MindRoom release that wrote it, and the time it was written. A separate `MINDROOM_SESSION_STORAGE_PATH` has its own stamp; mount both volumes before starting and back up and restore them together.

- **Fresh storage** has no MindRoom runtime state. Logs, configuration and agent workspaces alone do not make a primary volume an existing install. MindRoom stamps fresh storage after startup migrations and the journal import finish without blockers.
- **Existing storage without a stamp** is pre-v1 (v0). This release accepts it and stamps it after the startup migrations converge. If a conversion is skipped or pending, `storage_format_stamp_withheld` lists the blockers. Resolve them and restart before proceeding with the upgrade. Background Chroma knowledge conversion is separate and does not delay the stamp.
- **Storage older than the release supports** stops startup before migration. Stop all writers and back up the volumes. Follow the [bridge steps below](#running-a-bridge-release) for both upgrades and restored backups.
- **Storage newer than the release supports** also stops startup. Install a release that supports the stored version or restore the coordinated backup from before the upgrade. Downgrading in place is unsupported, even if the older binary predates the format check.

The format gate protects `mindroom run` and headless sessions and workflows that use persistent storage. Offline utilities such as `mindroom journal adopt` are not covered. A storage root configured as a broken symlink is reported as corrupt rather than silently recreated.

Run `mindroom doctor` to see each volume's format and any needed upgrade hops. It does not write format stamps and skips checks that could modify storage when a volume is incompatible or corrupt. Do not delete or edit a stamp to bypass a refusal. Fix inaccessible paths or invalid symlinks, or restore a known-good backup.

### Moving primary agent state (storage format v2)

Back up storage and stop the old primary and runners before upgrading. The v2 bridge copies sessions, memory databases, primary browser state, and other known primary-owned agent data into `agent_state/` before removing the legacy copies. Workspaces, including former private workspace roots, stay in place. Separate session volumes and workspace mounts do not move. Allow space for copies of the files being migrated and any pending database conversions. Files with hardlinks into workspaces can continue to use space at their old locations.

An operator-linked `agents/` directory must point to a disjoint directory outside the primary storage root. The migration stops before moving files if the link points into the root, to the root itself, or to an ancestor. For a supported link, workspaces stay in place while legacy primary state is copied into `agent_state/`. The migration refuses links at other workspace namespace boundaries, such as individual agent directories, and refuses nested mounts and special files in state being moved or its destination. Symlinks within workspace contents stay in place. The primary waits for prerequisite record migrations and relocation to finish before opening v2 stores. If startup reports a blocker, inspect the named legacy entry with the old writers stopped and repair it or restore from a known-good backup before retrying. An interrupted copy resumes on restart. Once the migration completes, MindRoom does not import data later added to the workspace trees.

Rollback is unsafe as soon as relocation starts, even if the v1 stamp is still present. Do not use `helm upgrade --atomic` for this transition: an automatic rollback can start an older primary against partially relocated storage. To roll back, stop all writers and restore a coordinated pre-upgrade backup of the affected volumes and databases. Swapping individual `.pre-storage-v2` files cannot undo relocation.

### Running a bridge release

Run the bridge releases named in the error in order, using the same configuration and storage volumes.
Replace the example version `2026.12.300` below with the release named for each hop.
PyPI uses bare CalVer; GHCR image tags have a leading `v`.

**CLI (`uvx`):** Stop the current process, keep your usual `.env` beside `config.yaml`, and use the existing storage path and `MINDROOM_SESSION_STORAGE_PATH` if you have a separate session volume.

```bash
uvx mindroom==2026.12.300 run --config /path/to/config.yaml --storage-path /path/to/mindroom_data
```

For optional extras such as `postgres`, use `uvx --from 'mindroom[postgres]==2026.12.300' mindroom run ...` with the same flags.

**Docker / Docker Compose:** Stop the existing container before starting the bridge with the same volumes, env file, and other options.
For example, if you use the default bind mounts:

```bash
docker stop mindroom
docker run --rm -d --name mindroom-bridge -p 8765:8765 \
  -v ./config.yaml:/app/config.yaml:ro -v ./mindroom_data:/app/mindroom_data \
  --env-file .env ghcr.io/mindroom-ai/mindroom:v2026.12.300
```

Follow `docker logs -f mindroom-bridge` to verify that startup and any background conversions finish cleanly before running `docker stop mindroom-bridge`.

For Compose, run `docker compose stop mindroom`, change the service's `image` to `ghcr.io/mindroom-ai/mindroom:v2026.12.300` without changing its volumes or `env_file`, then run `docker compose up -d mindroom`.

**Kubernetes / Helm:** Upgrade the existing `mindroom-runtime` release using the chart from the bridge release (or a compatible chart) with your existing values, pinning `image.tag` and clearing any pinned `image.digest`:

```bash
helm upgrade mindroom-runtime ./cluster/k8s/runtime --namespace mindroom -f runtime-values.yaml \
  --set-string image.tag=v2026.12.300 --set-string image.digest= --wait --timeout 10m
```

For each hop, wait for startup and any release-specific background conversions noted [above](#automatic-startup-migrations-and-upgrade-hops) (such as `knowledge_refresh` for vector-store conversion) to finish cleanly.
Confirm the expected `format_version` in `tracking/storage_format.json` on every volume before stopping or replacing the bridge.
Only then proceed to the next hop or upgrade to the target release.

## Upgrading to the top-level `judgments` registry

Inline `judgment:` backend blocks on `router`, `participation`, `mid_turn`, `cold_cache`, `contacts`, and reactive trigger triage are removed with no compatibility shim.
Move backend plumbing into the top-level [`judgments`](https://docs.mindroom.chat/configuration/judgments/#judgment-backends) map and leave only the alias name and task `threshold` at each use site:

- Move `provider`, `model` (for `llm`), `timeout_seconds`, and `credentials_service` (for `openai_decisions`) under `judgments.<alias>:`. Registry entries do not accept `threshold`.
- Replace each per-site `judgment:` object with a string alias and move `threshold` to a sibling key at that site (defaults: `router` `0.65`, `participation` `0.5`, `mid_turn` / `cold_cache` / `contacts` / trigger triage `0.8`; ignored by `llm` backends).
- Naming an entry `judgments.default` makes active sites (`router`, `contacts`, enabled `participation` / `mid_turn` / `cold_cache`, and reactive trigger triage when `triage_judgment` is omitted) inherit it automatically, without enabling opt-in agent features. Name entries something else (such as `fast` or `classifier`) if you do not want `router` or `contacts` to opt in automatically, or set `judgment: disabled` on fallback-capable sites (`router`, `participation`, `cold_cache`, `contacts`).
- Agent-wide defaults are now available under `defaults.participation`, `defaults.mid_turn`, and `defaults.cold_cache`; individual agents override only the fields they set, clear inherited nullable fields with explicit `null` (or inherited guidance with `instructions: ""`), and opt out with `enabled: false`.
- `reranker:` stays separate and never inherits `judgments.default`.
- **Reactive triggers with old inline triage:** stored trigger rules in `reactive_triggers.db` that used the old inline `provider` / `model` triage format become unreadable after upgrading. Save their definitions before upgrading if you want to recreate them; afterward they are skipped with warnings, fail any firing with `unreadable_rule`, appear under `unreadable_trigger_ids` in `triggers_read(action="list")` for their owner only, and can be deleted by their owner with `triggers_write(action="delete")`.

## Upgrading from retired browser, Atlassian, and Python toolkits

Remove the old names from `tools` and `worker_tools` before upgrading. MindRoom does not grant replacement capabilities automatically.

- Replace `web_browser_tools` with [`browser`](https://docs.mindroom.chat/tools/web-scraping-and-browser/#browser) and configure the Chromium or desktop target you intend to use.
- Replace the shared-token `jira` and `confluence` tools with [`atlassian`](https://docs.mindroom.chat/tools/atlassian/) and connect the requester's Atlassian Cloud account. Old API tokens and Data Center configurations do not carry over.
- Run Python through a worker-routed [`shell`](https://docs.mindroom.chat/tools/execution-and-coding/#shell), and use [`filesystem`](https://docs.mindroom.chat/tools/execution-and-coding/#filesystem) to read and write files.

Recheck approval rules and any saved scripts that called the old functions.

## Upgrading the knowledge graph store to RelateDB

Upgrading from FalkorDB starts an empty RelateDB store for each scope under `knowledge_graph/relate/`.
The stores rebuild from conversations active within `knowledge_graph.ingest.backfill_days`, with repeated extraction charged to each conversation's requester.
The upgrade leaves the old FalkorDB graph files and ingestion cursors untouched under `knowledge_graph/`.
See [Knowledge Graph](https://docs.mindroom.chat/knowledge-graph/) for details.

## Upgrading embedded RelateDB

Before upgrading, stop all MindRoom processes using the storage directory and back up `knowledge_graph/relate/` and `knowledge_graph/ingestion/` together.
RelateDB 1.5 upgrades 1.0 stores on the first writable open, even if no graph data is written.
RelateDB 1.7 opens existing 1.5 stores without rebuilding graphs, but after 1.7 writes new records, 1.5 cannot reopen them.
To roll back, stop those processes again and replace both directories with their state from the same pre-upgrade backup before restarting the older version.
Downgrading the package alone will not reopen the upgraded stores, and restoring the backup discards graph changes made since the backup.

## Upgrading to the `filesystem` toolkit

The `file` and `coding` tools are now one toolkit, [`filesystem`](https://docs.mindroom.chat/tools/execution-and-coding/#filesystem), with the functions `coding` had.
Configs that list `file` or `coding` in `tools`, `worker_tools`, `contacts.tools`, or `MINDROOM_SANDBOX_PROXY_TOOLS` load unchanged.
An agent whose `tools`, together with the `defaults.tools` it takes, name the toolkit more than once gets one toolkit only when none of those entries has settings and their `defer` and `initial` flags match; otherwise the config fails to load and names both entries, so keep one entry named `filesystem` with the settings you want.
Nothing saved for the old tools is translated, so before upgrading, change what the list below names:

- A `file` entry with a setting of the earlier toolkit fails config loading and names the replacement: `enable_save_file`, `enable_replace_file_chunk`, `enable_read_file`, `enable_read_file_chunk`, `enable_list_files`, `enable_search_files`, and `enable_search_content` are removed and, where they were off, become `exclude_tools` with `write_file`, `edit_file`, `read_file`, `read_file`, `ls`, `find_files`, and `grep`; remove `all`, and set `enable_delete_file: true` only if `all` had turned deletion on and you still want it; `max_file_length`, `max_file_lines`, `line_separator`, `exclude_patterns`, and `expose_base_directory` have no counterpart; and `include_tools` or `exclude_tools` must name the new functions.
- [`tool_approval`](https://docs.mindroom.chat/tool-approval/) rules fail config loading when the first rule that matched `save_file`, `replace_file_chunk`, `read_file_chunk`, `search_files`, or `search_content` is not also the first rule that matches its replacement, naming that rule and the new function; a `list_files` rule loads, because other toolkits still offer that function, and no longer covers `ls`.
- Settings saved from the dashboard for `file` or `coding` stop the agent's `filesystem` toolkit from loading, and its room workspace from being listed, until you delete them, saving any you still want under `filesystem`; settings of the earlier `file` toolkit saved under `filesystem` stop it the same way.
- A contact's tools, a saved subagent profile, the tools chosen for a created agent, and a subagent started before the upgrade that name `file` or `coding` grant nothing: name `filesystem` in them, and start a new subagent instead of continuing the old one.
- A `script` `allowed_tools` list that names `file` or `coding` makes every script launch fail until it names `filesystem`.
- A background tool job that an agent started with `file` or `coding` does not resume after the upgrade, so let running jobs finish first.
- Upgrade workers and the sandbox runner together with the primary.

## Upgrading to a shell that needs a worker

The `shell` tool now refuses commands in the MindRoom process, so an agent with `shell` and no worker, such as one an earlier `mindroom config init` created with `worker_tools: []`, gets an error on every shell call.
To keep running its commands in the MindRoom process, add `allow_shell_without_worker: true` under `defaults:` in `config.yaml`; otherwise route `shell` to a worker as in [Sandbox Proxy Isolation](https://docs.mindroom.chat/deployment/sandbox-proxy/).

## Upgrading from Agent Vault

MindRoom no longer supports Agent Vault; [Agent Keys](https://docs.mindroom.chat/deployment/egress-broker/) injects credentials into worker egress instead, and secrets stored in Agent Vault do not carry over.
Before upgrading, remove `agent_vault_access` from agents' `tools:` lists and `defaults.tools`, because a config that still lists it fails to load, and give agents that need brokered credentials the [`egress_credentials` tool](https://docs.mindroom.chat/deployment/egress-broker/#agent-tool).
In runtime chart values, enable the [egress broker](https://github.com/mindroom-ai/mindroom/blob/main/cluster/k8s/runtime/README.md#egress-broker) and delete `workers.kubernetes.agentVault`, `approvedEgress.parentProxy.enabled`, `approvedEgress.parentProxy.host`, and `approvedEgress.parentProxy.port`, which the chart now ignores; `approvedEgress.parentProxy.bypassDomains` still applies to the broker chain.
A `helm upgrade` of a release that ran the chart-managed Agent Vault server deletes that server, its Jobs, and its data claim, so first back up the volume and its bootstrap Secret if you still need the stored secrets.
Helm leaves behind the CA ConfigMap (`workers.kubernetes.agentVault.workerCaConfigMapName`) and the admin token Secret (default `agent-vault-access-admin`) that the bootstrap Job created, so delete them yourself, and remove the archived `agent-vault-bridge` plugin from `plugins:` if you use it.

## Upgrading to built-in vector memory

MindRoom replaces the embedded Mem0 backend with `vector`, and treats existing `mem0` selectors as aliases.
On startup, after the older team-memory merge, it imports compatible facts with their original IDs and vectors, without paid re-embedding or extraction.
Back up the storage volume before the first upgraded start, and install `mindroom[chromadb]` if automatic dependency installation is disabled and the volume holds legacy memory.
Missing Chroma, unsafe or unreadable sources, and malformed records in an owned scope can block startup even for retired agents, inactive embedding collections and verified private stores.
Fix the reported prerequisite or restore a known-good pre-upgrade backup and restart; MindRoom does not serve a partial import.
Foreign rows and unsupported member copies are not imported and do not by themselves block startup.
The retained Chroma files are not updated, so an older release cannot see native additions, edits, or deletions.
To roll back a cutover, stop MindRoom and restore the full pre-upgrade backup; deleting migration receipts does not recover native changes.
The standalone `mem0` toolkit is unchanged.

Built-in vector memory does not support legacy Mem0-only embedding providers such as `gemini`; the configuration still loads, but semantic recall is unavailable with that setting.
If you used one, back up the storage volume and finish any pending team-memory merge on the old release with the original embedding settings before upgrading or changing the embedder.
Choose a supported `memory.embedder.provider` to restore recall; changing the embedder selects a different collection and does not automatically re-embed or move the old facts.

If you used `memory.llm.provider: openai` with an exported OpenRouter credential, the embedded backend sent extraction to OpenRouter even when an OpenAI credential was also configured.
Vector memory refuses extraction with that combination rather than silently sending memory to OpenAI, and `mindroom doctor` reports it without probing the memory LLM if AI policy permits the `memory.llm` check.
To keep OpenRouter, review the model, endpoint and API key, and replace any fallback list the exported credential activated in `memory.llm.config.models` with a single `memory.llm.config.model` before explicitly setting `memory.llm.provider: openrouter`.
To use OpenAI instead, stop exporting the OpenRouter credential, review the OpenAI endpoint and API key, and choose an OpenAI-compatible `memory.llm.config.model`.
Rerun `mindroom doctor` after changing the configuration.

## Upgrading to shared team memory

Earlier releases kept a copy of each team's memory in every member's storage directory; the first start after this upgrade merges those copies into team memory under `team_memory/` before any agent comes online, and removes each copy it merged from its member; the exceptions below stay where they are.
Each member had extracted every team turn on its own, so each turn keeps the member's extraction that holds the most facts, as a team turn now writes one; a turn only one member stored stays, and file team memory keeps every `MEMORY.md` entry once.
Mem0 copies merge from the agents the config lists with Mem0 memory, the only stores they were read from; to keep the team memories of an agent you switched to `file` or `none` for now, switch it back to `mem0` before upgrading.
A member's team file copy holding anything MindRoom did not write, such as a hand-written line or another file, stays where it is, no longer read, and startup logs a warning starting with `Left` with its path; to keep a note from it, add it to the team's `MEMORY.md` as a `- [id=<unique id>] <note>` line, since team memory finds only such entries.
A member's Mem0 store holding a link or special file, or one Chroma cannot read, is not merged; a `Left` warning identifies the source, which can still block the native import.
Only Mem0 team memories of the configured embedder merge; those an earlier embedder wrote, which the runtime no longer read, stay with a `Left` warning, as does a memory whose embedding size the configured embedder never gives.
A storage error while writing team memory stops startup before any member's Mem0 copy is removed, and the next start merges the rest.
If the [native import](#upgrading-to-built-in-vector-memory) needs a pending team merge, first run a configured MindRoom startup with the original members and embedder, not standalone headless mode.
Startup waits for unresolved merge prerequisites, such as missing Chroma or a configured embedder that cannot supply a needed embedding size.
Fix the reported prerequisite and restart; unsupported copies left behind by a completed merge are not retried as native facts.
Releases from before the shared-team upgrade do not read `team_memory/`; use the pre-upgrade backup to roll back rather than deleting migration receipts.

## Upgrading to progress kept in conversation order

This upgrade needs no action: conversation databases convert at the first start without a backup. Memory auto-flush and knowledge-graph ingestion then convert progress at startup, leaving history-dependent cursors untouched if their conversation database is missing, not ready, or ambiguous because multiple agents share a workspace. The `exploration` automation still converts its progress on its next check.

### Going back from progress kept in conversation order

The release before this one reads the converted databases, but its memory auto-flush and knowledge-graph ingestion then fail on every pass for each agent or graph whose progress converted, logging `Memory auto-flush failed for an agent` or `Knowledge graph ingestion failed for an agent`.
To go back, stop MindRoom, then restore `tracking/memory_auto_flush.json` and each `knowledge_graph/ingestion/<graph>.json` under the storage root from a backup taken before the upgrade, or delete them.
Without those files, auto-flush starts again with the turns after the next start, and ingestion reads the conversations active within `knowledge_graph.ingest.backfill_days` again, which pays for that extraction again.
That release's usage reports also leave out the usage recorded while this release ran.

## Upgrading to one owner per conversation database

The first start after this upgrade converts every conversation database once more before any agent comes online, as the [conversation storage v2](#upgrading-to-conversation-storage-v2) upgrade did, so that each records the agent, team, or internal usage store it belongs to.
A team's database that holds no conversation yet converts when that team next uses it instead.
Each converted database logs one `conversation_converted` record (see [Events](https://docs.mindroom.chat/deployment/operational-log-events/#conversation_converted)).
Conversation history, compaction summaries, session state, pending tool approvals, and usage records carry over.

### Before upgrading to one owner per database

Make sure each disk that holds conversation databases has free space of about twice the total size of their `.db` files.
A database still in the Agno layout, which the [conversation storage v2](#upgrading-to-conversation-storage-v2) upgrade never converted, converts straight to this layout and needs the free space that section gives instead.
A database whose directory lacks the space it needs is not converted: startup logs `conversation_conversion_skipped_store` for it, and every use of it fails with an error naming the database and the bytes it needs until you free the space.
A deploy that rolls back on its own, such as `helm upgrade --atomic`, starts the older release on converted databases, which then moves them aside (see the next section).

### Going back to an older release

Before converting a database, MindRoom copies it byte for byte beside it and never deletes that copy: to `<name>.db.pre-storage-v4` for a database the conversation storage v2 upgrade already converted, and to `<name>.db.pre-storage-v2` for one still in the Agno layout.
A crash or restart during the upgrade leaves the database being converted unchanged, and the next start converts it.
The only way back is to stop MindRoom, replace each `<name>.db` with the copy this upgrade made of it, delete any `<name>.db-journal` beside it, and start the older release.
When a database has both backups, the copy this upgrade made is the newer file.
Everything written since the upgrade is lost: replies, summaries, session state, approvals requested since then, and usage records for that period.
An older release started on converted databases without restoring the backups archives each agent's or team's `sessions/` directory, backups included, as [Incompatible session databases](https://docs.mindroom.chat/deployment/storage/#incompatible-session-databases) describes; move the backups back out of that archive and restore them as above.
Going back below conversation storage v2 from a database that has both restores its `.pre-storage-v2` backup instead, as [Downgrading](#downgrading) describes.
Once you are sure you will not downgrade, delete these backups.

## Upgrading to checked model references and per-agent workspaces

A config whose agent, team, router, room, thread-summary, or enabled voice model names no model under `models` now fails to load instead of failing at the first reply, so run `mindroom config validate` before upgrading and add or rename the missing models; a config with agents and no `router.model` needs a model named `default`.
Every agent now has its own workspace, and a shared agent whose `worker_scope` is `user` or `user_agent` works in it instead of each worker's own scratch directory, so files those workers kept in their scratch directories are no longer the agent's working directory.
Make such an agent [`private`](https://docs.mindroom.chat/configuration/agents/#private-instances) to keep each requester's files apart.

## Upgrading from `MCPTools` plugin toolkits

MindRoom no longer runs plugin toolkits that subclass Agno `MCPTools` (see [MCP servers](https://docs.mindroom.chat/plugins/#mcp-servers)).
Before upgrading, configure each such server under `mcp_servers:` in `config.yaml` as [MCP](https://docs.mindroom.chat/mcp/) describes, and replace the plugin tool's name with `mcp_<server_id>` in agents' `tools:` lists and in `defaults.tools`.
The [community plugins](https://docs.mindroom.chat/plugins/#community-plugins) are not affected.

## Upgrading to conversation storage v2

The first start after this upgrade converts the conversation database of every agent and team, private instances included, and the internal usage database under `system/`, to a new layout before any agent comes online.
Each converted database logs one `conversation_converted` record (see [Events](https://docs.mindroom.chat/deployment/operational-log-events/#conversation_converted)).
The process stays live but becomes ready only after the conversion and the rest of startup finish; [Health & Readiness](https://docs.mindroom.chat/deployment/operational-log-events/#health-readiness) says what each endpoint answers meanwhile.
The conversion is one-way, and downgrading afterwards is not supported.

### Before upgrading

Check that every startup probe asks `/api/health`, as the bundled Helm charts do and [Health & Readiness](https://docs.mindroom.chat/deployment/operational-log-events/#health-readiness) requires.
A deploy that rolls back when readiness times out, such as `helm upgrade --atomic` with its default 5-minute timeout, can roll back mid-conversion and start the older release on converted databases (see [Downgrading](#downgrading)), so raise the timeout or drop `--atomic` for this upgrade.
Make sure each disk that holds conversation databases, under the storage directory or `MINDROOM_SESSION_STORAGE_PATH`, has free space of about two and a half times the total size of their `.db` files.
A database that no release since v2026.10.341 has opened can still hold Agno 2 run blobs or the compaction archive, which the conversion copies first, so it needs up to about three and a half times its size.
A database whose directory lacks the space it needs is not converted: startup logs `conversation_conversion_skipped_store` for it, and every use of it fails with an error naming the database and the bytes it needs until you free the space, after which its next use converts it.

### What carries over

Conversation history, compaction summaries, pending tool approvals, and usage records carry over.
Before converting a database, MindRoom copies it byte for byte to `<name>.db.pre-storage-v2` beside it and never deletes that copy.
A stored run whose data cannot be read is left out of the converted database, logged as `conversation_run_left_out` with its run ID, and kept in the backup.
A crash or restart during the upgrade leaves the database being converted unchanged, and the next start converts it.
Right after converting a database, MindRoom compacts it to return the space its old tables used, when its directory has free space of about twice the converted data.
Without that space the file keeps it until later writes reuse it; with MindRoom stopped, `sqlite3 <name>.db VACUUM` returns it.

### Downgrading

The only way back is to stop MindRoom, replace each `<name>.db` with its `<name>.db.pre-storage-v2` backup, delete any `<name>.db-journal` beside it, and start the older release.
Everything written since the upgrade is lost: replies, summaries, session state, approvals requested since then, and usage records for that period.
The older release drops messages redacted since the upgrade from the restored history before it next replies in that conversation, but edits made since the upgrade are not applied again, so the earlier reply to an edited message can return to the agent's history.
An older release started on converted databases without restoring the backups archives each agent's or team's `sessions/` directory, backups included, as [Incompatible session databases](https://docs.mindroom.chat/deployment/storage/#incompatible-session-databases) describes; move the backups back out of that archive and restore them as above.
Upgrading again converts each restored database again and writes a new backup.

Once you are sure you will not downgrade, delete the `.pre-storage-v2` backups.

## Upgrading to OpenAI SDK 3

OpenAI-compatible and Claude model requests, and the other OpenAI SDK requests [Model Configuration](https://docs.mindroom.chat/configuration/models/#configuration-examples) lists, now verify certificates against the operating system's trust store instead of certifi's bundle.
The published images include system CA certificates.
On a host without them, install them (for example the `ca-certificates` package) before upgrading, or point `SSL_CERT_FILE` at a complete CA bundle, such as certifi's `cacert.pem` with any private CA appended.

## Upgrading to durable reply records

Upgrade while no agent is replying.
Stop the previous backend once in-progress replies have finished, and decide pending tool approvals first: the upgrade cancels every approval of a paused reply still waiting or not yet resumed, while approvals of scheduled calls are kept.
A cancelled approval's card may stay visible, but clicking it does nothing, its reply keeps what it showed, and the request is not answered, so resend it if needed.
A reply that was still streaming when the previous backend stopped may be answered again after the upgrade, sometimes in a new message, and a tool it had already run can run again, so check the room before resending that request.

## Upgrading to Nio 1.0

Existing deployments upgrade automatically during normal startup.
Stop the previous backend, install the new release, and start it with the same configuration and storage root.
No journal archival, database reset, or `mindroom journal adopt` command is required.
If you customized `MINDROOM_MATRIX_SYNC_CACHE_WRITE_GRACE_SECONDS`, replace it with `MINDROOM_MATRIX_INGESTION_GRACE_SECONDS`.

### What the automatic migration preserves

The event journal is upgraded in place on both SQLite and PostgreSQL, keeping message history, redactions, and handled-turn records, so restarts do not produce duplicate replies.
Configuration, credentials, workspaces, memories, knowledge stores, and agent sessions are untouched.
Matrix accounts, device IDs, encryption keys, and device trust remain intact.

### What does not continue

Replies and tool approvals left unfinished before the upgrade are abandoned and do not resume.
An old approval card may stay visible but cannot be approved.
A tool action that already ran is not undone, so check its result before retrying it manually.

On first startup each room's existing history is loaded as context only and does not trigger replies or commands, including encrypted messages whose keys arrive later.
Messages sent during the downtime can therefore stay unanswered; resend any request you still want handled once startup completes.
Later messages are handled normally.
The old `tracking/room_member_joins.json` file is no longer read, and existing room members are not onboarded again.

### Device recovery after the upgrade

Normal restarts reuse the existing Matrix device.
If the homeserver reports a soft logout, MindRoom renews credentials for the same device with the configured authentication method, without losing pending work or encryption keys.

MindRoom never replaces a device automatically.
If the device store is missing, restore the deployment's matching storage backup before restarting.
A hard logout, a deleted server device, a changed returned identity, corrupt storage, or an unknown storage format requires operator recovery.
Clearing the journal or the crypto directory is not a supported repair, because a Nio 1.0 device session is bound to its journal.
Preserve the failed deployment's state while recovering it, because pending input and attempted deliveries may still need reconciliation.

### Rolling back

Changing only the image back to an older release is unsafe once the new release has opened persistent storage, because older releases can write to upgraded crypto stores and do not reliably reject the newer records.
Before upgrading, stop all primary, worker, script, and background writers and take one coordinated backup of configuration, credentials, workspaces, memories, the event journal, every Matrix device store and trust sidecar, continuity files, and session storage, including separately mounted session and state volumes.
Verify that this backup can be restored before proceeding.
To roll back, stop all writers and keep ingress closed, set the failed upgraded state aside, and restore the complete backup before starting the previous release.
Restore the journal and device stores together, because each is upgraded separately and a device session is bound to its journal.
Keep the set-aside upgraded state, because user work and tool actions after the upgrade may not exist in the restored backup.

## Private storage migration

Private storage created by v2026.9.32 or earlier uses older requester directory names.
The first primary startup of a release with this migration moves every verified private scope to its current path before accepting traffic.
Current and empty storage need no migration and trigger no worker checks.

### Before upgrading

1. Pause new requests and scheduled work, then drain active responses, tool calls, shell commands, and background processes.
   Stop every writer through the deployment lifecycle, including the previous primary, independent controllers, supervised processes, managed Docker or Kubernetes workers, and external runners.
   Disable worker creation, restart policies, and external reconciliation until the migration finishes, because MindRoom cannot fence older binaries or the control plane.
2. Remove managed Docker worker containers, including stopped ones, while keeping their host state and credential directories.
   For Kubernetes, delete every worker Deployment and ReplicaSet and wait until every worker Pod, including terminating Pods, is gone; scaled-down controllers still block migration.
   The check covers every resource labeled `mindroom.ai/worker-id` in the configured worker namespace, whatever primary owns it, so deployments sharing that namespace must coordinate this quiet window.
3. Back up primary storage, session storage, and worker state together while writers are stopped.
4. Mount the original volumes at the same configured primary and session paths.
   When `MINDROOM_SESSION_STORAGE_PATH` is set, make sure that volume is available before starting.
5. Start the new primary with worker creation still disabled externally.
   When a move is needed, startup checks that no workers exist before changing anything; it never stops or deletes workers itself.
   A worker API failure, missing permissions, or remaining workers stops startup.
6. Resume admission, scheduling, and worker creation only after startup succeeds.

Kubernetes primary service accounts need `list` on `deployments` and `replicasets` in the `apps` API group and on `pods` in the core API group, within the configured worker namespace.
The runtime chart's worker-manager Role includes these permissions, so apply the updated Role before starting the upgraded primary; externally managed RBAC must grant the same.

Static external sandbox runners must be stopped separately.
For the migration startup, remove `MINDROOM_SANDBOX_PROXY_URL` from the primary configuration after stopping the runner, because a configured external runner blocks the migration.
Restore the setting and restart the runner after the migration finishes.

### What changes

Files, databases, credentials, workspaces, and histories keep their contents.
Each old directory name stays behind as a relative symlink to its new directory, so absolute workspace paths and script shebangs keep working.
Keep these links when backing up and restoring the volumes; they are not recreated if lost.
Worker credential directories are not moved.

If a private scope has only a legacy in-scope owner record, the move preserves its paths but does not grant primary ownership. Discovery and thread exports resume when the matching requester next materializes that scope on an authenticated turn.

Private scopes without an owner record, which older releases could create, are left in place with the warning `Preserving private scope without an owner record; not migrating`.
They are not attached to the requester's new private scope.
Recover that history manually only after independently verifying its owner, with all writers stopped.

While a move is pending, its scope contains `.mindroom-private-storage-migration.json`, which holds private owner information; never delete or copy it.

### Interrupted or rejected startup

Restart the primary with the same mounted data and configured paths to resume an interrupted migration; remounts that keep the same directories are fine.
Do not create destination directories or start other writers during recovery.

An entry under `private_instances` whose ownership cannot be verified is left untouched with the warning `Leaving an invalid private storage entry untouched; not migrating`, and startup continues.
Startup stops with an error starting with `Private storage migration:` for conflicts it cannot leave aside, such as a missing or overlapping volume, two scopes claiming the same owner, session-only data without a primary scope, or nested mounts.
Correct the reported conflict with all writers stopped, then restart.

Once every verified move finishes, startup writes `tracking/private_storage_migrated.json` and later starts skip the migration.
To migrate an entry that was left untouched, fix it with all writers stopped, delete that file, and restart through the quiet window above.

There is no migration CLI or automatic rollback.
To return to an older release, stop all writers and restore the coordinated backups together before starting it.

## Membership Access Migration

See [Access Control](https://docs.mindroom.chat/authorization/#configuration) for the membership access schema.

Loading a single-file configuration that still uses retired access fields converts it automatically.
MindRoom validates the result, replaces `config.yaml`, removes the retired fields, keeps explicit new-schema values, and saves the original once as `config.yaml.pre-membership-access`.
The rewritten YAML loses comments and hand formatting; the backup keeps both.
When `config.yaml` is a single-file Docker bind mount that cannot be replaced, loading stops and asks you to run `mindroom config migrate --path <host-config.yaml>` on the host.

If the migration is rejected, replace non-concrete identity grants with concrete Matrix user IDs, replace unresolved room IDs or aliases with managed room keys, and remove `authorization.agent_reply_permissions` entries for agents or teams that no longer exist, then retry.

Configurations that use `!include` are not migrated.
When retired access fields and `!include` appear together, loading fails with `Automatic access migration does not support !include configurations` and changes no files.
Remove the includes or migrate the combined configuration by hand before retrying.

## Upgrade and reset limits

Smaller changes that need operator action:

- **Host browser files**: primary-process browser profiles live in each agent's state root, and `<storage>/browser-profiles` is not read; sign in again, then delete that directory.
  Default host browser screenshots, PDFs, and downloads live in `browser/` in each agent's state root, and `upload` does not accept files left in `<storage>/browser`; move any you still need into the agent workspace, then delete it.
- **Browser egress proxy**: Chromium in the host, headless worker, and Computer browsers and in `crawl4ai` tunnels every connection, plain HTTP included, through the configured egress proxy with HTTP `CONNECT`.
  The proxy must allow `CONNECT` to ports 80 and 443, and for the primary also to IP addresses; the chart-managed approved egress proxy needs the [minimum proxy image version](https://docs.mindroom.chat/deployment/approved-egress/#enable-with-the-runtime-chart).
  In a sandbox runner, set every proxy variable, or only `all_proxy`, to the same HTTP(S) proxy, or the browser does not start.
  See [Egress Proxy for Browsers](https://docs.mindroom.chat/tools/web-scraping-and-browser/#egress-proxy-for-browsers) for the full rules.
- **Legacy Mem0 history**: Built-in vector memory stores facts in `vector_memory/`; it does not read the retained per-agent `mem0/` history.
  MindRoom does not read `history.db` from Mem0's own directory (`~/.mem0/`, or `MEM0_DIR` when set) either, unless an agent uses the optional [`mem0` tool](https://docs.mindroom.chat/tools/memory-and-storage/#mem0) without an API key.
  That history can hold deleted memories.
  `mem0` is now a reserved name, so an agent whose `private.root` starts with `mem0` fails config load until you rename it.
- **Boolean tool settings**: stored tool config values for boolean fields, including credential seeds read from environment variables or files, must be JSON booleans, JSON `null`, or exactly `true` or `false`; any other value makes the tool fail to load with an error naming the field.
- **Retired Agno settings and unsupported model keys**: when you upgrade, delete `learning` and `learning_mode`, `compress_tool_results`, and the `website` tool's `knowledge` option from `config.yaml`, since each fails config load.
  Configs created by older `mindroom config init` runs set `learning: false` on the `mind` agent.
  The `learning/<agent>.db` databases that Agno Learning left under agent state roots are unused, and you can delete them.
  Also delete every `extra_kwargs` key a model's provider does not accept, such as the retired Agno setting `retries` or a misspelled key, on every model, including models no agent uses; [Extra Kwargs](https://docs.mindroom.chat/configuration/models/#extra-kwargs) lists the accepted keys.
- **Tool settings that took Python objects**: delete these settings, which no config value could supply, from every tool entry in `config.yaml`, since each fails config load: `db_engine` and `tables` of `sql`, `connection` of `postgres`, `connection` and `config` of `duckdb`, `duckdb_connection` and `duckdb_kwargs` of `csv`, `obb` of `openbb`, `safe_globals` and `safe_locals` of `python`, `reddit_instance` of `reddit`, `knowledge` of `wikipedia`, `sandbox_options` of `e2b`, and `workspace_config`, `connected_account_ids`, `metadata`, `processors`, and `logging_level` of `composio`.
  Values saved for them in the dashboard are ignored.
- **Unknown config keys**: every section of `config.yaml` except free-form maps, such as a plugin's `settings` and `memory.llm.config`, rejects keys MindRoom does not define, so a misspelled or leftover key, such as one under `memory`, `models`, `knowledge_bases`, `voice`, `router`, `plugins`, `authorization`, or an agent's `private` or `compaction`, fails config load with `Unknown key` even when nothing uses it; before upgrading, run the new release's `mindroom config validate` and delete or correct each key it names.
- **Sandbox runner release**: a `static_runner` sandbox runner from a release with another worker protocol, such as a Compose `sandbox-runner` service that was not pulled again, is refused and the calls routed to it fail, so upgrade it together with the primary (see [Keeping worker versions matched](https://docs.mindroom.chat/deployment/sandbox-proxy/#keeping-worker-versions-matched)).
- **Model providers**: a model whose `provider` is not one of the [supported providers](https://docs.mindroom.chat/configuration/models/#supported-providers) fails config load, even when no agent uses it, so `mindroom run` and the dashboard do not start until you fix or delete that model in `config.yaml`; this includes models saved earlier with Together, Mistral, Perplexity, Cohere, or xAI.
- **Model names**: a model key under `models` may contain only letters, digits, `:`, `_`, and `-`, so a key such as `gpt-6.2` fails config load even when no agent uses it, and `mindroom run` and the dashboard do not start until you rename it, as [Model Config Fields](https://docs.mindroom.chat/configuration/models/#model-config-fields) describes, and update every reference to it.
- **Restart resume setting**: `defaults.auto_resume_after_restart` is removed and fails validation, so delete it from `config.yaml`; a reply interrupted by a restart always continues in the same message.
- **Delegation records**: a delegation still running during the upgrade finishes normally, but its workspace `run.json`, `events.jsonl`, and `transcript.md` stop updating.
- **Background tool jobs on by default**: a config without `background_tool_jobs` turns on [background jobs](https://docs.mindroom.chat/tools/agent-orchestration/#background-jobs), so a tool call can continue in the background and most gated calls ask from their job instead of pausing the reply until the decision; to keep replies waiting for every call and pausing for approvals, set `background_tool_jobs.enabled: false` and restart MindRoom.
  Every reply of an agent whose tools offer a function named `job` fails while background jobs are on, because [that name is reserved](https://docs.mindroom.chat/tools/agent-orchestration/#background-jobs); rename that function or turn background jobs off.
- **Pending tool approvals after going back**: once this release has opened a conversation, an earlier release cannot resume a reply in it that waits for a tool approval, and approving it there fails; answer pending approvals before going back, or ask again afterwards.
- **Knowledge index state**: the first start converts each semantic knowledge base's index in place, and older releases cannot read the converted index, so going back to one rebuilds every semantic base from scratch, embedding every file again, and its search is unavailable until that rebuild finishes.
- **MCP gateway and shared agents**: the [MCP gateway](https://docs.mindroom.chat/deployment/mcp-gateway/#agent-eligibility) no longer offers agents whose worker scope is `shared` or unset, so their users lose gateway access to them and saved selections of them stop working.
  To restore an agent, set `mcp_gateway_shared_credentials: true` on it or give it `worker_scope: user` or `user_agent`.
- **Retired prompt overrides**: a [`prompts`](https://docs.mindroom.chat/configuration/#built-in-prompt-overrides) entry for `DEFAULT_UNSEEN_MESSAGES_HEADER`, `INTERRUPTED_PARTIAL_REPLY_HEADER`, `MIXED_PARTIAL_REPLY_HEADER`, or `PREVIOUS_CONVERSATION_THREAD_HEADER` fails validation as an unknown prompt, so delete it from `config.yaml`; no prompt rendered these headers, so removing them changes no text a model reads.
- **Dedicated workers**: the upgrade replaces every Docker and Kubernetes worker once on its next use, which ends background shell commands running in it.
  Kubernetes background scripts still running during the upgrade are interrupted when MindRoom starts again instead of resuming; start them again.
- **Credentials from the environment**: the first start, or `mindroom doctor`, deletes the credential files earlier releases copied from provider-key variables, `OLLAMA_HOST`, `GITHUB_TOKEN`, `EMBEDDER_API_KEY`, `GOOGLE_APPLICATION_CREDENTIALS`, and credential seeds; MindRoom now reads those values from the environment at each start (see [Credentials from the Environment](https://docs.mindroom.chat/oauth-framework/#credentials-from-the-environment)).
  Before upgrading, set again any such variable you removed after MindRoom imported it, or save that credential in the dashboard, or the key stops working; startup logs each removed service whose variable is no longer set.
- **Docker worker config**: Docker workers get the config MindRoom has applied, and `MINDROOM_DOCKER_WORKER_HOST_CONFIG_PATH` only says where that config's directory is on the Docker host; a separate file at that path is no longer read, so move any worker-only settings into `config.yaml`.
- **Public address setting**: `MINDROOM_BASE_URL` is removed and `mindroom run` refuses to start while it is set, so before upgrading, move its value to `MINDROOM_PUBLIC_URL` unless that is already set, and delete it.
- **Room references**: `rooms`, `room_thread_modes`, an automation's `room`, the keys of `room_models`, and the keys of `room_thread_summary_models` other than agent and team names must name a room MindRoom can find, so a `#` alias of a room MindRoom did not create, or a room key no agent, team, or top-level `rooms` lists, now fails config load and `mindroom run` refuses to start.
  Run the new release's `mindroom config validate` and replace each reference it names with a room key or the room's `!` room ID, as [Rooms](https://docs.mindroom.chat/rooms/#configuration) describes.

### Compaction History

Downgrading below the release that keeps [compacted runs](https://docs.mindroom.chat/configuration/history/#agent-compaction-settings) in the conversation database beside their summaries is unsupported: older releases replay every compacted run again, and compaction state they write is never adopted again.

When upgrading from v2026.9.314 or earlier, runs that those releases deleted during compaction are not recoverable.
Summaries compacted by those releases record no per-run provenance, so redacting an event they may contain still clears that conversation's summaries and all of its runs.

### Workspace-only worker mounts

From v2026.9.327, dedicated Docker and Kubernetes workers mount only agent workspaces.
Drain worker activity before upgrading, because the upgraded primary stops every older worker before serving, ending its tool calls, shells, background scripts, and CLI sessions.
Until those workers are gone, startup fails and the primary restarts, so the Docker daemon or Kubernetes API must be reachable.
Upgrade worker images together with the primary, because Docker and Kubernetes refuse worker images from older releases.
Rolling back to v2026.9.326 is safe when the Docker and Kubernetes worker images roll back with the primary; upgrading again stops those workers at startup.

Before upgrading, check two limits:

- `private.root` cannot start with a name the primary writes beside the private workspace, listed under [Private Fields](https://docs.mindroom.chat/configuration/agents/#private-fields); such a configuration fails validation, so rename the root first.
- Knowledge files above 64 MiB are left out of every knowledge base, including operator-managed ones, and the next refresh removes their existing vectors; find them with `find <knowledge folder> -type f -size +64M`.

Older workers could write agent state roots, so after the upgrade check those roots for links they may have planted, running each command once with GNU find:

```bash
find "$STORAGE/agents" -mindepth 2 -type l -print -o -type d -regex "$STORAGE/agents/[^/]*/workspace" -prune
find "$STORAGE/private_instances" -mindepth 2 -type l -print -o -type d -regex "$STORAGE/private_instances/[^/]*/\([^/]*\)/\1_data" -prune
find "$STORAGE/agents" "$STORAGE/private_instances" -type f -links +1 -print
```

The first two commands skip links inside workspaces, which belong to the workers, and the verified old-name aliases directly below `private_instances`.
Remove every link they print, including a workspace that is itself a link, and inspect hard-linked files for data copied out of another instance.
The second command assumes the default `private.root` of `<agent>_data`.
When some agents set another root, pair every private agent with its root, default ones included, in one alternation such as `-regex "$STORAGE/private_instances/[^/]*/\(notes/notes_data\|mail/inbox\)"`; separate runs per root would print other agents' workspace links, and roots listed without their agents would skip same-named directories under other agents.

### Config-free runners and workers

The `static_runner` sidecar and dedicated Kubernetes workers do not mount the primary's config; they receive the agent settings they need with each request.
The runtime chart's `workers.kubernetes.configMapName`, `configKey`, and `configPath` values and the matching `MINDROOM_KUBERNETES_WORKER_CONFIG_*` settings are removed.
Background scripts still running on Kubernetes workers during the upgrade are interrupted once when the primary starts.
Kubernetes workers pick up the new pod template when they are next recreated.
Plugin directories beside a file-sourced config are not visible to the sidecar or Kubernetes workers, so install proxied plugins as Python packages in the runner image.

### Requester-scoped worker keys

v2026.9.33 changed the key of every `user` and `user_agent` worker, and workers from earlier releases are not reused or migrated.
After upgrading from an earlier release, reprovision every existing `user` and `user_agent` worker.
OAuth connections made for those scopes by ordinary Matrix IDs such as `@alice:example.org` keep working; reconnect any other integration connected for those scopes.
Shared and unscoped workers are unaffected.
