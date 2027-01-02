# Matrix Integration

This page covers how MindRoom appears on Matrix: the accounts it creates, mentions, end-to-end encryption, managed avatars, TLS trust, and sync tuning.
Room creation and room policy are covered in [Rooms](https://docs.mindroom.chat/rooms/), and Matrix environment variables in [Configuration](https://docs.mindroom.chat/configuration/#matrix).

## Why Matrix?

Every agent is an ordinary Matrix user, so you can reach it from any Matrix client, on any federated homeserver, in end-to-end encrypted rooms, and from Discord, Slack, Telegram, and other networks through [bridges](https://docs.mindroom.chat/deployment/bridges/).

## Agent Users

Each agent and team has its own Matrix user, created automatically at startup.
One more account, shown as "MindRoom", administers the rooms in `config.yaml` and answers nobody.
Account credentials are stored in `matrix_state.yaml` in the storage directory (default `mindroom_data/`).

In chat, address an agent or team by its configured key, such as `@assistant`.
MindRoom requests localparts such as `mindroom_assistant`, or an agent's [`matrix_username`](https://docs.mindroom.chat/configuration/agents/#configuration-options), but the account recorded in `matrix_state.yaml` is authoritative, so an agent's actual Matrix ID (for example `@assistant_live:example.com`) can differ from the requested one.

`MATRIX_MANAGED_ACCOUNT_AUTH` selects how these accounts authenticate:

- `password` (default) generates a separate password for every account and uses normal Matrix registration and login.
- `appservice` registers passwordless accounts inside an exclusive application-service namespace and gives each account its own device token for encryption and sync.
  First register an application service with the homeserver whose exclusive user namespace covers every account MindRoom manages, then supply that registration's `as_token`.
  Provide exactly one of `MATRIX_APPSERVICE_TOKEN` or `MATRIX_APPSERVICE_TOKEN_FILE`; setting either one without `MATRIX_MANAGED_ACCOUNT_AUTH=appservice` stops startup.
  The application-service token is used only to register accounts and log in new devices; the [`matrix_user`](https://docs.mindroom.chat/tools/matrix-and-attachments/#matrix_user) tool uses the owner's active [Encrypted rooms](https://docs.mindroom.chat/tools/matrix-and-attachments/#encrypted-rooms) device on a generated personal agent, then the requester’s saved Matrix login, and the token of a separate application service only if no login is saved.
  MCP gateway calls skip the owner's device and use the saved login or, if none is saved, the separate application service where supported.
  After switching an existing install to `appservice`, stored passwords are removed from `matrix_state.yaml` once each account logs in.

### Use an Existing Matrix Account

An agent can take over a Matrix account that already exists, such as one another agent platform used, and keep its Matrix ID and rooms.
Before the agent's first start, while `matrix_state.yaml` has no entry for the agent, add the account under `accounts` with its localpart and password:

```yaml
accounts:
  agent_assistant:  # agent_<agent key>
    username: jarvis
    password: the-account-password
```

MindRoom then logs in to that account instead of registering one.
With `MATRIX_MANAGED_ACCOUNT_AUTH=appservice`, leave out `password`; the account must be inside the application service's exclusive user namespace.
In `config.yaml`, list every room the account should stay in under the agent's `rooms` by room ID, because an agent leaves joined rooms it is not configured for, except direct messages.
Room IDs in `rooms` grant no conversation access, so admit the people in those rooms through the agent's [`access`](https://docs.mindroom.chat/authorization/#responder-access), such as `access.users`.
Stop the other platform from using the account first, or both will answer.
An adopted account needs no `matrix_username`.
With password auth, a `matrix_username` that names an existing account stops startup with `Matrix account collision` instead of taking it over; with `appservice` auth, MindRoom takes over an existing account inside its namespace.

## Internal User

The optional `mindroom_user` section configures MindRoom's internal Matrix user account; omit it for hosted or public profiles.

```yaml
mindroom_user:
  username: mindroom_user
  display_name: MindRoomUser
```

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `username` | string | `mindroom_user` | Matrix localpart, without `@` or a domain, using lowercase letters, digits, `.`, `_`, `=`, `-`, or `/`; it must not match an agent, team, or owner account |
| `display_name` | string | `MindRoomUser` | Display name, changeable at any time |

Set `username` before first startup.
Changing it after the account exists stops startup with `mindroom_user.username cannot be changed after the internal Matrix account has been created.`
Hosted provisioning can return a different actual Matrix ID, which MindRoom then uses.

## Mentions

In agent replies and other messages MindRoom sends, two forms become real Matrix mentions that render as clickable links and notify the agent or team:

- `@calculator`, the configured agent or team key.
- `@actual_calculator:localhost`, the agent's current full Matrix ID.

`@mindroom_calculator`, the `mindroom_` prefix plus the key, also mentions the agent's or team's current account.
Any other bare account localpart, such as `@actual_calculator`, is not a mention.
Any other valid full Matrix ID, such as a human user or an agent's old account like `@mindroom_calculator:localhost`, becomes a mention of that exact account and does not reach the agent's current account.

## End-to-End Encryption

<video controls playsinline preload="metadata" aria-label="An agent answers in an end-to-end encrypted room with a value hidden as a spoiler, then the !e2ee diagnostics" style="width: 100%" poster="https://github.com/user-attachments/assets/bfbbeb4c-caf8-474c-881d-81b49dcb7d8e">
  <source src="https://github.com/user-attachments/assets/17367fc0-2252-452e-ab25-1ca9030b8439" type="video/mp4">
</video>

Agents fully participate in encrypted rooms: they read encrypted text, media, and thread history, and they reply encrypted.
To encrypt managed rooms, set `encrypted: true` in their [room policy](https://docs.mindroom.chat/rooms/#room-policy).
Enabling encryption on a Matrix room is irreversible.

Each agent cross-signs its own device, so clients that only share room keys with cross-signed devices (MSC4153) keep sharing them with agents.

### `!encrypt`

Enable end-to-end encryption for the current room.

```
!encrypt
!encrypt confirm
```

`!encrypt` explains what enabling encryption means for the room without changing anything.
`!encrypt confirm` enables encryption and is restricted to Matrix room admins.
A MindRoom account in the room also needs permission to change room state; otherwise the command answers `I need moderator rights in this room to enable encryption.`, and a room admin can enable encryption from their own Matrix client.
Any other failure asks you to run the command again.
People invited to an encrypted room later can read earlier messages if the room's history setting is `shared` or `world_readable`: the inviter's app or MindRoom account passes on the keys.
Messages sent while the setting was `invited` or `joined` stay hidden from them, and so do messages agents sent before MindRoom supported this.
People who join without an invite cannot read earlier messages.

### `!e2ee`

Show encryption diagnostics for the current room.

```
!e2ee
```

The report includes the room's encryption state, the responding bot account and device, the encryption store status, cross-signing status, and decryption-failure counters since startup.
Use it when an agent seems to ignore messages in an encrypted room.

### Troubleshooting Undecryptable Messages

When an agent cannot decrypt a message from an authorized sender, it logs a `matrix_event_decryption_failed` warning and posts one notice for that message's encryption session asking the user to resend.
The notice replies to that message where an agent reply would go: in the message's thread, in the thread of the message an edit or reply targets, or in a new thread under the message.
When none of these is known, for example when the edited message cannot be found or the homeserver does not answer within 10 seconds, the notice is a plain reply.
In `thread_mode: room` rooms, agent replies stay in the room timeline, but this notice still starts or joins a thread, because MindRoom Chat opens room-mode rooms in its Threads view, where room-level notices are hidden.
Only one agent posts the notice, even in multi-agent rooms.
Resending normally fixes it, because the sender's client then shares a new key with the agent.
Decryption-failure counters also appear on `/api/health` under `e2ee`.

If a bot's encryption store under `mindroom_data/encryption_keys/` is lost, that agent does not start, and `mindroom doctor` reports the missing store.
Restore the matching storage backup before restarting, as described in [Device recovery](https://docs.mindroom.chat/deployment/upgrades/#device-recovery-after-the-upgrade).

### Delivery Policy

Encrypted messages from agents are always shared with the room members' unverified devices.
MindRoom has no device-verification flow, so requiring verified devices would make every reply in an encrypted room fail.

## Managed Avatars

Every agent, team, and managed room gets a Matrix avatar by default, chosen from the painted stock avatars in the [MindRoom assets repository](https://github.com/mindroom-ai/assets/blob/main/avatars/painted/README.md).

- An agent named after a stock avatar (for example `mind`, `code`, `research`, `writer`, or `email`) uses that picture, and any other agent or team receives a stable stock avatar chosen from its name.
- A room served by exactly one agent or team shows that entity's avatar, and any other room receives a stable stock avatar chosen from its key.
- The root Matrix Space uses `avatars/spaces/root_space.png` when present and otherwise the stock `mind-logo` image.
- Avatars are set only where the Matrix profile or room has none, so pictures you set yourself are kept.
- Room avatars are chosen only when a room is created, so run `mindroom avatars sync` to fill in existing rooms.
- A failed stock avatar download is retried at the first start after 24 hours, or immediately for rooms and the root Space by `mindroom avatars sync`.

To choose a picture, place a PNG at `avatars/<agents|teams|rooms|spaces>/<name>.png` next to `config.yaml`; containerized deployments read these overrides from `<storage>/avatars/` instead.
Run `mindroom avatars sync --force` to reset every managed room and the root Space to its default avatar: its own file, its single agent's or team's avatar, or its stock pick.

`mindroom avatars generate` creates a custom avatar file for every entity without a workspace or bundled avatar file, using `gpt-6.3-astra` to write prompts and `gpt-image-2.6-sunburst` to render them; it requires only `OPENAI_API_KEY` or `OPENAI_API_KEY_FILE`.
Run `mindroom avatars generate --force` to overwrite existing workspace avatar files after changing prompts or styles.
Override the generation styles with the root `prompts` block:

```yaml
prompts:
  AVATAR_CHARACTER_STYLE: "professional AI avatar portrait, abstract geometric silhouette"
  AVATAR_ROOM_STYLE: "minimalist wayfinding icon, precise geometry, strong silhouette"
  AVATAR_AGENT_SYSTEM_PROMPT: "You are creating distinctive visual elements for a professional AI agent avatar."
  AVATAR_TEAM_SYSTEM_PROMPT: "You are creating distinctive visual elements for a professional AI team avatar."
  AVATAR_ROOM_SYSTEM_PROMPT: "You are creating a refined, minimalist icon design for a room avatar."
```

## TLS Trust

MindRoom trusts OpenSSL's default CA file and directory plus certifi's public roots for the homeserver.
For a homeserver behind a private CA, set `SSL_CERT_FILE` or `SSL_CERT_DIR`; each replaces the matching OpenSSL default location, and setting either one stops MindRoom from adding certifi's roots.
A homeserver certificate that fails verification stops startup with an error naming the homeserver and the verification failure.

Requests to the hosted provisioning service always verify its certificate, whatever `MATRIX_SSL_VERIFY` says.
For a provisioning service behind a private CA, set `SSL_CERT_FILE` or `SSL_CERT_DIR` in the process environment.

## Matrix Sync

```yaml
matrix_sync:
  mode: classic
  sliding_timeline_limit: 100
  max_response_bytes: 16777216
  max_pending_bytes: 67108864
```

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `mode` | `classic` or `sliding` | `classic` | `classic` uses `/v3/sync`; `sliding` uses MSC4186 Simplified Sliding Sync and requires a homeserver that advertises it |
| `sliding_timeline_limit` | integer ≥ 1 | `100` | Per-room timeline window for Sliding Sync |
| `max_response_bytes` | integer ≥ 1 | `16777216` (16 MiB) | Maximum HTTP sync response size per bot |
| `max_pending_bytes` | integer ≥ 1 | `67108864` (64 MiB) | Maximum size of received events waiting to be processed per bot |

Choose `mode` before first startup, because each bot's stored sync state stays bound to the mode it first used.
A Matrix-enabled process refuses live changes to `mode`, even when no bots are running.
If existing bots fail to start after restarting with a different mode, restore their stores' original `mode` in YAML and restart MindRoom.
A bot starting for the first time under the changed mode can bind its new store to that mode.
Restoring the original mode will not recover that bot, because a single Matrix-enabled process cannot open stores bound to different modes.
Reloading changes to the sync limits restarts running bots.

If a large initial sync exceeds the response limit, raise `max_response_bytes` enough to fit it.
If processing received events exceeds the pending limit, raise `max_pending_bytes`; stored events can take more space than the HTTP response, so raising the response limit may also require raising the pending limit.
Each bot has its own sync session, so allow enough memory and disk space when raising these limits.
Large initial syncs may also need more startup time: `MINDROOM_MATRIX_SYNC_STARTUP_TIMEOUT_SECONDS` sets the first-sync allowance.
