# Hosted Matrix + Local Backend

In this setup the Matrix homeserver and chat UI are hosted at `mindroom.chat`, and only the MindRoom backend runs on your machine.
This page covers pairing that backend with your MindRoom Chat account (`mindroom connect`), the credentials pairing saves, what the hosted server can see, and how to point the same flow at your own deployment.
For prerequisites and first-run install steps, see [Getting Started](https://docs.mindroom.chat/getting-started/#recommended-your-computer-mindroom-chat).

## What Runs Where

| Component | Runs on | Purpose |
|----------|---------|---------|
| `chat.mindroom.chat` | Hosted web app | Login and pairing approval |
| `mindroom.chat` | Hosted Matrix + provisioning API | Matrix transport and agent account registration |
| `uvx mindroom run` | Your machine or server | Agent orchestration, tools, model calls |

`mindroom config init` (default `--matrix-server mindroom.chat`) and first-run `mindroom run` write the hosted defaults to `~/.mindroom/.env`: `MATRIX_HOMESERVER=https://mindroom.chat`, `MATRIX_SERVER_NAME=mindroom.chat`, and `MINDROOM_PROVISIONING_URL=https://mindroom.chat`.
`mindroom run` pairs automatically before starting when it uses hosted `mindroom.chat` or `MINDROOM_PROVISIONING_URL` is set, and none of `MATRIX_REGISTRATION_TOKEN`, `MATRIX_REGISTRATION_SHARED_SECRET`, or saved pairing credentials are present.
After pairing, MindRoom creates its agent accounts on `mindroom.chat`, joins or creates the configured rooms, and starts answering.
While `run` waits for approval, the API port answers health and readiness probes, so container health checks do not restart it with a new code (see [Health & Readiness](https://docs.mindroom.chat/deployment/operational-log-events/#health-readiness)).
To run code-execution tools in Docker workers on the same machine, see [Dedicated Docker workers](https://docs.mindroom.chat/deployment/sandbox-proxy/#host-machine-dedicated-docker-workers-mindroom_worker_backenddocker).

## connect

`mindroom connect` pairs this machine with your MindRoom Chat account without starting MindRoom.
You usually do not need it, because `mindroom run` pairs automatically and prints a new link whenever the previous one expires.

```bash
mindroom connect
```

| Option | Effect | Default |
| --- | --- | --- |
| `--provisioning-url URL` | Provisioning service to pair with | `MINDROOM_PROVISIONING_URL`, else `https://mindroom.chat` |
| `--client-name NAME` | Name for this machine in the list of paired installs | Host name |
| `--persist-env` / `--no-persist-env` | Save the credentials to `.env` next to `config.yaml`, or only print them as `export` lines | `--persist-env` |
| `--open-browser` | Open the approval link in the default browser | Off |
| `--path`, `-p` | Config file whose `.env` receives the credentials | Auto-detected |
| `--force` | Pair again without asking when this machine is already connected | Off |
| `--graceful-cancel` | SIGTERM while waiting exits with code `130` without saving (used by the macOS app) | Off |

### Approve the pairing

`connect` and `run` print an approval link, a pair code, and, in a terminal, a QR code of the link.
Open the link or scan the QR code while signed in to MindRoom Chat, or enter the code in MindRoom Chat → Settings → Local MindRoom.
Approve only when the page shows the same code as your terminal (`Approve only if the page shows code ABCD-EFGH`), because anyone who sees the link or code can approve it, and the approving account becomes the one your agents trust.
The page also shows the address the request came from.

A pair code is valid for 10 minutes.
`connect` makes one attempt and then exits with `Approval timed out. Run the command again to get a new link.`, while `run` keeps printing new codes.

After approval, and before anything is saved, MindRoom prints the approving account, for example `Approved by @alice:mindroom.chat.`
In a terminal it then asks `Is this your account?`.
Pressing Enter or answering `y` saves the credentials.
Answering `n`, pressing Ctrl+C, or closing input discards them without writing `.env` or `config.yaml`, and the command exits with an error (`run` does not start); revoke that connection in MindRoom Chat → Settings → Local MindRoom.
Without a terminal, such as under a service or the macOS app, or when the provisioning service does not name the approving account, nothing is asked and MindRoom prints the same revoke hint.

### What pairing saves

With `--persist-env`, pairing writes these to `.env` next to `config.yaml`:

- `MINDROOM_PROVISIONING_URL`
- `MINDROOM_LOCAL_CLIENT_ID`
- `MINDROOM_LOCAL_CLIENT_SECRET`
- `MINDROOM_NAMESPACE`
- `MINDROOM_OWNER_USER_ID`, when the approving account is a valid Matrix user ID

It also replaces the owner placeholder `__MINDROOM_OWNER_USER_ID_FROM_PAIRING__` with the approving account in `config.yaml` and every file it pulls in with `!include`.
An approving account that is not a valid Matrix user ID is printed as `Approved by '<value>', which is not a valid Matrix user ID.` and is never saved, so the placeholders stay for you to replace.
`mindroom config init` likewise warns and leaves the placeholders when `MINDROOM_OWNER_USER_ID` in the environment or `.env` is not a valid Matrix user ID.
Placeholders are replaced only once, so when a later pairing is approved by an account missing from `administrators`, MindRoom prints a note and leaves the config unchanged.
Add that account to `administrators`, `room_defaults.invite_users`, and `room_defaults.admins` yourself if it should manage MindRoom.
With `--no-persist-env`, MindRoom prints the variables as `export` lines, including the owner ID, and you replace the placeholders yourself.

### Pair again

If the linked owner or pairing credentials are missing, recover the original `MINDROOM_OWNER_USER_ID` and credentials from the install's saved `.env` or a backup if possible.
If you cannot recover the existing link, run `mindroom connect`, then restart MindRoom to use the new link.
A fresh connection may assign a new namespace to new agents without changing existing agents' Matrix IDs.
If the namespace changes, the new link cannot publish shares for agents in the old namespace.
If this machine is already connected, `connect` asks `Pair again?` in a terminal.
Without a terminal it does not pair and exits with code `3`, so scripts and the macOS app can tell this apart from a failure (exit code `1`).
Add `--force` to pair again without asking.

### Self-hosted homeservers

Pairing is only for hosted `mindroom.chat` or your own provisioning service.
When neither `MINDROOM_PROVISIONING_URL` nor `--provisioning-url` is set and `MATRIX_HOMESERVER` explicitly selects a non-hosted homeserver, `connect` refuses without contacting anything or writing files.
With no homeserver configured, `connect` pairs with MindRoom Chat.
Self-hosted servers without a provisioning service register agents with `MATRIX_REGISTRATION_TOKEN` or `MATRIX_REGISTRATION_SHARED_SECRET` instead (see [Configuration](https://docs.mindroom.chat/configuration/)).

## Pairing Credentials

`MINDROOM_LOCAL_CLIENT_ID` and `MINDROOM_LOCAL_CLIENT_SECRET` are **not Matrix access tokens**.
They only authorize provisioning-service requests from this install: registering agent accounts, retrieving the [Google desktop OAuth client](https://docs.mindroom.chat/deployment/google-services-user-oauth/), sending heartbeats, and publishing or withdrawing Desktop pairing shares.
A nonempty share publication also needs a short-lived Matrix OpenID token for each exact shared agent ID, bound to the Desktop pairing share audience (`https://mindroom.chat/local-mindroom/desktop-pairing-shares`); withdrawing all shares needs only the install credentials.
The provisioning service never learns your agents' Matrix passwords, because MindRoom replaces each new account's one-time password with a locally generated one.
Treat the pairing credentials as secrets anyway, because anyone who has them can make the same requests.
`MINDROOM_NAMESPACE` is appended to managed agent usernames and room aliases so installs do not collide on the shared homeserver.

Revoke a pairing in MindRoom Chat → Settings → Local MindRoom, which also shows when each install was last seen.
Each account keeps at most 20 paired installs, revoked ones included; pairing another at the limit removes a revoked install first, otherwise the one seen least recently.
A running install sends a heartbeat at startup and every six hours, carrying only the install credentials, not messages, configuration, or other content.
If the service rejects the credentials as invalid or revoked, MindRoom logs a warning to run `mindroom connect` again.

## What the Hosted Server Can See

In end-to-end encrypted rooms, the homeserver stores message bodies as ciphertext, and your local `mindroom run` holds the agent keys and decrypts locally.
Agents share encryption keys with room members' unverified devices (see [Delivery Policy](https://docs.mindroom.chat/matrix/#delivery-policy)), so a malicious homeserver that adds an attacker-controlled device to a participating account can receive keys for messages sent after that.
This does not give it access to earlier stored history.

The homeserver can still see:

- Metadata: room membership, timestamps, event IDs, sender IDs, and traffic patterns.
- Plaintext of any room that is not encrypted.
- Room state, which Matrix never encrypts: room names and topics, and MindRoom's scheduled tasks with their prompts, thread tags, and background job lists.

Unlike the content-free heartbeat, Desktop pairing share publication lets the public provisioning service see the shared agent and recipient Matrix IDs.

Model and tool providers see whatever prompts and data you send them.
See the [Matrix E2EE guide](https://matrix.org/docs/matrix-concepts/end-to-end-encryption/) for device discovery and verification.

## Use Your Own Deployment

Keep the same local flow and change the endpoints in `.env`:

- `MATRIX_HOMESERVER=https://your-matrix.example.com`
- `MATRIX_SERVER_NAME=your-matrix.example.com`
- `MINDROOM_PROVISIONING_URL=https://your-matrix.example.com` (or your dedicated provisioning host)

Then run `mindroom run`, which pairs with your own deployment on first start.
An install already paired with another provisioning service keeps its old pairing, so run `mindroom connect` first to pair it again.
To register agent accounts directly with the homeserver without pairing, set `MATRIX_REGISTRATION_TOKEN`, or set `MATRIX_REGISTRATION_SHARED_SECRET` and unset `MINDROOM_PROVISIONING_URL`.

On the provisioning service itself, set `MINDROOM_PROVISIONING_APPROVE_URL=https://chat.your-matrix.example.com/connect` so pairing links open your own chat UI.
It defaults to `https://chat.mindroom.chat/connect` and is not read by the local `mindroom` process.

## Share a linked agent for desktop pairing

On an installation linked to `mindroom.chat`, set [`desktop_pairing_users`](https://docs.mindroom.chat/configuration/agents/#configuration-options) on the specific agent you want to share:

```yaml
agents:
  lark:
    display_name: Lark
    desktop_pairing_users: ["@guest:mindroom.chat"]
```

Keep the guest's normal [conversation access](https://docs.mindroom.chat/authorization/) and the deployment's [Desktop pairing policy](https://docs.mindroom.chat/tools/desktop/) enabled for that agent.
For ordinary agents on `mindroom.chat`, new Desktop pairing requires the linked owner or an explicitly listed guest; being an administrator is not enough.
Send manual `!desktop setup`, `!desktop confirm`, and `!desktop rotate` commands directly from your Matrix account, not through an agent or a sender alias.
If the install has no linked owner, [recover or replace the link](#pair-again) before trying to pair.
Personal and user-created agents keep their own owner rules, and this setting does not change pairing on custom homeservers.

Supported agents appear as shared, not owned, in compatible versions of MindRoom Chat.
Discovery supports the standard `mindroom_<agent_name>_<namespace>` identity and the plain `mindroom_<agent_name>` identity on an explicitly namespace-exempt install; use lowercase agent keys of letters, digits and underscores.
Plain discovery excludes agent keys with an underscore suffix that is a claimed namespace or matches the generated (`[abcdefghjkmnpqrstuvwxyz23456789]{8}`) or legacy (`[0-9a-f]{8}`) namespace format.
Sharing neither grants conversation access nor gives the agent access to a computer: the computer owner still has to approve pairing and choose what access to grant.
Only pair with an agent whose operator you trust with that access.

Remove a user from the list to stop new pairing, including confirmation or rotation of a pending pairing, as soon as the edit applies.
This does not delete or disable any device already paired, or change what the Mac has allowed.
To stop an existing pairing, the computer owner can use Stop, disconnect, or Revoke on their own device.
An offline install's shared entries disappear from discovery after a few minutes.

### Replace legacy operator grants

**Before upgrading a plain-ID deployment that relies on legacy grants**, check whether it has a linked owner and credentials.
A legacy discovery grant alone will not allow new pairing after the backend upgrade; existing devices stay paired.
If the deployment already had a namespace-exempt link, [recover that same link's owner and credentials](#pair-again) when possible to keep plain IDs eligible for sharing.
For a truly unlinked deployment, run `mindroom connect`, restart MindRoom, and share an agent with an ID in the assigned namespace; have recipients use that new ID.
Connecting alone does not migrate old plain IDs.

Upgrade the provisioning service first, then deploy the matching backend with `desktop_pairing_users` and upgrade the recipients' MindRoom Chat clients.
Before removing a legacy grant, privately verify that `GET /v1/local-mindroom/connections` as the intended recipient lists the exact agent in `desktop_pairing_shares`, and that new pairing works.
The older `desktop_pairing_grants` list alone is not proof: it includes deprecated operator grants as well as plain agent IDs from the new projection, and never namespaced IDs.

The optional `MINDROOM_PROVISIONING_DESKTOP_PAIRING_GRANTS_FILE` (`services.mindroom-local-provisioning.desktopPairingGrantsFile` on NixOS) remains a deprecated plain-ID discovery input, not a runtime permission.
Keep it private, outside the Nix store and writable only by trusted operators.
Remove migrated entries and restart the provisioning service, or unset the setting (use `null` on NixOS) and restart when no legacy entries remain.
