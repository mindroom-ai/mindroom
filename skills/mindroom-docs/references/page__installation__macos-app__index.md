# macOS App

The MindRoom macOS app is a native window with a menu bar companion for two independent roles:

- **Local agents** run MindRoom on this Mac and connect to your Matrix chat account.
- **Computer access** lets a paired agent running elsewhere observe or control selected applications, read selected folders, and request shell commands that you approve on this Mac.

Use either role, or both; starting one does not start the other.

## Requirements

- macOS 14 Sonoma or later on an Apple silicon Mac; Intel Macs are not supported.
- Network access to install the MindRoom runtime and reach your Matrix server.
- For local agents, a model provider credential, local model, or supported provider login.
- For computer access, a Desktop-enabled MindRoom agent; application access also needs the macOS permissions in the [Desktop guide](https://docs.mindroom.chat/tools/desktop/).

## Install

```bash
brew install --cask mindroom-ai/tap/mindroom
```

Open **MindRoom** from Applications or Spotlight.
The window has **Overview**, **Chat**, **Dashboard**, **Local agents**, **Computer access**, and **Settings** sections, and Overview shows the status of each role.

## Chat in the App

**Chat** opens your chat client inside the app.
Sign in once; the app remembers that session separately from your browser, and switching sections keeps your conversation and draft.
The default chat website is `https://chat.mindroom.chat`; for a self-hosted client, enter an HTTPS URL or a loopback HTTP URL in **Settings** > **Chat website** and select **Save Chat Website**.
Use **Open in Browser** to use your browser session or a sign-in provider that requires a browser.
**Reload** returns to the configured chat website, or reloads the approval page while you connect local agents.

## Install MindRoom Chat

MindRoom Chat is the separate chat app for the Mac, with voice messages, Quick Capture, and its own updates.
On **Overview**, select **Install MindRoom Chat**, or choose **Install MindRoom Chat…** from the menu bar.
MindRoom downloads the newest release from GitHub, checks that it is the notarized MindRoom Chat signed by MindRoom, and copies it to `/Applications/MindRoom Chat.app`, or to `~/Applications` when you cannot write to `/Applications`.
It installs only into a folder that just you and this Mac's administrators can change.
It then opens the app, and the button and menu item change to **Open MindRoom Chat**.
If MindRoom Chat is already on this Mac, from the Mac App Store, Homebrew, or a disk image, MindRoom opens that copy and installs nothing.
MindRoom checks the copy's signature first; if **Overview** says a copy was not opened because it is not the MindRoom Chat that MindRoom publishes, remove the app at the path it names and install again.
MindRoom never replaces or updates MindRoom Chat; the app updates itself.
The **Chat** section keeps working with or without it.

## Set Up Local Agents

**Local agents** has four numbered steps, each with its own status.
The app opens at the first step that needs attention: **Install** when the runtime needs installing or updating, **Check** when configuration exists without a service, and **Start** when a service is installed.

1. **Install** finds an existing `mindroom` executable, including a terminal installation, or installs the runtime release that matches the app version with **Install MindRoom**.
   When the installed runtime is a different release, for example after an app update, it shows **Update needed** and **Update MindRoom**.
   Configuring, pairing, checking, and installing the service wait until the runtime matches; starting, stopping, and restarting an installed service stay available.
   Installing the runtime does not install the background service.
2. **Configure** uses the installed service's saved configuration, or `~/.mindroom/config.yaml` for a new service, and shows the path.
   **Prepare Configuration** creates missing files and keeps existing configuration and credentials.
   Under **Connect or reconnect your chat account**, **Connect Account** opens the approval page in the **Chat** section.
   Check that the code above Chat matches the page and that the signed-in account is yours, then click **Approve**; **Cancel** stops waiting without saving credentials.
   An unapproved code expires after 10 minutes; choose **Connect Account** again for a new one.
   Pairing a Mac that is already connected asks first, because it creates a new connection and a new agent namespace while existing agents keep working.
   Use **Open Config Folder** to add AI provider credentials to the adjacent `.env` or configure a local model in `config.yaml`.
3. **Check** (**Check Setup**) runs `mindroom doctor` on the displayed configuration and the service's storage path, covering configuration, providers, Matrix connectivity, and storage.
   **Files found** only means configuration exists; **Passed last check** means a check in this app session had no failures or warnings.
   Warnings show **Needs attention** with a summary, and **Command output** has details.
   Editing `config.yaml` or `.env` clears the result; rerun the check after editing included files or changing external services.
4. **Start** offers **Install and Start Agents** when the launchd service is missing, **Start Agents** when it is stopped, and stop, restart, chat, and dashboard controls when it runs.
   A check is recommended but not required.
   An installed service always uses its saved configuration path, including a custom path chosen in the terminal.
   If the service starts before your account is connected, the section shows **Waiting for your chat account** until you choose **Connect Account** and approve.

**Refresh Status** rereads the runtime, configuration, and service state, including changes made in a terminal.
These controls manage only this Mac's launchd service.
**Service running** means the process is running; use Chat or the dashboard to confirm agents are ready.

### Local AI Models

In **Configure**, choose a model under **Run AI on this Mac** and click **Set Up Local Model**.
No separate inference application or model-provider API key is required.
Setup downloads the model, displays download progress, and makes it the default for your agents.
Choose **Cancel Setup** to stop a download; retry setup to resume it.
The initial download requires internet; after setup, the model runs locally without internet.
Matrix chat and hosted pairing still require their configured network connection.

The suggested models are conservative starting points based on total unified memory:

| Unified memory | Suggested model | Approximate model download |
| --- | --- | --- |
| 8–15 GB | Qwen 3.5 2B | 1.5 GB |
| 16–23 GB | Qwen 3.5 4B | 2.8 GB |
| 24–31 GB | Qwen 3.5 9B | 5.7 GB |
| 32 GB or more | Qwen 3.8 27B | 17.6 GB |

We recommend Qwen 3.8 27B on Macs with at least 32 GB unified memory, leaving room for macOS, MindRoom, and the model's working memory.

Local inference currently supports text and tool calls.
Other apps and longer conversations consume additional memory; choose a smaller model when memory is tight.
Local models support an 8,192-token context, with one model active at a time.
After five idle minutes, model memory is released; the next request takes longer while the model loads again.
Agents and the router using `default` follow the new selection; explicitly selected models and existing credentials are kept.
Setup saves the original YAML as `config.yaml.before-local-model` and rewrites the active YAML without its comments.
For configurations using `!include`, edit the model's source file manually instead of using automatic setup.

Use **Stop Inference** to stop local inference and **Start Inference** to start it again.
Agents configured to use it cannot answer while it is stopped.
The service starts at login and continues after quitting the app.
Downloaded models are stored in `~/Library/Application Support/MindRoom/inference/models`.

### Where Do My Agents Run?

Your agents run on this Mac.
The hosted `mindroom.chat` Matrix server only relays their chat messages, and signing in to `chat.mindroom.chat` creates your hosted Matrix account without moving agents to the cloud.
For pairing details, see [Hosted Matrix](https://docs.mindroom.chat/deployment/hosted-matrix/).

### Your Own Matrix Server

Under **Use your own Matrix server**, choose **Prepare Self-Hosted Configuration**, then edit `config.yaml` and `.env` for your server and model provider.
Run the Matrix server separately from this app.

### Open the Dashboard

While the service runs, **Open Dashboard** opens the local dashboard in the app for agent and model configuration.
The app signs in with `MINDROOM_API_KEY` from `~/.mindroom/.env` and uses `MINDROOM_URL` from the same file, defaulting to `http://127.0.0.1:8765`.
`MINDROOM_URL` must be an HTTP loopback URL (`localhost`, `127.0.0.1`, or `[::1]`) with an explicit port; otherwise the app reports `Local dashboard address is invalid. Check MINDROOM_URL and retry.`
The key is sent only to this Mac's MindRoom service, so if the dashboard cannot connect while the service is starting, select **Reload**.
After changing `MINDROOM_URL` or `MINDROOM_API_KEY`, select **Reload** in Dashboard.
The dashboard session is separate from Chat and ends when the app quits.

## Computer Access

Computer access uses the Desktop Helper bundled with the app and does not need the local-agent runtime or service.
To pair from the MindRoom Mac app, click the **Computer access** (screen-share) button in the agent room header or send `/desktop` with no subcommand. Follow the prompts in the **Give this Mac access** sheet.

### Manual Setup

If you're starting from a browser or another client, use the manual flow below.
The **Computer access** section has a summary and four steps: **Connect**, **Access**, **Permissions**, and **Start**.
The summary shows **Not connected**, **Connection saved · Access off**, or **Connected**, and always names the next required action.

1. In a private chat with your Desktop-enabled agent, send `/desktop setup` and copy its JSON setup data.
2. In **Connect**, paste it into **Setup data** and select **Import Setup**.
3. Check the homeserver, Matrix account, controller fingerprint, requester, and agent before signing in, because the setup data chooses which server receives your sign-in.
   The app reuses a matching saved Matrix login; otherwise choose **Sign In with Browser** or the password option.
4. Confirm the values again and select **Save and Connect**.
5. Copy the displayed confirmation command into the same agent chat, and after the agent confirms pairing, select **I’ve Confirmed in Chat**.
   If the app closes before this step, request fresh setup data and repeat **Connect**; the saved login is kept.
6. In **Access**, choose **Applications**, **Read-only folders**, or **Shell commands**, and save each choice.
   For applications, search and check the ones to allow, then select **Save App Access**; search accepts partial and reordered words, such as `chr goo` for Google Chrome.
   The list shows running apps and apps in standard folders; use **Add App…** to choose an application from another location.
   For folders and shell commands, see [Folders and Shell Commands](#folders-and-shell-commands).
7. If you saved applications, allow Accessibility and Screen Recording in **Permissions** with **Request** or **Open Settings**, restart the app if macOS requires it, and select **Check Again**.
   Without saved applications, **Permissions** shows **Not needed**.
8. Select **Start Observe Only**, or **Start Access** when folders or shell commands are saved.

Start needs at least one saved application, folder, or shell choice.
**Save App Access** and **Save Folder and Shell Access** each update their own choices without changing the other.
For homeservers behind Cloudflare Access, install `cloudflared`; see [Homeservers Behind an Identity-Aware Proxy](https://docs.mindroom.chat/tools/desktop/#homeservers-behind-an-identity-aware-proxy).

### Control Applications

Applications start observe-only.
**Grant Control…** shows the identities, allowed applications, and duration for confirmation, and control ends when that lease expires; it is never renewed at launch or restart.
**Revoke Now** removes input authority while observation continues, and **Stop Access** ends the session.
Controlling a terminal, a scripting or automation app, the primary screen, or a browser or Matrix client signed in as you gives the agent your own authority; see [Security Model](https://docs.mindroom.chat/tools/desktop/#security-model).
Optional browser settings and redacted diagnostics are in expandable sections; see the [Desktop guide](https://docs.mindroom.chat/tools/desktop/#use-the-signed-in-browser-profile) for browser-extension setup.

### Full Control of This Mac

**Full control of this Mac**, at the top of **Computer access**, lets the primary controller's allowed agents see and use every app and the primary screen with no expiry.
Turning it on asks once for confirmation, names the primary controller's agents and shows all paired controllers and their allowlists, adds the primary screen to the saved apps if needed, makes MindRoom open at login, and starts access.
The status reads **Full control** while the grant is live.
If macOS needs approval for the login item, the app says so under the switch; allow it under System Settings > General > Login Items.
While full control is on, **Settings** > **Open menu bar app at login** stays on and cannot be changed there.
If the connection changes while the confirmation is open, full control is not turned on; review the connection and confirm again.
At later launches, including after a restart or reboot, MindRoom starts access by itself and grants full control again if it has consent for the unchanged pairing.
MindRoom stores consent in macOS Keychain, bound to the signed and provisioned release; unsigned or unprovisioned builds cannot enable Full Control.

Full control gives the agent your own authority over everything you can do at this Mac: Terminal, scripting apps, System Settings, password managers, and browsers and chat apps signed in as you.
It does not add folder or shell access, which stay separate, and it never targets MindRoom's own app by name, though the agent can still click MindRoom's windows through the primary screen.
macOS still needs Accessibility and Screen Recording for MindRoom.

Turn the switch off, or select **Revoke Now** or **Revoke Computer Control**, to end it and keep it off.
Turning it off removes the login item only if full control added it; a login item you chose yourself stays.
**Stop Access** ends it until you start access again or MindRoom next opens.
Connecting the Mac to another agent, or removing the primary screen from the saved apps, turns it off.

### Folders and Shell Commands

In **Access**, **Read-only folders** lists the folders agents may list and read; **Add Folder…** adds one and **Remove** drops one.
**Shell commands** has one switch, **Allow shell command requests**.
Save both with **Save Folder and Shell Access**; while access runs, **Stop and Save…** stops it first after confirmation.
Approved shell commands run with your full macOS account access; read [Shell Commands](https://docs.mindroom.chat/tools/desktop/#shell-commands) before enabling them.

While access runs with shell requests allowed, each request appears, unless auto-approval is active, on an approval card in the window and in a separate approval window that does not take keyboard focus.
Closing that window or choosing **Later** leaves the request waiting until it expires.
**Approve Once** and **Approve & Allow…** become available one second after a request appears.
Choose **Reject**, **Approve Once**, or **Approve & Allow…** with **5 Minutes**, **15 Minutes**, **60 Minutes**, or **Until I Stop**; without a waiting request, **Allow Without Asking…** offers the same durations.
Both auto-approval choices ask for confirmation and list the agents and requesters they cover; see [Local Approval](https://docs.mindroom.chat/tools/desktop/#local-approval) for what auto-approval allows.
While a command waits, every window section shows a **Review Command** bar and the menu bar shows **Command waiting** with **Review Command…**, which opens the card but never approves.
**Revoke Shell Access** ends auto-approval, rejects a waiting request, and stops running commands.
**Background commands** lists commands still running after their first reply, with a **Kill** button for each.

### Use the Terminal with the App

The app and `mindroom desktop setup` share the same saved setup in `~/.mindroom`; an open app picks up terminal setup while access is stopped.
You can save folders and shell access with `mindroom desktop access` and start from either the app or `mindroom desktop run`.
Stop the bridge in the interface that started it before starting it in the other.
A terminal `--config` or `--storage-path` override creates a separate setup that the app does not use.

### Fix Computer Access Problems

- **Permission shows Not allowed yet although System Settings shows MindRoom enabled**: quit and reopen MindRoom.
  If you replaced the signed release with a local build, reinstall the signed release or remove the old permission entry and approve the current copy, then select **Check Again**.
- **Access fails to start**: **View Details** shows the full error, recovery advice, and redacted diagnostics to copy for support.
- **Connection or TLS certificate errors**: your saved setup is kept, so check the network or update the app and select **Start Access** again; you do not need to sign in or pair again.

See the [Desktop guide](https://docs.mindroom.chat/tools/desktop/) for pairing recovery and device rotation.

## Window, Menu Bar, and Login

Closing the window keeps the app and its background work running in the menu bar; reopen it with **Open MindRoom…** or by opening the app again.
The menu shows local-agent and computer-access status as shortcuts to their sections, plus chat, dashboard, start and stop, **Revoke Computer Control** while control is active, **Revoke Shell Access** while shell auto-approval or a command is active, settings, and quit actions.

**Settings** > **Open menu bar app at login** launches the menu app at login.
Local agents start at login through their own launchd service, while computer access needs an explicit start in the app unless full control is on.

**Quit MindRoom** stops computer access but leaves the local-agent service running; use **Stop Local Agents** to stop it.
Let a running runtime action finish before quitting.

## Updates

**Settings** separates app updates from runtime updates:

- **Check App Updates…** updates the app, including the bundled Desktop Helper.
- **Update Local Runtime** installs the runtime release that matches the app version; `uv tool upgrade mindroom` does not move the runtime off that version.
- **Apply Runtime to Service…** reinstalls the background service on the updated runtime and starts or restarts local agents after confirmation.

Homebrew users can also update the app with:

```bash
brew update
brew upgrade --cask mindroom
```

## Logs and Troubleshooting

**Open Logs Folder** opens `~/Library/Logs/mindroom`, and **Open Config Folder** opens the folder holding the local agents' configuration, `~/.mindroom` by default, which the CLI shares.
Failed local-agent actions show their output in the window with a copy action.
For local model download or loading errors, check `inference.log` in the logs folder.
If the dashboard does not open, start the service and check its logs for missing provider credentials or startup errors.

## Uninstall

```bash
brew uninstall --cask mindroom
```

Use `brew uninstall --zap --cask mindroom` to also remove app preferences and logs.
Neither removes `~/.mindroom`, which holds configuration, credentials, and agent data, or the runtime; remove the runtime with `uv tool uninstall mindroom`.
