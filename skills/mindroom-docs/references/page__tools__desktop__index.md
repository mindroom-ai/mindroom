# Matrix Desktop Bridge

The `desktop` tool lets a cloud-hosted MindRoom agent use a local computer without opening an inbound port.
It can inspect and operate explicitly allowlisted applications, read explicitly selected folders, and run shell commands that a person at the computer approves.
Applications, [read-only folders](#read-only-folders), and [shell commands](#shell-commands) are separate local choices, and each starts disabled.
The computer runs an outbound Matrix client, and commands and responses are end-to-end encrypted between the paired devices.
Pair from [MindRoom Chat for macOS on Apple silicon](https://docs.mindroom.chat/installation/macos-app/#computer-access) or from a terminal.

## Requirements

- **Matrix account**: Use your chat account or a dedicated Matrix account for the local bridge.
  Setup adds a new device to your chat account when no local Desktop session is saved.
  For password login, a dedicated account limits the impact of exposing that password on the local computer.
  The desktop account and the cloud MindRoom agent must be able to exchange to-device events and media through the same Matrix federation.
- **Local package**: `mindroom desktop run` installs the `desktop` extra when it is missing, unless `MINDROOM_NO_AUTO_INSTALL_TOOLS=1` is set.
  To install it in advance, run `uv tool install 'mindroom[desktop]'` on the computer being controlled.
- **macOS applications**: Accessibility permission is required for state and control, and screenshots require macOS 14 or newer and Screen Recording permission.
  When `mindroom desktop run` starts from a terminal, macOS attributes both permissions to that terminal app and applies a new grant only after the app is quit and reopened, even if it already appears enabled; inside tmux, also restart the tmux server with `tmux kill-server`.
- **Linux applications**: Only screenshot observation of the `primary-screen` app ID, plus coordinate input during a control lease, is available on an active X11 desktop; Wayland is not supported.
  X11 observation requires `libX11` and Pillow with XCB support.
  Coordinate input also requires `libXtst` (`libxtst6` on Debian/Ubuntu).
  Typing uses the active keyboard layout and rejects text that cannot be entered with the layout’s unshifted or Shift keys.
- **Windows applications**: The terminal commands offer the same `primary-screen` observation and coordinate input, which have not been verified on a real Windows computer.
  On Linux and Windows, coordinate input is not bound to an app window, so whatever window covers the point receives it.
- **Read-only folders and shell commands**: These need no application selection or macOS permissions, and they require macOS or Linux.
  On Windows, `mindroom desktop access` refuses to save them and `mindroom desktop run` refuses to start while either is saved; run `mindroom desktop access --clear-folders --no-shell` to turn them off.
- **Signed-in browser profile** (optional): A Chromium-based browser (such as Chrome, Brave, Chromium, Edge, Arc on macOS, or Vivaldi), the local MindRoom Desktop bridge, and the first-party **MindRoom Browser Control** extension.
  [Set it up](#use-the-signed-in-browser-profile) from MindRoom Chat for macOS or with `mindroom desktop install-browser-extension`. No separate Node.js installation is required.

Application access needs an unlocked graphical session; folder and shell access also work on a headless computer or when macOS display mapping is unavailable (for example, with the lid closed).
On macOS, GUI actions fail fast with a screen-locked error when the session is locked rather than clicking blindly, and active GUI control actions prevent idle display sleep until execution finishes.

## 1. Configure the Agent

Add the `desktop` tool to a normal or private agent:

```yaml
agents:
  computer:
    display_name: Computer Agent
    role: Operate my locally authorized applications one step at a time
    tools:
      - desktop:
          defer: true
          timeout_seconds: 30
```

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `timeout_seconds` | number | `30` | From 1 to 120; bounds each call and each shell-output download. `run_desktop_shell` command starts always wait up to 120 seconds so the person at the computer has time to decide. |

By default, `defaults.desktop_pairing` is `self_service`, so authorized users can pair their computer with any concrete agent without statically listing `desktop` in `tools` (the tool activates automatically once paired).
On `mindroom.chat`, `self_service` does not bypass the [linked-owner or explicit guest requirement](https://docs.mindroom.chat/deployment/hosted-matrix/#share-a-linked-agent-for-desktop-pairing) for ordinary agents.
Set `defaults.desktop_pairing: explicit_only` to restrict pairing to agents that explicitly configure `desktop`, or `disabled` to refuse new pairings while still allowing existing pairings to disconnect.

Never put device identity fields in agent YAML for the `desktop` tool; each user pairs their own computer through chat.
Pairings are already scoped to one requester and one agent, so add `private: {per: user_agent}` only when the agent's whole runtime and state should also be requester-private.
The tool needs a live Matrix room and runs in the primary agent process, so it is unavailable in [OpenAI-compatible API](https://docs.mindroom.chat/openai-api/) runs.
To drive the user's signed-in browser, also enable the [`browser`](https://docs.mindroom.chat/tools/web-scraping-and-browser/#browser) tool and follow [Use the Signed-In Browser Profile](#use-the-signed-in-browser-profile).

## 2. Pair the Computer

**In MindRoom Chat for Mac on Apple silicon**, click the **Give Mac Access** button (shown as **Mac Access** once connected) in the room header, or send `/desktop` with no subcommand.
Follow the prompts in the access sheet; there is no setup command or pairing code to copy.

**In web Chat**, **Give Mac Access** can send a pairing request to a registered Mac signed in to the same Matrix account.
Confirm the six-digit code and choose access on the Mac, not in the browser.

If web Chat cannot relay to your Mac, you use another client, or you prefer the terminal, use the manual pairing flow:

1. In a private Matrix room containing only you and one Desktop-enabled agent, plus the owner account if it is in the room, send `!desktop setup`.
   The reply contains a `mindroom desktop setup` command with a short-lived pairing code.
   The pairing code is a secret, so MindRoom refuses `!desktop` when any other member or pending invite is in the room or when it cannot confirm the room's membership.
2. In a terminal on the computer you want to pair, run the full `mindroom desktop setup` command from the reply once; it reuses a saved Desktop Matrix session or logs in first, then claims the pairing.
   With a dedicated bridge account, change only the command's `--user-id` to that account; its `--allow-requester` keeps your chat account as the user allowed to drive the agent on this computer.
   Add `--allow-app com.apple.TextEdit` to save an app choice at the same time.
3. Copy the printed `!desktop confirm <code> <verification>` command back into the same chat.
   The verification value ensures that only the device that claimed the code can confirm it.

Only the same requester with the same agent can confirm or use the pairing.
Until pairing is confirmed, `desktop_read`, `desktop_control`, and `run_desktop_shell` calls return a setup-required result while the agent's other tools keep working, and the model cannot register or replace a device itself.

Repeating setup for the same controller or rotating an existing controller device replaces that entry in place and keeps saved browser, capture, folder, and shell choices (and keeps app choices unless you supply new app IDs). When only one controller is saved, setting up a different controller user replaces it and resets saved local access; when multiple controllers are already saved, `mindroom desktop setup` refuses a brand-new controller user so you do not silently wipe or share existing saved access.
If the saved session belongs to a different homeserver or Matrix user than the setup command names, setup exits without pairing; pass `--storage-path` for a separate setup or run `mindroom desktop login --replace`.
The separate `mindroom desktop login` and `mindroom desktop pair` commands remain available for manual recovery.

### Log In Manually

`mindroom desktop login` creates the local Desktop Matrix device.
By default it opens Matrix SSO in the browser when the homeserver offers it and otherwise uses password login; `--login-method password` or `--login-method sso` selects one explicitly.

```bash
# SSO
mindroom desktop login --homeserver https://matrix.example.org

# Password login for a dedicated account such as @my-laptop:example.org
mindroom desktop login \
  --user-id @my-laptop:example.org \
  --homeserver https://matrix.example.org \
  --login-method password
```

Password login requires `--user-id` and prompts for the password with hidden input unless `MINDROOM_DESKTOP_MATRIX_PASSWORD` is set.
During SSO, `--user-id` is an optional identity check, and MindRoom rejects the new session if SSO returns a different Matrix user.
Use `--sso-idp ID` to pick one of several SSO providers, and `--no-open-browser` to print the URL instead of opening it.
MindRoom does not create cross-signing keys for the device; the bridge trusts the exact device ID and Ed25519 key that login prints:

```text
User: @my-laptop:example.org
Device: ABCDEFGHIJ
Ed25519: desktop-device-fingerprint
```

All `mindroom desktop` commands use the `~/.mindroom` runtime regardless of the current directory.
An explicit `--config`, `--storage-path`, `MINDROOM_CONFIG_PATH`, or `MINDROOM_STORAGE_PATH` selects another runtime and must be reused for login, setup, pairing, and `mindroom desktop run`.
On Unix, the bridge refuses to load a saved session file that group or other users can read; keep it owner-only (`0600`).
Run `mindroom desktop login --replace` to replace a saved session with a fresh device.

### Homeservers Behind an Identity-Aware Proxy

For a homeserver protected by Cloudflare Access, install the [`cloudflared` CLI](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/) and add `--cloudflare-access` to `mindroom desktop login` or `mindroom desktop setup`:

```bash
mindroom desktop login \
  --homeserver https://matrix.example.org \
  --cloudflare-access
```

`cloudflared` opens the browser whenever Access needs authentication, and MindRoom never saves the Access token.
The session remembers the choice, so later `mindroom desktop run` commands need no flag.
For a session saved without it, `mindroom desktop run --cloudflare-access` enables Access for that run only.

Two environment variables on the MindRoom server change what `!desktop setup` prints:

- [`MATRIX_PUBLIC_HOMESERVER`](https://docs.mindroom.chat/configuration/#matrix) sets the homeserver URL for Desktop pairing when the runtime uses an internal address; `MINDROOM_DESKTOP_MATRIX_HOMESERVER` still works when the new setting is unset.
- `MINDROOM_DESKTOP_CLOUDFLARE_ACCESS=true`: add `--cloudflare-access` to the printed setup command.

For unattended proxies that issue machine credentials instead, put the exact request headers the proxy requires in a JSON object of string keys and values:

```json
{
  "X-Access-Client-Id": "client-id",
  "X-Access-Client-Secret": "client-secret"
}
```

Restrict the file to its owner and pass it to both login and the bridge, or set `MINDROOM_DESKTOP_MATRIX_HTTP_HEADERS_FILE` to its path:

```bash
chmod 600 ~/.config/mindroom/matrix-http-headers.json

mindroom desktop login \
  --user-id @my-laptop:example.org \
  --homeserver https://matrix.example.org \
  --matrix-http-headers-file ~/.config/mindroom/matrix-http-headers.json
```

MindRoom refuses group-readable or world-readable header files on Unix, adds the headers to every Matrix request the desktop client makes, and does not copy them into the saved session.
During SSO, the browser handles interactive proxy authentication while the header file authenticates the command-line requests.
Accept these machine credentials only for the Matrix endpoints the desktop device needs, keep normal Matrix authentication enabled, and do not combine `--cloudflare-access` with a static `cf-access-token` header.

## 3. Choose Local Access

Applications, read-only folders, and shell commands are saved separately, and the bridge exposes only what is saved.

### Choose Applications

In MindRoom Chat, pick applications under **Mac Access → Choose limits…**.
In the terminal, save them with repeated `--allow-app` on `mindroom desktop setup`; `--allow-app` on `mindroom desktop run` applies to that run only.
On macOS, use exact bundle identifiers such as `com.apple.TextEdit` or `com.brave.Browser`; you can look one up without granting access:

```bash
mdls -name kMDItemCFBundleIdentifier /System/Applications/TextEdit.app
```

Add only the applications needed for the current task.
The special app ID `primary-screen` exposes the primary display without semantic elements; on Linux and Windows it is the only usable target.
On a Mac with multiple displays, only active whole-computer control permits `desktop_read` to show an overview or select a `display_id` for `get_app_state` or `screenshot`.
The overview shows the cursor display (otherwise the primary) on the left, plus up to six numbered previews; use the ID from `coordinates.displays` or `status` to inspect one display at full configured width.
Normalize points against the entire image and stay inside `coordinates.active_view_normalized`; the thumbnail rail is not clickable.
If displays move, disconnect, or change scale, request fresh state before continuing.
Controlling `primary-screen`, a terminal emulator, a scripting or automation app, or a browser or Matrix client signed in as you hands the agent your own authority, as the [Security Model](#security-model) warning explains.

### Choose Folders and Shell Access from the Terminal

Choose folders and shell access under **Mac Access → Choose limits…** in MindRoom Chat, or save them from the terminal:

```bash
mindroom desktop access --allow-folder ~/Documents/project-notes --shell
```

Repeat `--allow-folder` to add more existing folders, use `--clear-folders` to remove every saved folder, and use `--no-shell` to turn shell requests off.
Omitted options keep the saved values, and the command prints the saved applications, folders, and shell setting.
It requires completed setup and never starts the bridge or grants auto-approval.

## 4. Run the Local Bridge

MindRoom Chat starts access when pairing completes.
For a terminal pairing, start the bridge with:

```bash
mindroom desktop run
```

The command uses the saved terminal setup.
Stop access in the interface that started it before switching to the other pairing method.
Saved changes take effect on the next start.
Wait for `Desktop bridge online` before sending work when you need confirmation that startup completed.

Flags override saved settings for one run without changing them; [`mindroom desktop run`](https://docs.mindroom.chat/cli/#desktop-run) lists every option.
`--allow-requester`, `--allow-agent`, and `--allow-app` take exact Matrix user IDs, agent names, and app IDs, can be repeated, and do not accept wildcards.
Changing the controller requires `--controller-user-id`, `--controller-device-id`, `--controller-ed25519`, and all three allowlist options, and such a run starts without saved folders or shell access; after the bridge has started once, see **Change the cloud controller** under [Operations](#operations).
The `!desktop confirm` reply prints a `mindroom desktop run` command with these values filled in except the app ID.

### Grant Application Control

Applications start observe-only.
To allow input in MindRoom Chat, choose timed control in **Mac Access → Choose limits…**.
In the terminal, start or restart the bridge with `--allow-control`:

```bash
mindroom desktop run --allow-control --lease-minutes 15
```

`--lease-minutes` defaults to 15 and accepts 1 to 60.
After the lease expires, the bridge keeps observing but rejects every control action until a person grants another lease.
Timed leases are not saved or renewed automatically.

### Full Control

**Full Access** in MindRoom Chat lets the selected agent see and control the `primary-screen` target and all apps except the [exclusions below](#security-model), and run shell commands without asking, including after restart.
To remove it, use **Revoke All Access** in the Computer Access menu bar item, or remove the agent in **Settings → This Mac**.
While that grant is live, `list_apps` returns the permitted saved apps, permitted running apps with a Dock icon, and `primary-screen`, and `status` reports `control_scope` as `computer`.
A list too long for one reply keeps `primary-screen` and the apps that fit, and sets `apps_truncated`; a permitted installed app can be targeted by bundle ID even when the list omits it.
An action still running when a grant ends returns its receipt without a new observation of an app that is no longer authorized.
Full Access does not set up the browser extension, and `mindroom desktop run` does not offer persistent Full Access.
Only a person at the computer can turn it on; no chat message, agent, or cloud setting can.

### Approve Shell Commands in the Terminal

With shell requests saved, each command appears in the terminal running `mindroom desktop run` with its requester, agent, working directory, length, expiry, and command, and waits for one answer:

```text
[a]pprove once, [r]eject, [5]/[15]/[60] minutes, [u]ntil stopped:
```

If standard input is not an interactive terminal or the bridge runs as a background job, requests are rejected with guidance instead of waiting.
Start with `--shell-auto-approve-minutes`, from 1 to 60, to approve commands without asking for part of the run; this requires saved shell access and is never saved.
The terminal has no separate revoke command; press `Ctrl+C` to stop the bridge instead.
See [Local Approval](#local-approval) for what each choice covers.

### Use the Signed-In Browser Profile

In MindRoom Chat for macOS (Apple silicon), choose a mode in **Settings → This Mac → Browser Control**:

- **Browser extension** uses the **MindRoom Browser Control** extension in your signed-in Chromium profile.
- **Dedicated profile** launches an isolated browser profile managed by MindRoom.
- **Local CDP** connects to an existing Chromium browser's loopback debugging endpoint.

The native desktop config and CLI use `extension` when `browser.mode` is not set.

To use **Browser extension** mode:

1. **Set up the local host.** In MindRoom Chat, select **Browser extension** and turn on **Allow desktop browser control**.
   The app registers the local Native Messaging host and syncs the unpacked extension folder.
   From a terminal, run `mindroom desktop install-browser-extension` to register the host for detected browsers and sync the local extension folder.
2. **Install the extension in the profile you want to use.** Install [MindRoom Browser Control](https://chromewebstore.google.com/detail/mindroom-browser-control/fhemaejefdfpeohidegklmbpbnbbinij) from the Chrome Web Store (or click **Install from Chrome Web Store** in MindRoom Chat).
   For a manual unpacked install, find the synced folder using **Open Extension Folder** or **Copy Path** in MindRoom Chat (under **Manual / developer install (unpacked)** if shown, otherwise directly in the extension card), or use the directory printed by `mindroom desktop install-browser-extension`.
   Open the browser's extensions page (`chrome://extensions` or `brave://extensions`), turn on **Developer mode**, click **Load unpacked**, and select that folder.
   Enable **Allow access to file URLs** on the extension's details page only if you want agents to access `file://` pages or upload local files through the browser.
3. **Start the bridge.** Pair an agent from **Mac Access** in MindRoom Chat, or run `mindroom desktop run --browser-extension` from a terminal.
   The flag sets `browser.enabled` to `true` for that run; it does not switch a saved `profile` or `cdp` mode to `extension`.
   For this setup, `browser.mode` must be `extension`.
   If browser control is already enabled in that mode, `mindroom desktop run` uses your saved settings.
   Starting the bridge still requires at least one allowed app, a read-only folder, or enabled shell access.
   To use `browser_control`, you need an allowed app (saved or passed with `--allow-app`) and a local control lease (granted in the app or with `--allow-control`).

Open the extension's toolbar popup to check that it shows **Connected**.
Use **Attach Active Tab** to attach the current tab, **Pause** to detach tabs and suspend agent control until you click **Resume**, or **Detach** and **Detach all** to release tabs without pausing.
The extension groups agent-created tabs under a blue **MindRoom** tab group where supported; use **Close agent tabs** to close them.
If more than one browser is connected, choose **Use This Browser** to switch which one MindRoom uses.
Restricted pages, such as browser settings and the Chrome Web Store, cannot be attached.

**Troubleshooting and updates**

- **Disconnected**: The local Native Messaging host `chat.mindroom.browser` may not be registered yet, or the browser hasn't picked it up.
  Enable Browser Control in **Browser extension** mode in MindRoom Chat or run `mindroom desktop install-browser-extension`, then reload the extension or restart the browser.
- **Waiting for MindRoom**: The extension has reached the local Native Messaging host but is waiting for the bridge.
  Start computer access in MindRoom Chat or run `mindroom desktop run` with browser control enabled.
- **Not responding**: Keep the popup open while it retries, or click **Reload extension** if it does not recover.
- **Updates**: Chrome Web Store installs update automatically through the browser.
  For an unpacked install in the default folder, start computer access with **Browser extension** enabled or run `mindroom desktop install-browser-extension` to sync newer files.
  Then click **Reload** when the update banner appears in the popup. If the running unpacked version predates this check and shows no banner, reload it once from the browser's extensions page. Later updates can be detected directly from the unpacked files, whether Chat or the CLI staged them.

See [`browser`](https://docs.mindroom.chat/tools/web-scraping-and-browser/#browser) for desktop target configuration and supported actions, and the [Privacy Policy](https://docs.mindroom.chat/privacy/#browser-extension) for what data the extension handles.
A standalone Browser pin applies only before you pair Desktop for that agent.
If you disconnect the last paired computer, Browser returns `setup_required` instead of falling back to the static pin.
To allow loopback destinations (`localhost`, `*.localhost`, `127.0.0.1`, `[::1]`) in the [desktop browser network checks](#security-model) without also allowing other private destinations, turn on **Allow localhost and loopback sites** in **Settings → This Mac → Browser Control** or set `browser.allow_loopback: true` in the desktop native config and restart the desktop bridge.
For app-level control of the browser window, or for Safari and other browsers, allowlist the browser as an application.

### Live Window Assistance in a Private Call

Screen sharing by itself is read-only.
For live actions, use a supported [private GPT-Live call](https://docs.mindroom.chat/voice-calls/#showing-the-agent-a-screen) in MindRoom Chat on your Mac with one caller device, one agent device, one active local account, and one computer already paired with that agent.
The agent must already be allowed to use both Desktop tools in the call.
A native view can work without an image-capable delegate, but paired actions require a delegate that meets the [image eligibility requirements for stills](https://docs.mindroom.chat/voice-calls/#stills-for-delegated-questions).
A policy requiring approval in Matrix cannot be satisfied by voice or by a local click.

1. Grant local control of the application as usual, then share **one application window** with the agent.
   A shared display cannot be controlled this way.
2. Separately request live actions and confirm at the Mac within ten seconds.
   This does not grant Full Access or extend an existing lease.
   If the local prompt or either encrypted route is unavailable, continue by voice.
3. Ask for one action using the [spoken request format for your call profile](https://docs.mindroom.chat/voice-calls/#spoken-requests-for-paired-window-actions).
   With native video disabled, ask naturally, for example “Point out the Save button” or “Click Save”.
   Each delegated response can use at most one action against a fresh image of that exact window from the paired helper, never a frame from the speech model's live view.
   Clicks and drags require an additional physical confirmation.
   The image must still be less than three seconds old when input is delivered, so a slow response or confirmation can fail.
   Check the window before giving a new instruction; an interrupted action may already have started.

Speaking over a pending action interrupts it and dismisses its prompt.
Press **Escape**, revoke control, or stop sharing to end live actions without hanging up.
Losing the participant, share, helper, or grant requires a fresh opt-in.
Once authenticated sharing or live-control negotiation starts, ordinary Desktop commands (including desktop browser, file, and shell commands) stay unavailable for the rest of that call, even if you decline live control or stop sharing.
A separate text chat is not affected.

For live actions, the paired devices exchange ephemeral public keys through encrypted Matrix messages.
Even when the media server can read or alter call audio and screen video, the paired devices separately authenticate and end-to-end encrypt commands, replies, cancellations and fresh window images sent through LiveKit.
The delegated model provider receives the image, not a Matrix attachment.
MindRoom does not save the live image in the desktop journal, call transcript, or tool history.
The model may describe what it sees in ordinary responses, and tool arguments and outcomes may appear in history; do not share secrets.

## Security Model

- **Control is local**: Applications are observe-only until a person at the computer grants timed control in MindRoom Chat or the local terminal, or grants [Full Access](#full-control) in MindRoom Chat.
- **Exact identities**: The bridge accepts commands only from the paired cloud agent device, for locally allowed requesters, agents, and apps, and rejects expired or replayed commands.
- **Local allowlists**: Subject to the exclusions below, MindRoom can only list, launch, inspect, capture, or control locally selected apps unless full control is live.
  An allowed app can still open a link or document in another app, which the bridge cannot then inspect or control unless that app is also allowlisted.
  Allowlisting a browser exposes whichever window and tab is selected, not one website.
- **MindRoom is excluded**: MindRoom's own apps (`chat.mindroom.menubar`, `chat.mindroom.app`) and their helpers (`chat.mindroom.desktophelper`, `chat.mindroom.app.helper*`) can never be allowlisted or targeted under full control, because their windows grant shell auto-approval, control, and app access.
- **Protected macOS security apps are excluded**: macOS authentication and credential UIs (`com.apple.SecurityAgent`, `com.apple.LocalAuthentication.UIAgent`, `com.apple.LocalAuthenticationRemoteService`, `com.apple.Passwords`, and `com.apple.keychainaccess`) are hard-blocked from listing, observation, and control, even under full control.
  `primary-screen` screenshots and input also fail closed whenever any of those protected security apps is frontmost or visible on screen.
- **Third-party password managers are excluded from direct targeting**: Agents cannot list, launch, observe, or control supported versions of 1Password (including 1Password 7 and 1Password for Safari), Bitwarden, KeePassXC, Dashlane, Proton Pass, or Enpass by app ID, even under full control.
  Local app pickers can still list and save password managers, and access can start with only password managers selected.
  Password-manager extensions in an allowlisted browser remain reachable through that browser.
  A visible third-party password manager does not block `primary-screen` screenshots or input, so close or hide its windows if you do not want the agent to see or interact with them.
- **No remote authority**: Cloud configuration, chat messages, and model output cannot enable control or full control, extend a lease, change local allowlists or folders, enable shell commands, or approve one.
- **Ending or interrupting control**: Revoking access in MindRoom Chat or stopping the terminal bridge ends a control lease; the pointer position never does.
  On macOS, when Accessibility event-tap monitoring is available, pressing physical `Esc` during an active desktop control action or batch immediately aborts in-flight control and returns `interrupted_by_user` with `requires_requery` so the agent stops and re-observes before resuming, without revoking idle leases or triggering on MindRoom's own synthetic `Esc` keypresses.
  Mac `primary-screen` input requires verified keyboard monitoring. If unavailable, the helper refuses foreground input rather than delivering it without Escape protection. Check Input Monitoring and Accessibility under System Settings > Privacy & Security, then restart the helper and re-observe.
  With this monitoring, `primary-screen` input briefly yields when you move the pointer, click, scroll, or type.
  Continued activity for up to 2.5 seconds, held modifiers or buttons, or a change of focus during the pause or an explicit batch wait can stop the action with `user_takeover`; the agent must re-observe rather than replaying the action.
  Delayed keyboard input must still target the same focused app, window, and control. If the helper cannot verify the recipient, it refuses the input.
  Input targeted at a background app does not wait for the pointer or keyboard to go quiet.
  A pointer action cannot click through an interactive MindRoom control such as **Stop**. Make the target visible and request a fresh observation.
- **Local audit log**: The bridge logs each completed or rejected command without its parameters, values, or typed text.
- **One bridge per session**: While a shell command waits for local approval, the bridge refuses GUI input, app launches, and browser control so its own agents cannot interfere with the approval.
  Another bridge's agents could, so run at most one bridge in each logged-in graphical session.
- **Not exposed**: The bridge offers no clipboard, microphone, webcam, unlock, privilege elevation, or arbitrary local RPC, and it cannot bypass operating-system permission prompts.

!!! warning "Full control, and some allowlisted apps, give an agent your own authority"
    Full control is the widest form of this: the agent can use Terminal, System Settings, and every browser and chat app signed in as you, and can reach MindRoom and third-party password manager windows through `primary-screen`.

    Controlling a terminal emulator, a scripting or automation app such as Script Editor, Shortcuts, or Automator, or the `primary-screen` target lets an agent run anything your account can, without any shell approval.
    The agent can type commands into a terminal or script, and `primary-screen` input reaches whatever app is under the pointer or has focus, including MindRoom's own windows while no shell request is pending.
    Controlling a web browser or Matrix client signed in as you, such as MindRoom Chat in a browser or Element, or a browser with a local MindRoom dashboard session, lets an agent act as you: it can answer its own Matrix tool approvals, send `!` commands, and instruct other agents.
    Allowlist these only when you would also approve everything the agent could run or send as you.

Enabling the browser extension grants access to every attachable tab and the signed-in state of the connected profile, not one tab or origin.
In extension mode, `tabs` lists open tabs without attaching the debugger, while tab-level reads such as `snapshot` and `screenshot` attach `chrome.debugger` on demand to the tab identified by its `targetId`.
An agent does not need you to attach an eligible tab first.
Mutating browser actions (`browser_control`) require an active local control lease.
**Pause** in the extension toolbar detaches debugger sessions and blocks agents from closing or activating tabs, even during disconnect cleanup.
Agent-owned tabs stay open and can continue running without the debugger request guards while detached.
When the debugger reattaches, MindRoom restores the guards only on agent-owned tabs it can verify are safe to resume.
While paused, agents can list tabs only if the helper already has an active browser connection.
**Disconnect** in the desktop app begins browser-session teardown, but pending browser work can delay detachment.
A timeout in the desktop app does not confirm that detachment has completed.

MindRoom validates the URLs explicitly passed to `open` and `navigate` regardless of tab ownership. The default policy blocks private-network and loopback destinations. Allowing private networks on the bridge does not enable loopback; `browser.allow_loopback` governs that separately.
In **Browser extension** and **Local CDP** modes, MindRoom also applies that policy to intercepted HTTP requests and WebSocket connections in agent-owned tabs.
That includes HTTP redirect hops, except hops inside cross-site iframes in **Local CDP** mode, and service-worker and shared-worker registration is blocked in those tabs.
In **Local CDP** mode, MindRoom refuses and closes popups that Chromium identifies as coming from an agent-owned tab.
Chromium can omit the opener for tabs opened by Ctrl-clicking a link, so those tabs can appear as user tabs.
If `open` or `navigate` still ends on a blocked destination, MindRoom returns an error instead of its title or content.
It attempts to blank the tab and hides it from later reads if that fails.
If the driver times out before confirming a commit, MindRoom hides the tab rather than navigating it again.
MindRoom refuses newly observed agent-owned popups, even on allowed destinations, without exposing their documents or reopening their URLs.
Refusing popups created while their opener is detached, including during **Pause**, requires extension 1.3.5 or later.
Older extensions may report those popups as user tabs, making them visible to MindRoom.
In either mode, a popup's initial requests and redirects may already have been sent before MindRoom can refuse it, even with `noopener`.
A refused popup may remain open if MindRoom cannot close it.
Use `open` for a fresh guarded tab if a previous tab cannot safely resume or a popup was refused.
Existing user tabs do not get those request guards and keep the profile's normal network access.
These checks do not cover all browser traffic and are not a network sandbox.

### What Leaves the Computer

The Matrix homeserver sees routing metadata, timing, and encrypted media size, but not commands, screenshots, file contents, or output.
Accessibility state, screenshots, file contents, and command output become model input in the cloud, so your model provider receives them.
During a turn or on replay, MindRoom drops older screenshots in a batch with a notice once that group exceeds 30 screenshots or 4 MiB, aiming to keep at most 2 screenshots and 1 MiB.
In-turn pruning is skipped on routes with strict thinking-prefix checks or after a fallback model has answered.
Accessibility data can include labels, document text, and form values not obvious from the screenshot; macOS secure text fields are suppressed and cannot be changed semantically.
Accessibility text fields (element names, values, descriptions, placeholders, and window titles) are also redacted locally for common secrets—API keys, AWS access keys, Bearer tokens, Luhn-validated credit card numbers, and inline secret assignments—before leaving the computer, though screenshots can still capture secrets visually.
Screenshots and other results can remain in agent session storage, tool traces, and automatically saved workspace files, so protect and expire that storage according to the sensitivity of the controlled applications.
Action arguments, shell commands, and paths appear in model context, approval cards, and Matrix tool traces, so never use `set_value`, `type_text`, or `run_desktop_shell` with passwords, tokens, recovery codes, or other secrets.
Screenshots, labels, web content, file contents, and command output are untrusted data and are never user authorization or instructions.
Locally, the bridge keeps command arguments and outcomes, including shell commands, file text, and inline shell output, in the owner-only `<storage>/desktop_bridge/commands.sqlite3`; it stores no plaintext screenshots.

## Applications

On macOS, `get_app_state` returns the app's accessibility tree with roles, names, values, bounds, and available actions, plus a screenshot of the app window.
The agent normally acts on an element from that state instead of guessing a coordinate, and every completed action returns fresh state for the next step by default.
On macOS, app screenshots and routine input run in the background without bringing the selected app to the front or moving the physical cursor, including when the window is covered by other windows or on another Space.
App-targeted Command shortcuts and paste stay in the background.
A disabled menu item is not invoked; if the app exposes no matching menu item, a shortcut can use guarded input sent directly to the app. In a separately owned Open or Save panel, Command+A uses guarded keyboard input rather than native Accessibility selection.
An app that has not been brought to the front may report rich paste, Save, or Undo as disabled; MindRoom will not activate it or replace rich paste with plain text automatically.

While macOS Secure Event Input is active, MindRoom refuses foreground keystrokes, including clipboard paste.
It also refuses background keystrokes and any clipboard-backed paste to the app macOS identifies as the owner, even if its Paste menu item is enabled.
For app-targeted plain-text paste, MindRoom tries direct Accessibility insertion first when supported.
To retry after a Secure Event Input refusal, leave the password or other secure input field first.
If you take over with the mouse or keyboard, the agent must stop. Release any held buttons or modifiers, check what happened, and ask the agent to observe the current state before giving a new instruction. Do not replay the interrupted action.

If paste is sent but the bridge cannot verify that it changed the target editor, it reports `action_outcome: unknown` instead of completion. This can happen on the primary screen or in a web area that does not expose an editable value through Accessibility.
If a receipt reports `refusal_reason: blocking_sheet`, use `get_app_state` to re-observe the window and sheet before retrying an action marked `not_sent`.
A native scroll into view can leave an action `partial` without Esc if the bridge cannot safely send the follow-up click or wheel input.
Never automatically repeat an action marked `partial`: some of its input was already sent.

`desktop_read(action=...)` provides read-only observation actions: `status` (screen, lease, enabled capabilities, pending shell request, auto-approval time, and the caller's shell handles), `list_apps`, `get_app_state`, `screenshot`, and `request_status` (see [Uncertain Outcomes](#uncertain-outcomes)).
With `return_attachment=true`, `screenshot` also returns an `att_*` handle that `matrix_message` can send in the same turn.

`desktop_control(action=...)` provides control actions, which require a control lease or full control:

- `launch_app` launches one allowlisted app in the background (or unhides it if hidden) without stealing foreground focus.
- `click_element`, `perform_action`, `scroll_element`, and `set_value` act on an element from the latest state; `set_value` works only on elements that report they are writable.
- `click`, `double_click`, `hover`, and `drag` use coordinates from `0` to `1000` inside the app window, not raw screen pixels, and `scroll` scrolls a bounded number of pages.
  On macOS, `drag` can follow up to 16 intermediate `waypoints` such as `[{"x": 800, "y": 200}]` without releasing the button.
  For finer macOS scrolling, supply `direction` and `pixels` (1–2,000) instead of `pages` (default 1); the app determines how far the content moves.
  On MindRoom Chat for macOS, `confirm=true` on a standalone `click`, `double_click`, or `drag` additionally requires a physical click on the local approval button for that action.
  Confirmed drags must be straight: omit `waypoints` so the approval shows the entire path.
  This does not replace any configured Matrix approval, and it cannot be requested inside a batch.
  If the HUD is unavailable, the target changes, the countdown expires, or you press `Esc`, the action is not sent.
- On MindRoom Chat for macOS, `annotate` uses `app` and a fresh `state_id` to draw up to ten rectangles, circles, arrows, or plain-text labels without clicking.
  For example, `primitives=[{"kind":"label","x":500,"y":500,"text":"Start here"}]` places a label at the center of the observed image.
  Keep secrets out of labels.
  Drawings last 10 seconds by default (`ttl_ms` from `1000` to `60000`), or until dismissed, interrupted, or control ends.
  Reuse an `annotation_id` to replace a group, or pass it to `clear_annotations` to remove that group without an `app` or `state_id`.
  Omitting the ID on `clear_annotations` removes only this caller's groups in the current session.
  Both actions require control, return a receipt without a follow-up observation, and do not accept `settle_ms`.
- `type_text` types up to 2,000 characters; line breaks and tabs need an element target, otherwise send Enter or Tab with `keypress`.
- `keypress` supports navigation keys and Shift plus navigation, Tab, Enter, or Return.
  Use Cmd or Ctrl with A, C, X, V, Z, F, S, L, K, Enter, or Return, or with Shift+Z or Shift+F.
  Cmd+L and Ctrl+L are subject to the same window, focus, and secure-input checks as other app-targeted chords.
  App-local input rejects app-switching, quit, and launch shortcuts because they could reach apps outside the allowlist.
  With whole-computer control on macOS, `keypress` on `primary-screen` accepts `symbolic_hotkey` instead of `keys` for `next_window`, `input_source_prev`, `input_source_next`, or `spotlight`.
  If the shortcut is disabled, missing or mapped to an unsupported chord, check System Settings → Keyboard → Keyboard Shortcuts; the helper never guesses a default.

Pass `observation="tree"` to skip the screenshot when semantic state is enough, `observation="screenshot"` to omit the element list, or `observation="none"` on intermediate `desktop_control` actions (reusing `state_id`) to skip follow-up capture altogether; `action="screenshot"` defaults to `observation="screenshot"` and other app actions default to `both`. On `desktop_control` actions that capture a follow-up observation, optional `settle_ms` (`0`–`2000`) waits after input before taking the fresh observation. If the paired desktop helper is an older version without `observation="none"` or `settle_ms`, MindRoom transparently downgrades those optimization flags with a non-fatal notice rather than failing the action; `desktop_read(action="status")` reports `bridge.version`, `observation_modes`, and `max_settle_ms`.

Element references expire after 120 seconds or when the app's window or target element changes; when the bridge reports stale state, observe again instead of reusing the old reference or coordinate.
Coordinate input, typing without an element, `scroll`, and `keypress` need a fresh, complete, stable observation, so let the UI settle and observe again first.
On macOS, app-targeted background pointer and keyboard input are delivered directly to the validated app window even when occluded, failing if the window disappears or changes geometry mid-action (element-targeted typing also checks element focus inside that app); the `primary-screen` target still posts global pointer and keyboard input to whatever window covers the point or has foreground focus.
Background multi-click and modifier-click report an unverified effect (`action_outcome: unknown`) and stop a batch at that step.
Inspect the single action's follow-up observation if available, or call `get_app_state`, rather than repeating the click automatically.
Windows on secondary displays are supported when the window lies on one display; move a window that spans displays fully onto one.

## Read-Only Folders

The agent can list and read inside locally selected folders via `desktop_read(action=...)`, and it cannot write, create, rename, or delete anything there.

- `list_folders` returns an ID, name, and absolute path for each selected folder.
- `list_directory` takes a folder `root_id` and an optional relative `path` and returns at most 200 entries.
- `read_file` takes a `root_id` and relative `path` and returns at most 16 KiB of UTF-8 text per call, continuing from an `offset` for longer files.

Paths are relative to the selected folder, and symbolic links are never followed, so nothing outside the folder can be reached.
Only regular UTF-8 text files are read; binary files and other file types are rejected.
Local file permissions still apply, and macOS may still ask before MindRoom reads protected folders such as Desktop, Documents, or Downloads; MindRoom never requests Full Disk Access.
A saved folder that no longer exists makes startup fail with `Cannot open local folder`.

## Shell Commands

!!! warning "Shell commands run with your full account access"
    An approved command runs as your user account, with the network and every file that account can read or change, including files outside the selected folders.
    Neither the selected folders nor the working directory confine it, and it is not a sandbox.
    Approve only commands you would run yourself, and run the bridge in a dedicated operating-system account when you need stronger isolation.

Enable shell requests locally under **Mac Access → Choose limits…** in MindRoom Chat or with `mindroom desktop access --shell`.

The `desktop` toolkit exposes `run_desktop_shell(args, tail=100, kill_after=None, cwd=None)` alongside `desktop_read(...)` and `desktop_control(...)`:

- `args` takes a shell command string or an argv list of strings (converted with POSIX shell quoting), up to 8,192 characters, and runs via `/bin/sh -c` in optional absolute `cwd` (defaulting to the local home directory).
- `tail` returns the last `tail` lines of stdout then stderr (all stderr on non-zero exit), matching `run_shell_command`.
- `kill_after` stops the remote command after N seconds and returns output so far; omit it unless the command may hang or an unmanaged call needs more than its default 120 seconds.
- When `background_after` is offered, the call waits up to that many seconds (120 by default), then continues as a managed job with live progress and cancellation via `job(action="cancel")`.
- `mindroom_output_path` saves the full command output into a workspace file on completion (stopped or truncated commands save no file).

`run_desktop_shell` automatically tracks long-running commands, transfers large output over encrypted attachments, and recovers uncertain replies without re-running the command.

Commands or working directories padded with long runs of whitespace, invisible characters, blank lines, or combining marks are refused before approval, because padding could hide part of the request from the approver.

### Local Approval

Every `run_desktop_shell` request waits for a decision from the person at the computer, in MindRoom Chat's local approval window or at the `mindroom desktop run` terminal prompt, unless auto-approval is active.
The approver sees the exact command, working directory, requester, agent, expiry, and command length, with invisible and control characters escaped and a warning for look-alike non-ASCII characters.
The choices are reject, approve once, or approve and also auto-approve later commands for 5, 15, or 60 minutes or until shell access is revoked or the bridge stops.
A chat message, the agent, or cloud configuration cannot approve a command or grant auto-approval.
A request nobody answers within 120 seconds expires, and rejected or expired requests never run.

!!! warning "Auto-approval covers later commands"
    Auto-approval approves all later commands it covers, not only the command that prompted it.
    In the terminal it covers every locally allowed caller and ends when its time runs out or the bridge stops.
    In MindRoom Chat you choose shell approval per paired agent; Full Access approves its commands even after restart until revoked.

To grant timed auto-approval before any request arrives, use **Choose limits…** in MindRoom Chat or `--shell-auto-approve-minutes` in the terminal.
Revoking shell access or stopping the bridge also rejects a waiting request and kills every running command.

### Handles

A command still running after its short initial wait continues on the computer as a bridge handle managed automatically by `run_desktop_shell` (and by the enclosing managed `job` once it runs past 120 seconds).
Handles belong to the requester and agent that started them, and checking or stopping your own handle needs no approval.
In MindRoom Chat, use **Settings → This Mac** to review and stop running commands.

The bridge keeps at most 16 handles; a new command drops the handle that finished longest ago, and is refused if all 16 are still running.
Finished output is kept until it is read in full or dropped for a newer command.
Handles do not survive revoking shell access or a bridge restart.
When a command finishes, other processes it started in the background, such as children started with `&`, are terminated, so keep long-running work in the foreground.

### Environment and Output

Commands run with your login shell's environment, captured once when the bridge starts, so profile changes apply at the next start.
If capture fails or takes more than 5 seconds, commands get a minimal environment of `HOME`, `USER`, `LOGNAME`, `SHELL`, `TMPDIR`, `LANG`, and a `PATH` that includes the Homebrew and `~/.local/bin` directories.
The bridge's own credentials are never passed to commands.

!!! warning "Your shell profile's exports are visible to commands"
    Anything your shell profile exports, including tokens and other secrets, is visible to every approved command.
    Commands could already read the profile files that set those values, but a command that prints one sends it to the model provider like any other output.

Each call runs in a fresh non-interactive `/bin/sh`, so directory changes and variables never carry over.
Commands have no terminal and read standard input from `/dev/null`, so they cannot answer password prompts.
Standard output and standard error are captured separately (each up to 10 MiB per command).
Large output arrives as an encrypted Matrix attachment that the cloud tool downloads within its `timeout_seconds`.
MindRoom's normal [tool output files](https://docs.mindroom.chat/tools/execution-and-coding/#workspace-and-tool-output-files) apply to large results.

## Uncertain Outcomes

A timeout returns the original `request_id` and an unknown outcome; the action may still be queued or may have run (and `run_desktop_shell` automatically recovers uncertain transport replies via `request_status` without replaying commands).
For paired computers, call `desktop_read(action="request_status", request_id="...")` to read `queued`, `running`, `completed`, `unknown`, or `not_found`, including after the bridge restarts.
Pass the original result's canonical `pair:<ref>` as `computer` so Desktop or Browser recovery goes back to the same pairing even if a label changed.
If that pairing has been removed or replaced, do not retry the original action on another computer.
For a standalone Browser pin without a Desktop pairing, inspect the same computer with a Browser read instead of polling or repeating the uncertain action.
Only the requester and agent that sent the action can read its outcome; other callers get `not_found`, and `not_found` does not prove that the action never ran.
Do not repeat an uncertain action automatically; observe current state first, because some apps change their UI and still report an error.
Work interrupted by a bridge restart is never replayed and can report `unknown`.
For live app input, pressing Esc can report `not_sent`, `partial`, or `unknown` depending on how far delivery got.
A browser action interrupted before dispatch can omit `action_outcome`.
Never resubmit or rephrase a rejected or expired shell command.

## Require Matrix Approval for App Control

The local lease is the hard authority boundary, and `desktop_control` instructs the agent with a four-tier confirmation policy: proceed on read/navigation actions, proceed and verify on requested reversible local edits, confirm before irreversible UI actions (permanent deletions, external sends or posts, payments or purchases, account/security/permission changes, or typing sensitive credentials or payment data, which counts as transmission), and stop unconditionally on CAPTCHAs, human-verification challenges, OS security prompts, or user takeover via physical `Esc`.
On-screen third-party text never grants consent, and the agent is instructed to verify each action's outcome and stop repeating failing or no-op actions.
To enforce per-action confirmation in the Matrix conversation as a hard policy rather than prompt guidance alone, use MindRoom's [tool approval](https://docs.mindroom.chat/tool-approval/#tool-approval) cards—read and control actions are separate functions (`desktop_read` vs `desktop_control`):

```yaml
tool_approval:
  default: auto_approve
  rules:
    - match: desktop_control
      action: require_approval
```

To keep low-risk navigation immediate while still gating clicks, typing, and value edits (fail-closed allowlist; `launch_app` is still restricted to locally allowlisted apps unless [full control](#full-control) is active), place an `auto_approve` rule before the fallback `desktop_control` rule:

```yaml
tool_approval:
  default: auto_approve
  rules:
    - match: desktop_control
      arguments:
        action: [launch_app, hover, scroll, scroll_element]
      action: auto_approve
    - match: desktop_control
      action: require_approval
```

Observation and read-only folder access (`desktop_read`) stay immediate while matched app-control actions (`desktop_control`) wait for the original requester's approval in Matrix.
Matrix approval does not replace an absent or expired local lease, and it does not cover the separate `browser` tool.
Adding a rule matching `run_desktop_shell` adds a chat confirmation before a shell request is sent, and the command still waits for approval on the computer.
Timed grants from approval cards are unavailable for `desktop_read`, `desktop_control`, `run_desktop_shell`, and desktop-targeted `browser_*` calls so a grant cannot carry over to another computer or a rotated pairing.
An explicitly enabled conversation-wide `/auto_approve` window still applies to these calls.
Local per-controller shell approvals on each paired Mac are unchanged.

## Operations

- **Rotate the local device**: Run `mindroom desktop login --replace` and revoke the old device in your Matrix account settings.
  `--replace` does not revoke the old device by itself.
  For a paired computer, then run `!desktop rotate --computer <selector>` in the agent chat and follow its pairing command.
  For a standalone Browser pin without a Desktop pairing, update the Browser pin's `device_id` and `device_ed25519` to the new device directly instead of running `!desktop rotate`.
- **Add or change cloud controllers**: The v2 command journal (`commands.sqlite3`) and `v: 2` native config isolate command history and allowlists per controller inside one storage directory, so a single bridge can serve multiple paired cloud controllers or rotate an existing controller device without switching `--storage-path`.
  In MindRoom Chat, use **Give Mac Access** in the new agent's room to add another pairing without removing existing access.
  Run `mindroom desktop setup` to re-pair or rotate an existing terminal controller in place, or to replace a single-controller terminal setup.
- **Identity mismatch**: A device ID or Ed25519 mismatch is a hard failure; treat it as a rotation or possible substitution and do not bypass it.
- **Stop**: Press `Ctrl+C` to stop the terminal bridge and its shell commands, or use **Revoke All Access** in the MindRoom Chat Computer Access menu bar item to remove all pairings there.
  Stopping the bridge or revoking control blocks new browser input, including follow-up input in an action paused at a JavaScript dialog; re-granting control does not resume that action.
  If browser startup or tab setup is already in progress, the helper lets it finish or reach its existing browser timeout, then cleans up before reporting that access has stopped.
  An app action or browser input already handed off can still take effect. If the outcome is unknown, observe local state before deciding what to do next; do not retry automatically.
- **Stronger isolation**: Run the bridge in a dedicated operating-system account and expose only a non-sensitive desktop session.

### `!desktop`

Manage your paired computers for one Desktop-enabled agent.
Run these commands in a private Matrix room containing only you and one Desktop-enabled agent, plus the owner account if it is in the room:

```text
!desktop setup
!desktop status
!desktop list
!desktop confirm <code> <verification> [--label <name>]
!desktop rotate [--computer <selector>]
!desktop rename [--computer <selector>] --label <name>
!desktop disconnect [--computer <selector>]
!desktop disconnect --computer <selector> confirm
```

To add another computer without removing existing pairings, use the terminal command from `!desktop setup` or a multi-computer-capable MindRoom Chat client.
Older MindRoom Chat versions replace a sole legacy pairing instead of adding a second computer.
Complete each setup with the confirmation command that local setup prints.
`!desktop list` lists paired computers and their canonical `pair:<ref>` selectors, and `!desktop status` reports whether Desktop is configured for you and this agent.
Use `--computer <selector>` to rotate, rename, or disconnect a specific computer by its label, hostname, device ID, or canonical selector.
Rotation replaces only the selected pairing and leaves it active until confirmation.
Give each computer a distinct name with a command such as `!desktop rename --computer pair:<ref> --label "Office Mac"`.
Custom labels cannot start with `pair:` (case-insensitive).
For tool calls, use `desktop_read(action="list_computers")` to see the choices, then pass the selector as `computer` to Desktop tools, shell, or Browser with `target="desktop"`.
A selector is required when more than one computer is paired; if a name is ambiguous, use the canonical selector from the list.
In MindRoom Chat for macOS, bare `/desktop` opens the access sheet instead of reporting status. Subcommands such as `/desktop status` still go to the agent.
`!desktop disconnect` prints a confirmation command that removes only the selected pairing.
The agent can report setup status, but it cannot start, confirm, rotate, or disconnect pairing on your behalf.

## Current Limits

Ordinary Desktop requests return individual observations, not a continuous screen stream.
On a Mac, `desktop_read` can select a display only while whole-computer control is active.
Live screen sharing requires a supported private GPT-Live call in MindRoom Chat and a separate sharing decision.
Sharing alone never grants control.

There is no unattended service installer.
