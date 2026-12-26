# Shared MindRoom Chat UI destinations

MindRoom Chat and the MindRoom backend need one shared navigation model for in-app destinations.
Ordinary messages from agents and humans need persistent, tappable, copyable links that open exact in-app destinations without leaving the app or mutating state.
Trusted agent open-now requests, URL entry, menus, buttons, and the command palette must all resolve through that same destination registry instead of maintaining separate switch statements and duplicated catalogs.

## Scope and core decisions

### Canonical link format and ingress

Ordinary message links use `mindroom://ui/<destination>[?<params>]`, where `<destination>` has one to six `/`-separated safe path segments (`[A-Za-z0-9][A-Za-z0-9._-]*`) and optional query parameters are bounded strings validated against the destination schema.
Built-in destinations use one to three segments, plugin room panels use five segments (`room/panel/plugin/<pluginId>/<panelId>`), and static plugin pages use three to six segments (`page/plugin/<pluginId>` with zero to three static subpath segments), keeping one canonical path grammar across both repos with no alternate query-based subpath form.
Web and Universal Link entry points additionally accept `/ui/<destination>[?<params>]` on the current app origin (including self-hosted subpath basenames and hash-router URLs resolved via `getOriginBaseUrl` and `getAppPathFromHref`) and on the official native web origin.
Existing `/settings/:page?/` and in-app `/manage-connections/?view=...` URLs delegate to the same parser and resolver.
Message links render as ordinary `<a href="mindroom://ui/...">` elements so they persist in Matrix history, support native Copy Link actions, and require an explicit user click or Enter activation.
Clicking a destination link never invokes `window.open`, `shell.openExternal`, or an external browser; `openableHref` keeps `mindroom:` blocked from system handoff.
URL previews and external favicon lookups remain strictly `http:` and `https:` only, and `bodyUrls.ts` also filters out recognized HTTPS `/ui/...` destination URLs on the current app base or native web origin so destination links do not trigger previews or off-device lookups.

Native mobile ingress handles `mindroom://ui/...` (strictly authority `ui`, isolated from `mindroom://auth/...` SSO callbacks) and HTTPS `/ui/*` Universal Links and App Links across warm and cold launches on iOS and Android, backed by `apple-app-site-association` and `AndroidManifest.xml` intent filters.
OS-level `mindroom://` protocol packaging and multi-profile launch routing in Electron are explicitly deferred out of scope because Electron currently registers no custom URL scheme and in-app destination links already work inside Electron without OS protocol registration.

Rejected alternatives:
- Same-origin `https://chat.mindroom.chat/...` links in message bodies fail on self-hosted domains, subpath deployments, hash routers, and offline or Electron builds, and they trigger browser tabs or 404s on mismatched deployments.
- Matrix custom `org.matrix.custom.html` attributes or proprietary `data-*` spans break plain Markdown authoring, copy/paste, human message authoring, and non-MindRoom Matrix clients.
- Allowing the entire `mindroom:` scheme in message sanitizers would expose `mindroom://auth/login?loginToken=...` SSO callbacks to untrusted message HTML; sanitizers, Markdown parsers, and linkifiers therefore permit only authority `ui` (`mindroom://ui/...`) on `a[href]` and never on `img[src]`.

### Single destination registry and compile-time coverage in Chat

Chat owns the canonical destination declarations in a low-layer `src/app/destinations/` domain placed directly above `preferences` and `routes` and below `native`, `ui`, `desktop-profiles`, `matrix`, `navigation`, `plugins`, `rich-text`, and `ui-actions`.
Registration happens as a consequence of defining UI rather than maintaining a parallel manual list:
- App Settings pages and individual settings derive directly from `settingsRegistry.ts` (`settings`, `settings/<pageId>`, and `?setting=<settingId>` including Advanced settings such as `messageSpacing` and legacy page aliases).
- Room MindRoom setting definitions move to `preferences/roomSettingDefinitions.ts` so room settings pages and individual room settings (`room/settings/<pageId>` and `?setting=<key>`) derive from one declaration.
- Connections views derive directly from `CONNECTIONS_VIEWS` in `routes/pathUtils.ts` (`connections/<view>` with optional validated `agent` and syntactically valid HTTP/HTTPS origin `server`).
- `RoomAction` (`roomActions.tsx`), `PanelEntry` (`Room.tsx`), `RoomCommand` (`roomCommands.ts`), and command palette quick action descriptors (`commandPaletteActions.ts`) require a typed `destination` binding (`{ id, params? } | { excluded: NonNavigableReason }`) so adding a new entry fails `just typecheck` until classified.
- Built-in app pages, global overlays, room panels, and room dialogs are declared beside their route, shell, and room owners, and every overlay, dialog, modal, or panel atom across `src/app/` (including `desktopProfilesModalAtom`) is enumerated by an architecture test modeled on `accountState.test.ts` to require classification and block direct writes outside the destination runner and its adapters.
- Client plugins register navigable side panels (`room/panel/plugin/<pluginId>/<panelId>`) and static pages (`page/plugin/<pluginId>[/<subpath...>]`) using only an optional `navigable?: boolean` opt-in on `SidePanel` (for `placement: 'none'` panels) and `PluginPage` (for static pages without `:param` segments), deriving labels and availability from existing `label` and plugin enabled state.

### Room-bound destinations and cross-room handoff

Every `room/*` destination (`room/panel/*`, `room/settings/*`, `room/dialog/*`, and `room/panel/plugin/*`) accepts optional validated `room` (Matrix room ID or room alias) and `thread` (Matrix event ID) query parameters.
When a person clicks a `room/*` link inside a message without an explicit `room` parameter, `CheckedMessageLink` supplies the source message's room and thread context (provided by room, search, pin, and sub-agent renderers), falling back to the mounted room when available.
When a copied `room/*` link is opened from another room, from Message Search, or from `/ui/room/...`, the destination runner navigates to the target room or thread first and hands off execution through one generalized `pendingRoomDestinationAtom` (extending the existing `pendingPluginPanelAtom` lifecycle across alias resolution, join previews, and unmatched rooms rather than adding a second bridge).
When a `room/*` link omits `room` and no room is mounted, Chat refuses honestly with a localized notice instead of opening an unrelated room.

### Zero Python duplicate catalog with compatible cross-repo CI

The backend never hardcodes a duplicate destination list in Python.
Chat exports a deterministic public JSON catalog (`ui-destinations-catalog-v1.json`, `schema_version: 1`) directly from its TypeScript destination definitions and English locale resources (`src/app/i18n/englishResources.ts`).
Chat unit tests and `node scripts/export-ui-destinations-catalog.mjs --check` enforce byte-for-byte freshness of Chat's committed snapshot against live declarations, and the script supports syncing directly to a backend checkout (`--out`).
The backend packages the checked-in copy at `src/mindroom/custom_tools/ui_destinations_catalog_v1.json`, loads it via `importlib.resources`, validates its schema into frozen dataclasses, and serves both discovery (`find_ui`) and validation (`open_ui`, `open_settings`, `open_panel`) from it without runtime network calls or new services.

Cross-repo contract CI (`sharedFixturesParity.test.ts` and `chatUiBackendContract.test.ts`) validates compatibility rather than rigid byte equality across repos: when the backend catalog file is present, Chat validates `schema_version === 1` and asserts that every backend destination, alias, parameter spec, plugin pattern, and legacy wire downgrade resolves cleanly in Chat's live `resolveDestination`.
Allowing Chat to add new settings or reword English labels without failing backend `main` CI prevents cross-repo lockstep breaks and allows either repository to merge first cleanly while capability-gated contract assertions test both legacy and `open_destination` wire payloads independently.

The catalog contains only static OSS built-in declarations and parameterized plugin destination patterns (`room/panel/plugin/{pluginId}/{panelId}` and `page/plugin/{pluginId}`).
Clients never broadcast enabled plugins, server origins, account flags, or local capabilities per message or per turn.

Rejected alternatives:
- Broadcasting client capabilities or UI inventories on every turn or room join would add network traffic, bloat Matrix traffic, and disclose client-private deployment or plugin configuration to other room members and agents.
- Serving the catalog over an HTTP endpoint between Chat and backend would add runtime network coupling, break self-hosted and offline setups, and fail under version skew.
- Asserting exact byte-for-byte catalog equality across repositories in CI would break every future Chat PR that edits an English label or adds a setting until a lockstep backend PR merges.

## Wire and catalog contracts

### Catalog schema (`ui-destinations-catalog-v1.json`)

```json
{
  "schema_version": 1,
  "scheme": "mindroom://ui/",
  "destinations": [
    {
      "id": "settings/notifications",
      "target_destination": "settings/notifications",
      "kind": "settings_page",
      "scope": "global",
      "title": "Notifications",
      "description": "Configure desktop, push, and sound notifications.",
      "keywords": ["alerts", "push", "sounds"],
      "aliases": [],
      "url": "mindroom://ui/settings/notifications",
      "auto_openable": true,
      "params": [
        { "name": "setting", "required": false, "enum": ["notificationSound"], "description": "Focus a specific setting tile." }
      ],
      "availability": {
        "platforms": ["web", "desktop", "ios", "android"],
        "requires": []
      },
      "wire": {
        "legacy_action": "open_settings",
        "legacy_field": "section",
        "legacy_value": "notifications"
      }
    }
  ],
  "patterns": [
    {
      "id": "room/panel/plugin/{pluginId}/{panelId}",
      "kind": "plugin_panel",
      "scope": "room",
      "title": "Enabled plugin room panel",
      "description": "Open a side panel contributed by an enabled client plugin in a room.",
      "keywords": ["plugin", "panel", "extension"],
      "url_template": "mindroom://ui/room/panel/plugin/{pluginId}/{panelId}",
      "auto_openable": true,
      "segments": {
        "pluginId": "^[a-z0-9][a-z0-9-]{0,63}$",
        "panelId": "^[a-z0-9][a-z0-9-]{0,63}$"
      },
      "params": [
        { "name": "room", "required": false, "pattern": "^[!#].{1,254}$", "description": "Optional target Matrix room ID or alias." },
        { "name": "thread", "required": false, "pattern": "^\\$.{1,254}$", "description": "Optional target Matrix thread root event ID." }
      ],
      "availability": {
        "platforms": ["web", "desktop", "ios", "android"],
        "requires": ["plugin_enabled"]
      }
    },
    {
      "id": "page/plugin/{pluginId}",
      "kind": "plugin_page",
      "scope": "global",
      "title": "Enabled plugin page",
      "description": "Open a static page contributed by an enabled client plugin.",
      "keywords": ["plugin", "page", "extension"],
      "url_template": "mindroom://ui/page/plugin/{pluginId}",
      "auto_openable": true,
      "segments": {
        "pluginId": "^[a-z0-9][a-z0-9-]{0,63}$"
      },
      "optional_tail_segments": {
        "max": 3,
        "pattern": "^[a-z0-9][a-z0-9._-]{0,63}$"
      },
      "params": [],
      "availability": {
        "platforms": ["web", "desktop", "ios", "android"],
        "requires": ["plugin_enabled"]
      }
    }
  ]
}
```

Every individual app setting from `SETTINGS` and every MindRoom room setting from `ROOM_SETTING_SECTIONS` also appears as a searchable `destinations` entry (`kind: "setting"` or `"room_setting"`) with `target_destination` (`settings/<pageId>` or `room/settings/mindroom`), `fixed_params: { "setting": "<id>" }`, canonical `url` (such as `mindroom://ui/settings/notifications?setting=notificationSound` or `mindroom://ui/settings/appearance?setting=messageSpacing`), and `advanced: true` when inside an `AdvancedFold`.
Every `scope: "room"` destination declares optional `room` and `thread` parameters in `params` with bounded lengths up to 255 characters to accommodate Matrix room IDs, aliases, and event IDs.

### Matrix UI action wire contract (`io.mindroom.ui_action`, version 1)

Existing authority checks remain unchanged on every `io.mindroom.ui_action` event: `msgtype: "m.notice"`, `version: 1`, trusted joined MindRoom agent sender, joined viewer, `agent_user_id === sender`, `room_id === room.roomId`, matching `thread_id` and `m.relates_to`, non-redacted original content without edits (except `show_canvas`), and `requester_id === viewerId` (except `show_canvas` click-to-open for joined members).
Auto-open continues to require a live unedited event inside the 60-second window while `SyncState.Syncing`, an active focused app window, and a sender homeserver allowed by `autoOpenFromHomeservers`.

The wire contract adds one `version: 1` action variant alongside the preserved legacy actions:

```json
{
  "version": 1,
  "action": "open_destination",
  "requester_id": "@alice:localhost",
  "agent_user_id": "@mindroom_researcher:localhost",
  "room_id": "!room:localhost",
  "thread_id": "$thread",
  "destination": "settings/notifications",
  "params": {
    "setting": "notificationSound"
  }
}
```

`params` is omitted when empty; every key and value must be a bounded string validated against the destination schema.
New Chat normalizes `show_computer`, `open_panel`, `open_settings`, and `open_destination` into one destination request with `initiator: "agent"` and `senderAgentUserId: action.agent_user_id`, executing them through the single destination resolver.

### Backend `chat_ui` tool surface, restrictions, and backwards compatibility

The `chat_ui` toolkit exposes two new functions while preserving existing tool names, tool filters, approval rules, and wire compatibility:
- `find_ui(query="", kind=None, limit=10)`: read-only search over the packaged catalog returning matching fixed `destinations` (with canonical `destination`, `params` specs, `fixed_params`, `kind`, `scope`, `title`, `url`, ready-to-use `markdown` `[Title](mindroom://ui/...)`, and `availability`) plus matching parameterized `patterns` (with `url_template`, `segments`, `optional_tail_segments`, and `params`), automatically binding `room` (and `thread` when present) into the emitted `url` and `markdown` for `scope: "room"` entries whenever a tool runtime room context is active, without sending Matrix events.
- `open_ui(destination, params=None)`: validates `destination` and `params` against the packaged catalog (including strict plugin patterns), enforces tool restrictions and sender/room scope, and emits an `io.mindroom.ui_action` v1 notice addressed to the requester in the current room or thread.
- `open_settings(section="general", setting=None)` and `open_panel(panel="members")`: remain registered for existing prompts and tool configs (such as browser instructions referencing `open_panel(panel='computer')`), delegating validation and dispatch through `open_ui` against the packaged catalog instead of hardcoded Python literals.

Tool restrictions and approval policies stay strictly equivalent so `open_ui` never bypasses existing controls:
- `ToolkitFinishing` records explicit `exclude_tools` names so `open_ui` refuses any `settings` or `settings/*` destination when `open_settings` is excluded and refuses any `room/panel/*` destination (including plugin panels) when `open_panel` is excluded, while explicit `include_tools` allowlists continue to control which functions are offered.
- `ToolMetadata.approval_aliases` accepts `ApprovalAlias | tuple[ApprovalAlias, ...]` (preserving the existing `ApprovalAlias` constructor and single-alias API), and `chat_ui` registers `open_ui` against both `open_settings` and `open_panel` approval judges so existing approval rules on `open_settings` or `open_panel` (including argument-specific rules) also gate equivalent `open_ui` calls and fail closed on missing or invalid `destination` arguments.
- A timed grant for `open_ui` is limited to the approved destination rather than shared across destinations.

Sender and room binding stay strict on agent requests:
- For `room/panel/computer`, trusted agent requests remain bound to the authenticated requesting agent; if `params` includes `agent`, both backend validation and Chat reject any value that does not match the requesting `agent_user_id` instead of redirecting to another agent or silently dropping `agent` during downgrade.
- For `scope: "room"` destinations on agent `open_ui` calls, if `params` includes `room` or `thread`, backend validation rejects any value that does not match the active request's canonical `room_id` or `thread_id` so agents cannot emit cross-room notices.

Wire downgrade rules preserve older Chat clients automatically whenever an exact v1 equivalent exists:
- `room/panel/computer` (with no `agent` param or an `agent` param matching the requesting agent, and no cross-room params) emits `action: "show_computer"` through the existing per-reply deduplication lock (`_show_computer`).
- `room/panel/members` emits `action: "open_panel", panel: "members"`.
- An unfocused Settings page emits `action: "open_settings"` only when it is one of the seven pages older clients know, and always uses its declared legacy section (`general`, `account`, `notifications`, `devices`, `emojis-stickers`, `developer`, or `about`) regardless of the caller's spelling.
- All other destinations, including newer Settings pages and focused settings, emit `action: "open_destination"`.

Every emitted `m.notice` also includes a readable plain-text fallback `body` describing the target so older Chat builds that cannot render unknown `open_destination` notices and non-MindRoom Matrix clients still show clear text without broken links.

## Security, safety, and UX invariants

1. **No auto-open from ordinary messages**: Rendering `mindroom://ui/...` links in messages never opens a destination; only explicit user activation or a trusted live `io.mindroom.ui_action` notice addressed to the requester opens UI.
2. **Human authoring parity**: Both incoming rendering (`sanitize.ts` including `sanitizeComposedHtml`, `inline/rules.ts`, `linkifyjs` with `registerCustomProtocol('mindroom', true)`) and outgoing composer authoring (`composerMarkdown.ts` `allowsLink` and `smartPaste.ts` link paste over selection) share `isMindroomUiHref`, so humans can type, paste, edit, and send `mindroom://ui/...` links just like agents.
3. **No mutation, sending, or authorization on follow**: Following a destination link or `open_destination` action may only navigate, open a dialog or panel, expand an `AdvancedFold`, scroll, highlight, and call `.focus({ preventScroll: true })`.
   It never toggles settings, clicks buttons, creates rooms or triggers, sends invites or messages, starts microphone recording, writes to the clipboard, or submits OAuth/OpenID handoffs.
   Connections destinations always include an explicit `view` query parameter on `/manage-connections/` so `isConnectionsHandoff` remains false and Connections stays in-app.
   Any `server` parameter on Connections is syntax-validated as an `http:` or `https:` origin with no credentials, path, query, or fragment; `ConnectionsHost` already handles discovered browser servers, pending config loads, and untrusted server notices safely without triggering browser handoff.
4. **Strict scheme isolation and spoof protection**: Message sanitizers on both backend and Chat allow `mindroom:` exclusively for `mindroom://ui/...` on `a[href]` with no credentials, port, control characters, or backslashes.
   `mindroom://auth/...` stays rejected in message links and isolated to native SSO handlers.
   `linkTextMisleads` compares the full normalized destination path and sorted query parameters for `mindroom://ui/...` links so mismatched link text triggers `ExternalLinkDialog` confirmation instead of silently redirecting.
5. **Honest unavailable, initiator-aware, and skew handling**: Availability evaluation takes `initiator: "user" | "agent"` so an active human worker-computer control lock (`controlling`) blocks only agent `ChatUiAction` requests and never blocks a person's own clicks on Settings or other destinations.
   When a target is unknown (version skew), belongs to another platform (such as `apple-watch` on web or `thisMac` outside Electron macOS), lacks required scope or permissions (such as `server-accounts` for non-admins, room destinations with no room context, `room/settings/mindroom` in a Space, or `room/dialog/invite` without invite power level), or refers to a disabled feature or plugin, Chat refuses cleanly and surfaces a localized notice naming why rather than silently falling back to `appearance` or failing with no feedback.
6. **Draft, room, Back/swipe, and non-trapping ingress**: Opening Settings, Room Settings, room panels, or dialogs keeps the active room and thread mounted underneath so composer drafts survive untouched.
   Full-page destinations (`connections/*`, `page/*`, `page/plugin/*`) push history with `DESTINATION_RETURN_STATE` (`{ returnToOrigin: true, phoneNavDrawerClosed: true }`), preserved in `historyStack.ts` across same-page `REPLACE` navigations so filter or query normalization never drops the return marker and section-index pages never pop open the phone drawer on arrival.
   One shell-level `useDestinationReturnBack` hook enables `useEdgeSwipeBack` across all destination-opened full pages (including Audit, Threads, Activity, Explore, Search, Create/Join room, Usage, Canvases, Connections, and Plugin pages), `PhoneBackButton` honors `isDestinationReturnActive`, and `ConnectionsHost` keeps its existing `onBack` chevron without adding a second chevron.
   `/ui/*` (`DestinationRoute`) and `/settings/:page?/` (`SettingsDeepLink`) always resolve via `{ replace: true }` (or `navigate(-1)` for warm in-app overlay opens) so `/ui/...` never stays in browser history and never traps Back on warm or cold launches.

## Explicitly non-linkable UI and rationale

The following surfaces are intentionally excluded from `mindroom://ui/` and enforced by compile-time bindings and `NON_NAVIGABLE_UI_EXCLUSIONS` architecture tests:
- **Auth, pairing, OAuth, and token-bearing routes** (`/`, `/login/`, `/register/`, `/reset-password/`, `/connect/`, `/invite/`, bare `/connections/` browser handoff, `/api/oauth/*/authorize|reset`, `mindroom://auth/...`): navigating to auth or token flows from messages risks session disruption, pairing-code misuse, or unintended authorization.
- **Privileged or out-of-shell floating windows** (`/quick-capture/`, `/shell-approval/`): shell approval is a security gate that message content and agents must never invoke or focus.
- **Security-critical, account-switching, incoming-prompt, or destructive modals** (`LogoutDialog`, `RecoveryDialogRenderer`, `IncomingVerificationRequests`, `IncomingPairInviteModal`, `desktopProfilesModalAtom`, `LeaveRoomPrompt`, `ArchiveRoomMenuItem`, `TakeOffEntry`): must only be entered via explicit trusted chrome or cryptographic events, never via links.
- **State-mutating actions, toggles, and inline pickers** (`toggle-theme`, `markRead`, `resolveThread`/`unresolveThread`, `toolCalls` switch, room notification mutator, `transcribeMeeting`, `copyLink`, inline palette theme/layout/language switchers): violate the no-mutation-on-follow invariant; navigation points to the owning Settings page or setting tile instead.
- **Session-ephemeral or entity-parameterized surfaces** (room panels `call`, `transcript`, `attachments`, split-pane `thread`; `UserRoomProfileRenderer`; parameterized room, space, event, and server routes `/home/:room`, `/room/:room`, `/:space/*`, `/explore/:server/`; legacy `/inbox/*` redirect; plugin panels with `placement: 'none'` unless `navigable: true`; dynamic plugin pages with `:param` segments): Matrix permalinks (`matrix.to` and canonical room routes) already own room, thread, event, and user navigation, while session-only panels have no stable cross-session identity.

## Delivery and cross-repo handoff

1. **Independent implementation**: Chat implements `src/app/destinations/`, type-enforced `destination` bindings and atom coverage tests, the unified `useOpenDestination()` runner with `pendingRoomDestinationAtom`, full message rendering and human composer link support, `/ui/*` and mobile native ingress, the shell-level Back/swipe return hook, existing-path migrations, and the catalog exporter.
   Backend implements `src/mindroom/custom_tools/ui_destinations.py` (catalog loader, search, validator), `find_ui`, `open_ui`, migrated `open_settings` and `open_panel`, `exclude_tools` and multi-alias `approval_aliases` equivalence, `mindroom://ui/` href sanitization in `message_builder.py`, `classify.py` updates, `tach.toml`, and `chat_ui_contract_fixture.py` updates against a schema-valid bootstrap fixture using real setting IDs (`notificationSound`, `messageSpacing`).
2. **Catalog convergence**: Once Chat exports the real `ui-destinations-catalog-v1.json`, sync it into `src/mindroom/custom_tools/ui_destinations_catalog_v1.json`, regenerate backend tool metadata and Agno parity schemas (`tools_metadata.json`, `schemas.json`, `schemas_all_enabled.json`), regenerate Chat's `chatUiBackendContract.json`, and run `sharedFixturesParity.test.ts` plus `chatUiBackendContract.test.ts` against both checkouts.
3. **Compatible rollout**: Because `sharedFixturesParity.test.ts` checks catalog schema and live resolution compatibility (allowing Chat to be ahead of Backend) and contract tests gate `open_destination` assertions on fixture capability, either PR can merge cleanly while reciprocal `Depends-On` verifies full end-to-end compatibility before merge; older Chat builds degrade gracefully by stripping unknown link schemes to plain labels and continuing to honor legacy `open_settings`, `open_panel`, `show_computer`, and readable fallback notice bodies.
