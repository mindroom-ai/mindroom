# MindRoom for macOS

MindRoom.app (`chat.mindroom.menubar`) runs local agents and local inference, opens the local dashboard, and installs or launches MindRoom Chat.
It requires macOS 14 or newer on Apple silicon.

The app has Overview, Chat, Dashboard, Local agents, Computer access, and Settings sections, with a compact menu bar companion.
Sidebar buttons support Tab and Space navigation; when you activate a section, keyboard focus follows that section instead of remaining on a previous button.
The menu shows local-agent status as a shortcut to its section, with start and stop actions when available.
Closing the window keeps the menu bar available; quitting MindRoom leaves the local-agent and inference services running.

Computer Access belongs to the separate Electron app, MindRoom Chat.app (`chat.mindroom.app`).
The Computer access section in MindRoom.app directs users there and offers to open or install it.

## Local inference

Choose **Set Up Local Model** in **Configure** to download and run AI on this Mac.
See [Local AI Models](../docs/installation/macos-app.md#local-ai-models) for setup, hardware recommendations, and limits.

## Local agents

Local agents uses **Install**, **Configure**, **Check**, and **Start** steps with independent progress markers.
Executable detection is separate from launchd status, so an installed CLI is not presented as missing when only the service has not been installed.
Existing configuration is reused.
Release builds install and update the runtime as `mindroom==<CFBundleShortVersionString>`, because the release workflow stamps the app with the same CalVer version it publishes to PyPI and publishes the app only after PyPI.
The installed version is read from the package metadata in the executable's Python environment, without starting the runtime.
A different installed version sends Local agents to **Install** with **Update needed**.
Until a status refresh finds the matching runtime, the command runner refuses setup and service install commands from every entry point.
Start, stop, and restart stay available, because they only control the installed launchd service, which keeps the runtime version pinned by `service install`.
If several Python directories in the executable's prefix contain MindRoom metadata, the version is reported as unknown and treated as a mismatch.
Builds whose version is not CalVer, including the build script's `0.1.0` fallback and SwiftPM launches without a bundle version, install the latest runtime and accept any installed version.
Set `APP_VERSION` to a published release when testing the pinned flow in a local build.
**Check Setup** runs `mindroom doctor`; its result is kept for the current session and invalidated when a refresh observes changes to the root config or adjacent `.env`.
Doctor's zero exit code can include warnings.
Only a recognized summary with no failures or warnings completes the Check step; other results keep attention visible.
Local-agent commands and the config-folder action use the configuration and storage paths saved in the launchd service, falling back to `~/.mindroom/config.yaml` for a new service.
Status refresh requests are coalesced and repeated when needed after an action, rather than dropping the newest request.
Periodic polling skips an in-flight read so slow checks still finish.
Existing services start using their saved configuration path even when the app's config file is absent.

## Chat and dashboard

Chat opens inside the app and keeps its sign-in session between launches.
Set **Chat website** in Settings for a self-hosted client; the default is `https://chat.mindroom.chat`.
HTTPS sites and HTTP loopback development sites are supported.
Sign in once in the app: existing browser cookies are not imported.
Use **Open in Browser** when you prefer your browser or a sign-in provider requires it.

Overview and the menu bar offer **Install MindRoom Chat**, the separate Electron chat app (`chat.mindroom.app`).
An existing copy from any source is found by bundle identifier through Launch Services, or as `MindRoom Chat.app` or the old name `MindRoom.app` with that identifier in `/Applications` and `~/Applications`.
It is opened only when that bundle satisfies `ChatAppSignature.installedRequirement` (the app's designated requirement: the Mac App Store build, or the Developer ID build of team `DNA6966LGZ`); otherwise Overview says why it was not opened.
Without a copy, the app takes the newest published `mindroom-ai/mindroom-chat` release that has `MindRoom-Chat.dmg` (older releases: `MindRoom.dmg`), following redirects only to GitHub's hosts, and mounts it read-only.
The image's app must be a real folder, not a link; it is copied into a staging folder of this install's own (mode `0700`, hidden) in `/Applications`, or `~/Applications` when that is not writable.
Either folder is used only when it is owned by root or the user, not writable by others, group-writable only for the admin group, and without an access control list; otherwise the install is refused.
`hdiutil` and `ditto` are stopped, then killed, after five minutes.
The staged copy must satisfy `ChatAppSignature.requirement` (Developer ID, team `DNA6966LGZ`, identifier `chat.mindroom.app`, notarized, no links out of the bundle, revocation check requested) before one exclusive rename makes it `MindRoom Chat.app`; an existing bundle is never replaced, and a copy that appeared during the download stops the install.
The image is detached by device and temporary files are removed on every path, and MindRoom never updates the chat app, which updates itself.
Set `MINDROOM_CHAT_INSTALL_E2E_DIR` to an empty folder to run the opt-in test that installs the real release there.

With the local-agent service running, **Open Dashboard** opens its dashboard inside the app.
MindRoom.app bundles `Contents/Helpers/MindRoom Desktop Helper.app` solely to call `dashboard_configuration` over private pipes.
Each lookup reads `MINDROOM_URL` and `MINDROOM_API_KEY` from the local-agent service's config-adjacent `.env`, honoring explicit process-environment overrides, without starting a bridge or browser relay.
The helper provides the key only when the dashboard port belongs to the local MindRoom launchd service.
The default dashboard URL is `http://127.0.0.1:8765`.
Automatic sign-in supports HTTP loopback addresses with an explicit port; it never sends the key to a remote dashboard.
The app exchanges the key through the existing `/api/auth/session` endpoint, refuses login redirects, and transfers only the validated HttpOnly cookie into a nonpersistent dashboard WebKit store.
Chat uses a separate persistent store; dashboard credentials never enter Chat, page URLs, JavaScript, UserDefaults, or diagnostics.
Switching sidebar sections keeps both pages alive, including chat drafts.

## Build

Building requires an Apple silicon Mac and Xcode 26 or newer, selected with `xcode-select`, including its `actool` asset compiler.
The built app still supports macOS 14 or newer.

```bash
macos/build-macos-app.sh
macos/build-macos-app.sh --dmg
```

`build-macos-app.sh` invokes `build-desktop-helper.sh`, which creates a PyInstaller onedir app in an isolated uv environment using the locked `desktop-helper` dependency group.
The release workflow runs `build-desktop-helper.sh` in a separate job without secrets or a write token, and the signing job unpacks that helper and sets `SKIP_DESKTOP_HELPER_BUILD=1`, so `build-macos-app.sh` bundles it instead of building it again.
It copies the helper into the parent, stamps matching versions, signs the helper before the parent, and runs `verify-desktop-helper.sh`.
The helper build does not modify the project environment.
The frozen helper uses its bundled `certifi` roots for HTTPS, unless `SSL_CERT_FILE` or `SSL_CERT_DIR` is explicitly set.
This avoids depending on the Python build machine's certificate paths while keeping certificate verification enabled.

The app and helper are built for `arm64` only.
Intel Macs are unsupported because runtime dependencies such as `cryptography` no longer publish Intel macOS wheels.
Sparkle's `generate_appcast` marks arm64-only builds with `sparkle:hardwareRequirements`, so existing Intel installs are not offered these updates.
The helper uses arm64 Python 3.13 and dependency wheels, and every collected Mach-O file is checked for `arm64`.
`HELPER_PYTHON` may override the managed interpreter, provided it supports `arm64`.
The helper build group excludes the backend's ML dependencies, which the desktop bridge does not use.

## Icons

The app uses a dark-glass M for dark icon appearance and a light-porcelain M for light icon appearance on macOS 26 or newer.
Icon appearance follows the system's icon style setting, which can follow light/dark appearance or be selected independently.
Older macOS releases use the static light icon generated by Xcode.
The menu bar uses the full-color blue-and-gold M, rendered from SVG at 20 and 40 pixels for 1× and 2× displays, with service status in its tooltip and menu.

`Resources/MindRoom.icon` packages the appearance variants, and `Sources/MindRoom/Resources` contains the menu bar images.
The build compiles the app icon with `actool`, copies its compiled assets into the app, and merges the generated icon metadata into `Info.plist`.
SwiftPM bundles the menu bar images for development launches; the installer copies that same bundle into the app's Resources directory.

The app artwork is reproducibly rendered from the shared vector logo by `assets/logo/app_icons.py`.
Regenerate its editable SVGs and bundled PNGs with `uv run assets/logo/generate.py` from the repository root.
AI-generated concepts informed the material treatments; the shipped app icon pixels are rendered locally from SVG.

## macOS release gates

1. Run `swift test --package-path macos/MindRoom`.
2. Build the app, verify both nested and parent signatures, and run `smoke-desktop-helper.py` against the helper.
3. Check dashboard sign-in with a running local-agent service, and check that Computer access opens or installs MindRoom Chat.
4. Notarize, staple, and launch the DMG build, then test a Sparkle update.
