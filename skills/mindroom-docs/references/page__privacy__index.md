# Privacy Policy

Last updated: 2026-12-02

This Privacy Policy explains how MindRoom and related MindRoom clients/services handle information.

## Scope

This policy applies to:

- MindRoom software running in local, self-hosted, or hosted installations
- MindRoom services and documentation operated by MindRoom
- MindRoom client applications (including the iOS and Android apps, the macOS app, and the MindRoom Browser Control browser extension)

## Who Can Access Your Information

This policy distinguishes between the MindRoom software, the operator of a MindRoom installation, the MindRoom project maintainers, and external service providers.

- **MindRoom software** means the open-source software running in a local, self-hosted, or hosted installation.
- **Installation operator** means the person or organization that controls that installation, its machine or server, and its storage.
- **MindRoom project maintainers** means the people who develop and publish the open-source MindRoom project.
- **External service providers** include the Matrix homeserver, AI model provider, Google, and any other service that you or the installation operator configure.

For a local or self-hosted installation, the MindRoom project maintainers do not automatically receive or have access to its OAuth tokens, Google data, prompts, agent responses, local sessions, or locally stored files merely because the software is installed or used.

The installation operator and anyone with administrative or filesystem access to the machine or storage may be able to access locally stored credentials and data.
Application-level access is separately controlled by authenticated requester identity, agent authorization, room membership, and the configured credential scope.
Being signed in to the computer does not by itself grant access to MindRoom data, and an authorized Matrix user may interact with a locally running MindRoom installation without being signed in to that computer.

Project maintainers do not gain access to local installation data merely by being maintainers.
When the same people operate a MindRoom-hosted service that you choose, they can process the data available to that hosted component in their separate role as its service operator.
Project maintainers may also receive specific information that you deliberately send in a support request.
For example, a Matrix homeserver operator can access plaintext message content in unencrypted rooms, while end-to-end encrypted rooms protect message bodies from the homeserver but not message metadata.

## Information Needed to Operate the App

To provide messaging features, MindRoom and your selected homeserver process data that is required for delivery, sync, and account functionality:

- account identifiers (for example, Matrix user IDs)
- messages and files you choose to send through your configured homeserver
- room metadata (room names, avatars, membership)
- app configuration and local preferences stored on your device
- diagnostic information you choose to share with support

If you use MindRoom's hosted control plane, it also processes account profile and status data, subscription and payment records, hosted instance records, audit events, and marketing or analytics consent choices.
These records support service operation, billing, security, fraud prevention, compliance, and the preferences you select.
Hosted account and instance data is stored with Supabase, and payment processing is handled by Stripe.

This documentation site and the public pages of app.mindroom.chat (not the signed-in dashboard) count page views, link clicks, downloads, and form submissions (never their contents) with a self-hosted instance of Plausible Analytics, which sets no cookies and reports only aggregate statistics.

## Matrix and Homeservers

MindRoom is built on Matrix.

- Message content, media, and account data are primarily stored and processed by the Matrix homeserver you choose so chats can work.
- If you use a third-party or self-hosted homeserver, that server's privacy policy also applies.
- This is protocol-level message delivery/storage behavior, not hidden background monitoring.

## Push Notifications

Mobile clients use MindRoom's open-source push gateway at `https://push.mindroom.chat/_matrix/push/v1/notify` unless push is disabled or configured to use a self-hosted gateway.

- **Data in transit**: The gateway is a stateless relay with no database; it forwards delivery payloads and device push tokens to Apple Push Notification service (APNs) or Google Firebase Cloud Messaging (FCM), which process notifications under Apple's and Google's respective privacy policies.
  To render notifications in `full` format, the gateway can receive unencrypted event content and details such as room and event IDs, unread counts, and sender or room information; it does not receive plaintext for encrypted messages.
  The `event_id_only` format omits message content, sender display names, and room names.
  Moving a homeserver behind Cloudflare Access does not update existing push registrations, so `full` registrations can still send content.
  See [Cloudflare Access & Tunnel](https://docs.mindroom.chat/deployment/cloudflare-access/) for migration precautions.
- **Logging and retention**: Starting with the 2026-12-01 logging cutover, HTTP access and per-push delivery logging are disabled, and push payloads are not stored.
  Unexpected service or upstream dispatch errors may still be logged at `ERROR` level, with best-effort scrubbing of recognized tokens, Matrix identifiers, and IP addresses.
  Pre-cutover logs age out under existing log and backup retention schedules, but manually retained backups persist until removed.
- **Aggregate metrics**: Error tracking and request tracing are disabled, and the gateway provides non-public health and usage metrics such as push totals, status codes, and process metrics without exposing device tokens or user identifiers.
  The metrics include rolling 24-hour and 7-day estimates of distinct device registrations targeted, computed in memory with an ephemeral key discarded on restart.

The [public gateway page](https://push.mindroom.chat/) and [`mindroom-sygnal` source](https://github.com/mindroom-ai/mindroom-sygnal) are available for independent review.

## Open Source Transparency

MindRoom is open source.

- Source code is publicly available at `https://github.com/mindroom-ai`.
- The app and supporting services can be independently audited by anyone.

## iOS Permissions

The iOS app may request access to:

- **Microphone**: to record voice messages and speak in calls.
- **Camera**: to capture photos or videos for chat attachments and share live video in calls on supported clients.
- **Photo Library**: to select media to send.
- **Photo Library Add Access**: to save media to your device.
- **Local Network**: to connect to a local/self-hosted Matrix homeserver on your network.

These permissions are only used to provide the corresponding app features.
In a supported private agent call, live camera video is sent to OpenAI only after you explicitly confirm in-call sharing.
See [native viewing in voice calls](https://docs.mindroom.chat/voice-calls/#native-viewing-with-gpt-live-12) for requirements and what happens after you stop sharing.

## Browser Extension

**MindRoom Browser Control** lets a paired MindRoom agent work in your signed-in browser profile.
The extension sends data only to the MindRoom Desktop bridge on your computer, through the local Native Messaging host (`chat.mindroom.browser`).
The extension itself does not open remote network connections, load remote code, or send telemetry or analytics.

When it connects, the extension automatically sends the local host the browser name, user agent, extension version, and per-session instance ID, along with the pause state and attached tab IDs.
While connected, it sends metadata for newly opened tabs (including their URL, title, and active state) and the IDs of closed tabs, even while paused.
The extension does not send separate tab-update notifications; the local bridge can request current tab metadata without attaching a debugger.
The toolbar popup reads tab metadata locally to show the active and attached tabs.
For page-level access, the extension attaches `chrome.debugger` as needed for an agent request on an eligible tab or when you choose **Attach Active Tab**.
It can also attach to tabs an agent creates and eligible pop-ups opened by attached pages.
While a tab is attached, the extension forwards Chrome debugger events (`chrome.debugger.onEvent`) and their payloads to the local host as they occur. These can include console messages and page errors.
Internal pages using `chrome://`, `brave://`, `edge://`, `vivaldi://`, `devtools://`, `chrome-extension://`, or `view-source:` and Chrome Web Store pages are blocked from attachment.

The extension uses these browser permissions:

- `debugger`: Inspect the DOM and accessibility structure, capture screenshots, and run requested actions on attached tabs.
- `tabs`: Read tab metadata and open, switch to, or close tabs for browser control.
- `tabGroups`: Place agent-created tabs in a blue **MindRoom** tab group where supported.
- `nativeMessaging`: Exchange requests and results with the local MindRoom Desktop host.
- `alarms`: Check once a minute and reconnect to the local host if needed, including after the Manifest V3 service worker restarts.
- `storage`: Keep the per-session instance ID and tab-ownership metadata in `chrome.storage.session`, and save your **Pause** setting in `chrome.storage.local`.
  If reading the saved setting fails, automation starts paused. Reloading from the popup temporarily carries the instance ID and tab-ownership metadata in local storage.

When an agent runs a browser action, the local bridge sends the requested results, such as tab metadata, page content, or screenshots, through your configured Matrix homeserver to your paired MindRoom installation.
Those results are end-to-end encrypted: the homeserver sees encrypted payloads and routing metadata, not the contents.
Your paired installation may be local, self-hosted, or MindRoom-hosted. It may send relevant results to your configured AI model provider to complete the request.
Separately, websites receive form data and files directly from your browser when you or an authorized agent submit a form or upload a file.
Results may remain in local storage or agent session history as described in [Data Retention](#data-retention).

MindRoom project maintainers do not collect browser data directly through the extension.
If you use a MindRoom-hosted installation, see [Who Can Access Your Information](#who-can-access-your-information) for what MindRoom can process in its separate role as the service operator.
MindRoom does not sell browser data or use it for advertising or model training.
MindRoom uses and transfers information received through the Chrome Web Store version of the extension in accordance with the Chrome Web Store User Data Policy, including the [Limited Use requirements](https://developer.chrome.com/docs/webstore/program-policies/limited-use).

In the toolbar popup you can pause automation, detach individual tabs or all tabs, and close agent-created tabs.
**Pause** detaches currently attached tabs and blocks new debugger attachments, preventing page inspection through the debugger until you resume.
It does not disconnect the local relay: tab metadata can still be relayed locally, and an already connected bridge may still close a known unattached tab.
You can uninstall the extension at any time from your browser's extension settings.

## How We Use Information

We use information to:

- provide messaging and collaboration features
- deliver media upload/download and rendering features
- support account, authentication, and SSO flows
- respond to support requests
- improve reliability and fix bugs

## Sharing

We do not sell your personal information.

Information may be shared only as needed to:

- operate the service features you request (for example, with your configured Matrix homeserver)
- comply with legal obligations
- investigate abuse or security incidents

## Google API Services

The MindRoom software running in your selected installation accesses Google user data only after you connect a Google integration and grant the requested permissions.
Granting that access does not give the MindRoom project maintainers general access to your Google Account or automatically send them your OAuth tokens or Google data from a local or self-hosted installation.
When a paired local installation uses MindRoom's desktop OAuth client, the provisioning service sends the app client configuration to that installation and Google returns the authorization response directly to its loopback callback.
The local MindRoom process performs the token exchange with Google and stores the resulting tokens; the provisioning service does not receive the Google authorization code, tokens, or Google API data.
Hosted MindRoom SaaS instances using the shared Web OAuth app send the browser's Google authorization response through the platform relay.
The relay exchanges codes and refreshes tokens on behalf of the hosted installation without storing codes or tokens or reading Google Workspace content.
The Google Web app client secret stays in the platform backend; it is never sent to the hosted installation.
The installation stores its access tokens and sealed, tenant-bound refresh handles in its credential store.

Control of the OAuth app registration lets the project maintainers manage or disable the client, but it does not by itself reveal a user's OAuth tokens or Google data to them.

Depending on the integrations you connect, this data can include your Google identity information, Gmail messages and metadata, Drive file metadata and contents, Docs document contents, Calendar data, Sheets spreadsheet values, Tasks task lists and tasks, and Google Cloud data such as BigQuery table schemas and query results.

The MindRoom software uses this data only to provide the user-facing agent features that you request or configure, such as searching email, reading a Drive file, editing a document, managing a calendar event, reading and updating a spreadsheet, creating and completing a task, or running a read-only BigQuery query.

Google connections follow the selected agent's saved effective execution scope.
MindRoom uses `private.per` first, then `agents.<name>.worker_scope`, then `defaults.worker_scope`, otherwise no scope:

- With effective scope `user`, the connection is isolated to the authenticated Matrix requester and can be used by that requester's user-scoped agents.
- With effective scope `user_agent`, the connection is isolated to the authenticated Matrix requester and the selected agent.
- With effective scope `shared`, the connection belongs to the selected agent, so any user authorized to invoke that agent can cause it to access the connected Google Account and may receive Google data in the agent's response.
- With no private, per-agent, or inherited scope, the connection is stored at the installation level and is not isolated by requester.

Relevant Google data is sent to the AI model provider that you configure for inference so the agent can complete your request.

The MindRoom project does not use Google user data to train or improve generalized, foundational, or frontier AI models.

OAuth tokens are stored in the selected installation's MindRoom credential store, and Google data returned by a tool may be retained in its session storage and Matrix conversation history.

Your configured Matrix homeserver and AI model provider process data only as needed to provide the features you request and under their respective terms and privacy policies.

The MindRoom project does not sell Google user data, use it for advertising, use it to determine creditworthiness, or transfer it except as needed to provide the features you request, comply with law, or protect security.

You can stop future Google API access by disconnecting the integration in MindRoom or revoking MindRoom from your Google Account permissions, and you can delete locally retained data by deleting the relevant MindRoom sessions, Matrix messages, or local storage.

The MindRoom software's use and transfer of information received from Google APIs adheres to the [Google API Services User Data Policy](https://developers.google.com/terms/api-services-user-data-policy), including the Limited Use requirements.

## Data Retention

Retention depends on the system component:

- data stored on Matrix homeservers is retained according to the homeserver operator's policies
- starting with the 2026-12-01 cutover, the MindRoom push gateway (push.mindroom.chat) keeps no HTTP access logs, no per-push delivery logs, and no stored push payloads; scrubbed error logs and ephemeral in-memory aggregate metrics are used for operations, while pre-cutover logs follow existing archive and backup retention
- local app data remains on your device until you remove it or delete the app
- runtime sessions, credentials, workspaces, files, and persistent volumes are retained until the installation operator removes them or applies its own retention policy, except where component-specific cleanup applies
- attachment metadata and eligible managed `incoming_media/` files older than 30 days are pruned opportunistically during new attachment registration
- the hosted control plane schedules hard deletion of soft-deleted application accounts after a 7-day grace period
- hosted non-critical audit logs are scheduled for deletion after 90 days; selected security and deletion audit events are excluded from that ordinary cleanup
- support emails and diagnostics may be retained for support and security purposes

Registering a local or workspace file as an attachment retains a copy of its bytes in managed `incoming_media/` storage, subject to the same cleanup.
Attachment cleanup does not delete unmanaged source or workspace files or copies retained by Matrix homeservers.
Active attachment references and filesystem failures can preserve local media beyond 30 days.
Scheduled cleanup describes the repository's configured policy, not proof that a particular deployment has completed every cleanup run.

## Account Deactivation / Deletion

To download your hosted platform records, see [Export hosted account data](https://docs.mindroom.chat/support/#export-hosted-account-data).

The MindRoom iOS app provides an in-app account deactivation path:

- `Settings` -> `Account` -> `Delete / Deactivate Account`

Actual deletion/deactivation behavior depends on the capabilities and policies of your Matrix homeserver.

Hosted MindRoom service account deletion is a separate control-plane flow with a 7-day grace period and is not triggered by Matrix account deactivation.
Requesting deletion stops the account's hosted instances right away and lets its paid Stripe subscriptions end at the end of their current billing period; cancelling the deletion within the grace period keeps them.
After the grace period, the hard-delete procedure cancels any remaining subscription, uninstalls the account's hosted instances, including their Matrix homeserver data, persistent volumes, and platform-paid AI keys, then targets application-database subscription, instance, audit-log, and subscription-linked usage records, and finally deletes the authentication user, which removes the account record.
Payment and webhook-event rows are kept for accounting with only their account link cleared; they keep Stripe customer and subscription identifiers, and webhook payloads can include the account ID and invoice contact details.
It does not delete Stripe customer or subscription records or copies of Matrix data held by other homeservers; those processors and operators have separate deletion boundaries.

## Security

We use reasonable measures to protect information, but no system is completely secure.

## Children's Privacy

MindRoom is not intended for children under 13 (or the minimum age required in your jurisdiction) without appropriate supervision and authorization.

## Changes to This Policy

We may update this policy from time to time. The "Last updated" date will change when material updates are published.

## Contact

For privacy questions, contact:

- [support@mindroom.chat](mailto:support@mindroom.chat) for private account, privacy, or data requests
- [MindRoom GitHub issues](https://github.com/mindroom-ai/mindroom/issues) for general policy questions; do not post personal data or private account details publicly
