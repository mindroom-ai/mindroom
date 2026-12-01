---
icon: lucide/eye-off
---


# Privacy Policy

Last updated: 2026-12-01

This Privacy Policy explains how MindRoom and related MindRoom clients/services handle information.

## Scope

This policy applies to:

- MindRoom software running in local, self-hosted, or hosted installations
- MindRoom services and documentation operated by MindRoom
- MindRoom client applications (including the iOS and Android apps)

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

Mobile clients use MindRoom's push gateway at `https://push.mindroom.chat/_matrix/push/v1/notify` unless push is disabled or configured to use a self-hosted gateway.
The gateway runs open-source [Sygnal](https://github.com/element-hq/sygnal) `v0.17.0` with [`mindroom-sygnal`](https://github.com/mindroom-ai/mindroom-sygnal).

What the homeserver sends to the gateway depends on the push format:

- **`event_id_only`**: The iOS app requests this format when registering push after discovering the homeserver's Cloudflare Access advert.
  The homeserver sends the event ID, room ID, unread count, and device push token, along with the app's opaque routing tag (`mindroom_account`) for the account on that device.
  It omits message content, sender display names, and room names.
- **`full` (default)**: The homeserver sends room and event IDs and available sender and room metadata, such as the sender user ID and display name and the room name or alias.
  For encrypted events such as `m.room.encrypted` messages, it sends the encrypted event payload, never the message plaintext, and includes a cleartext ring hint for incoming calls.
  For unencrypted messages, it sends the message event body so the gateway can format and truncate a notification preview before forwarding it.
  Unencrypted events can still occur in an encrypted room: for example, the gateway can receive a `reason` note from an invitation (`m.room.member`) as unencrypted event content.

The gateway uses no database and keeps temporary HTTP request buffers in RAM-backed storage (`/tmp` on `tmpfs`), not on disk.
It sends the device push token and a delivery payload to Apple Push Notification service (APNs) for iOS or Google Firebase Cloud Messaging (FCM) for Android.
Depending on the format, the delivery payload can include the routing tag, room and event IDs, unread counts, the sender's Matrix user ID and display name, the room name, and alert text such as an unencrypted message preview or an incoming call alert.
MindRoom's APNs and FCM pushkins omit encrypted event payloads from outgoing notifications.
If the Android FCM pushkin falls back to stock Sygnal `GcmPushkin` after a startup initialization error, Sygnal copies string-valued event content fields into the FCM data payload, truncating them to a per-field size limit.
For encrypted events, this can include ciphertext, but never the message plaintext.
For unencrypted events, the fallback can send message fields such as `body`, `formatted_body`, and media `url` in full when they fit the limit, rather than just a shortened preview.
Apple and Google process these notifications under their own privacy policies.

- **Logging and retention**: For pushes processed since the 2026-12-01 logging cutover, the gateway does not store push payloads or keep separate records of device push tokens or Matrix identifiers.
  HTTP access logging is disabled at both the reverse proxy and the gateway, and `X-Forwarded-For` request logging is off.
  Per-push delivery logging is disabled, including routine APNs per-notification failures from `aioapns`.
  Unexpected service exceptions and permanent upstream FCM dispatch errors may still be logged at `ERROR` level.
  For permanent FCM dispatch errors, the log includes status and error codes but no device push tokens or raw response bodies.
  As a defense-in-depth measure, an automated filter uses regular expressions to scrub recognized device push tokens, bearer tokens, Matrix room, event, user, and alias IDs, and IP addresses from these logs on a best-effort basis.
  The filter can miss identifiers in unexpected error traces.
  Archived systemd journals and scheduled ZFS snapshots containing pre-cutover logs age out automatically on their normal rotation schedules.
  Manually held or named snapshots on backup storage remain until manually deleted.
- **Aggregate activity and operational metrics**: OpenTracing and Sentry are disabled.
  Prometheus metrics for the operator are published only on the host loopback interface (`127.0.0.1`) and not exposed publicly.
  The metrics do not expose device tokens or user identifiers.
  They include push dispatch counts by platform and kind, counts by HTTP, APNs, and FCM status code, standard process and timing metrics, and rolling 24-hour and 7-day estimates of distinct device registrations targeted by pushes.
  The estimates do not confirm delivery.
  The gateway uses bounded in-memory tracking per platform and a random HMAC key held only in RAM and discarded on restart.

The [public gateway page](https://push.mindroom.chat/) and the source linked above are available for independent review.

## Open Source Transparency

MindRoom is open source.

- Source code is publicly available at `https://github.com/mindroom-ai`.
- The app and supporting services can be independently audited by anyone.

## iOS Permissions

The iOS app may request access to:

- **Microphone**: to record voice messages
- **Camera**: to capture photos/videos for chat attachments
- **Photo Library**: to select media to send
- **Photo Library Add Access**: to save media to your device
- **Local Network**: to connect to a local/self-hosted Matrix homeserver on your network

These permissions are only used to provide the corresponding app features.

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
- for pushes processed since the 2026-12-01 logging cutover, the MindRoom push notification gateway (push.mindroom.chat) retains no HTTP access or per-push delivery logs and does not store push payloads; estimates of distinct device registrations targeted by pushes are computed in memory and reset on restart
- a best-effort filter scrubs recognized tokens, Matrix identifiers, and IP addresses from `ERROR`-level push gateway service logs as defense in depth, but unexpected error traces may still contain values it does not recognize
- archived systemd journals and scheduled ZFS snapshots containing pre-cutover push gateway logs age out automatically on their normal rotation schedules; manually held or named snapshots on backup storage remain until manually deleted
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
