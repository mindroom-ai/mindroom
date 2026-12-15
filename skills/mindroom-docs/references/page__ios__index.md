# iOS App

MindRoom AI is the MindRoom Chat client for iPhone, iPad, and Apple silicon Macs, available on the App Store.
It requires iOS or iPadOS 16.4 or later, or macOS 13.3 or later on a Mac with an M1 chip or newer.

<p>
  <a class="md-button md-button--primary" href="https://apps.apple.com/us/app/mindroom-ai/id6760272172">Download on the App Store</a>
</p>

## Sign In

The app is a Matrix client, so sign in with the Matrix homeserver and account you normally use.
For hosted MindRoom, the homeserver is `https://mindroom.chat`.

To pair a local MindRoom runtime with that account, follow [Getting Started](https://docs.mindroom.chat/getting-started/#2-approve-pairing); on a computer, approve the pairing at `https://chat.mindroom.chat`.

## Homeservers Behind Cloudflare Access

When adding a homeserver, the native iOS app does not discover its [Cloudflare Access](https://developers.cloudflare.com/cloudflare-one/access-controls/) policy or offer initial Access sign-in.
If the app already has a saved policy, it can still prompt you to renew Access when you sign out.
If Access protects the homeserver's Matrix endpoints, use MindRoom Chat in a browser instead; see [Cloudflare Access & Tunnel](https://docs.mindroom.chat/deployment/cloudflare-access/) for the web setup.

If the app already has a saved Access policy for the homeserver, it uses that policy to suppress new push registrations or request `event_id_only`, which omits message content.
Putting a homeserver behind Access does not by itself change how notifications are registered or update existing registrations.
Before moving a homeserver behind Access, have the homeserver operator remove existing `full` registrations with the public push gateway for iOS (`chat.mindroom.app`) and Android (`com.mindroom_ai.app`), because they can send unencrypted event content.
Removing those registrations does not prevent a client without a saved Access policy from registering in `full` again.
For app builds you control, configure `event_id_only` or disable push explicitly.
See the [Privacy Policy](https://docs.mindroom.chat/privacy/#push-notifications) for what the gateway receives and retains.

## Reporting Issues

Report problems through the [support page](https://docs.mindroom.chat/support/#what-to-include-in-a-support-request), which lists the device, app, and homeserver details to include.
