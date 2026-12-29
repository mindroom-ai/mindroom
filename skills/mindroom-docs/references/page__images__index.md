# Image Messages

This page covers how agents and teams see images sent in Matrix rooms, which image formats they receive, and what happens when a model cannot accept an image.
Images follow the same rules as other attachments for captions, routing, encryption, size limits, attachment IDs, and retention; see [Attachments](https://docs.mindroom.chat/attachments/).

## Sending Images

Send an image in a room and mention the agent or team in the caption, for example `@assistant What does this diagram show?`.
No configuration is needed; the image is passed to the responder's model as vision input, so that model must support vision (for example Claude or GPT-6.3 Astra).
A model without vision answers through the [media fallback](#media-fallback).

Captions from bridges trigger a response when they mention the agent through Matrix mention metadata, an HTML mention pill, or plain `@name` text.

## Image Formats

MindRoom recognizes PNG, JPEG, GIF, WebP, BMP, and TIFF images from their content and sends the recognized type to the model, logging a warning when the client declared a different MIME type.
Other image formats are sent with the client's declared MIME type, and the provider may reject them.

## Media Fallback

When a provider rejects inline media (images, audio, video, or documents), MindRoom retries without the attachments or media kinds it can identify as rejected, keeping the rest.
It narrows the request again if the provider identifies another rejection, and leaves out all remaining inline media only when it cannot tell what to remove.
The retry adds `[Inline media unavailable for this model]` to the message that carried the media, so the agent can still open the originals through the [`attachments` tool](https://docs.mindroom.chat/attachments/#the-attachments-tool) or explain the limitation.
When a retry keeps other inline media, the note identifies individually rejected attachments by file name and stored attachment ID when available.
When a retry leaves out all inline media, the note may be generic.
If the provider says the model does not support a kind of input at all, later requests on the same fixed model route leave out that kind until MindRoom restarts.
Rejections of a specific attachment, format, or combination do not teach a media-kind limit.
Routes with explicit upstream selection do not remember route-wide limits, including OpenAI-compatible and Ollama connections with routing headers or query parameters.
The same note replaces only that attachment when an attachment file no longer exists or cannot be read, or when MindRoom cannot download media a tool returned as a URL, including media larger than 20 MiB.
Once a reply has produced text, tool calls, or reasoning, a later provider error is reported instead of retried without media, and provider safeguard refusals and the billing refusals listed under [Retries](https://docs.mindroom.chat/configuration/models/#retries) are never retried without media.
