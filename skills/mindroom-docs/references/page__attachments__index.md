# Attachments

This page covers how agents and teams receive files, images, and videos sent in Matrix rooms, how attachment IDs work, how long attachments are kept, and how to use the `attachments` tool to view, save, and register files.
Attachment handling works automatically for agents and teams in direct messages and threads; no configuration is needed.
Image-specific behavior is on [Image Messages](https://docs.mindroom.chat/images/), and audio messages are transcribed as described on [Voice Messages](https://docs.mindroom.chat/voice/).

## Sending Files to an Agent

Send a file, image, or video in a Matrix room and mention the agent or team in the caption:

- **With caption**: `@assistant Summarize this document` uses the caption as the prompt.
- **Without caption**: the responder receives `[Attached file]`, `[Attached image]`, or `[Attached video]` as the prompt.

A media event's `body` counts as a caption only when the event also has a `filename` field with a different value, following [MSC2530](https://github.com/matrix-org/matrix-spec-proposals/pull/2530), so a body that only repeats the filename is not a caption.

The responder answers only when it would answer a text message there (mention, thread participation, or DM).
Without an `@mention`, routing uses the caption to choose among several eligible agents or teams.
Both unencrypted and end-to-end encrypted media are supported.

The responder's model receives the media directly, so it must support that input type (vision for images, file or video input for documents and videos).
Models without that support can still work with the file through the [`attachments` tool](#the-attachments-tool).
When a provider rejects inline media, MindRoom retries without it and tells the agent the content was not inspected; see [Media Fallback](https://docs.mindroom.chat/images/#media-fallback).
Some provider integrations never send certain media kinds, so MindRoom leaves those out from the start with the same note.
MindRoom tries native media wherever the configured endpoint's protocol can carry it alongside tools; the model may still reject an input.
OpenRouter Responses and compatible Responses endpoints can receive audio and video using their existing media format.
On direct OpenAI Responses with an API key, the model can request metadata, frames or audio from a locally retained video without uploading the original.
This works for Matrix videos, `view_file(path)`, and `attachment(action="get", attachment_id=..., view=True)` when tools are available and the model accepts OpenAI's client video tool.
Originals up to 64 MiB are eligible, subject to the worker limit below.
The decoder accepts the QuickTime/MP4 family (MOV, MP4, M4A, 3GP, 3G2, and MJ2), Matroska/WebM, AVI, and Ogg containers.
If your video uses another container, such as MPEG transport stream, convert it to one of these containers before sending it.
A single read can request up to 512 frame samples, including native 1080p or 4K frames, subject to pixel, processing, and request-size limits.
If a read is too large, the model can try a shorter interval, fewer or smaller frames, or audio alone.
Codex Responses does not use this client tool.
The local decoder is available on Linux with `libseccomp.so.2` (included in the MindRoom container images) and on macOS with no extra installation.
On NixOS, use the repository's `shell.nix` or `run-nix.sh` to make `libseccomp` available to the decoder.
On other platforms or when decoder isolation is unavailable, reads return a diagnostic and the original stays available to save or reopen.
When MindRoom recognizes an OpenAI rejection that says the client video tool is unsupported, it retries without video while preserving other media and ordinary tools.
Chat Completions endpoints such as OpenRouter, llama.cpp, Z.ai, and Kimi can be tried with video, but official OpenAI, Azure OpenAI, and DeepSeek Chat omit it.
Official Groq and Cerebras Chat accept images, but not inline audio, files, or video; Cerebras receives images as inline data rather than remote URLs.
Native Ollama chat can receive images and original WAV or MP3 audio alongside tools, but not inline video or files.
Claude Messages, Claude Code, and Copilot sessions do not receive inline audio or video.
Claude Code takes inline PDF and text documents; Copilot tries inline documents such as PDF and DOCX and falls back when the runtime cannot deliver them natively.
Whether native input succeeds or falls back, the original remains available under the same attachment ID.
Claude models (the `anthropic`, `vertexai_claude`, and `bedrock_claude` providers) and models using the `google` provider read documents only as PDF or text; other file types, such as Office files and archives, reach them as a note naming the file type.

## Files Sent with Text

A message with several files, or with files and text, reaches the room as one event per file with the text last, and the agent answers them as one turn.
After an unmarked file, MindRoom waits `coalescing.debounce_ms` (1 second by default) for another file or the text before replying, and text replies at once.

MindRoom Chat marks each event of such a submission so MindRoom does not have to guess when it is complete:

```json
"io.mindroom.submission": {"id": "<one ID per submission>", "more": true}
```

- `more: true` says the client sends another event of this submission without the person doing anything, so MindRoom waits up to 10 seconds after that event for the next one instead of `debounce_ms`, which covers sync delays between the events.
- The submission's last event carries `more: false`, and MindRoom replies at once, even when that event is a file.
- When the last event never arrives, MindRoom answers what did after those 10 seconds; shutdown never waits for an open submission.
- A text-only message carries no marker.
  MindRoom Chat always writes both fields; MindRoom reads a missing `more` as `false`.
  A marker that is not an object with a non-empty string `id`, or whose `more` is present but not a boolean, is ignored, so other clients, bridges, and older app builds keep the `debounce_ms` behavior.

The wait only holds the sender's own submission, and only while no response to its conversation is already running.

## Attachment IDs

Each received or registered file gets an attachment ID such as `att_abc123`.
Attachments sent with the current message are listed in the prompt with their kind, filename, sender, send time, and event ID:

```
Attachments sent with the current message (use tool calls to inspect or process them by ID):
- att_abc123 (image, "car.jpg", from @user:example.org, sent 2026-06-06 09:00 UTC, event $abc)
```

Only current-message attachments are sent to the model as media.
Earlier attachments appear in the conversation history as annotations, and the agent can open them again by ID with the `attachments` tool:

```text
@user:example.org: check this out
[attachments: att_def456 (image, "house.jpg")]
```

Attachment IDs are scoped to their room and thread, so an ID from one conversation cannot be used in another, except that an authorized [forked thread](https://docs.mindroom.chat/configuration/threads/#forked-threads) (same-room or cross-room) can use attachments carried by its parent prefix up to the fork point, while each attachment stays registered under its original room and thread.
Within a conversation, an authorized response can open files uploaded by any participant.
When a message's file is replaced by an edit, later turns use the new file under a new attachment ID.

## The `attachments` Tool

The optional `attachments` tool lets an agent list, view, save, and register files in the current conversation, including with models that cannot take file input directly.
Add it to the agent's tools; it has no configuration fields, and enabling [`matrix_message`](https://docs.mindroom.chat/tools/matrix-message/) also enables it:

```yaml
agents:
  assistant:
    tools:
      - attachments
```

| Function | What it does |
|----------|--------------|
| `attachment(action="list", attachment_id=None)` | List the attachment IDs available in the current context with their metadata, plus any `missing_attachment_ids`; pass `attachment_id` to filter to one |
| `attachment(action="get", attachment_id=..., mindroom_output_path=None, view=False)` | Return metadata, save the file into the workspace, or show its content to the model |
| `attachment(action="register", path=...)` | Turn a local file into a new attachment ID for this conversation |
| `attachment(action="inline_image", ...)` (`attachment_id=...` or `path=...`, `alt=None`) | Upload an image (by context `attachment_id` or local `path`) and return Markdown to embed it in a reply |
| `view_file(path)` | Show an image or video from the workspace to the model |

```python
attachment(action="list")
attachment(action="get", attachment_id="att_abc123")
attachment(action="get", attachment_id="att_abc123", view=True)
attachment(action="get", attachment_id="att_abc123", mindroom_output_path="incoming/plan.pdf")
view_file(path="plots/result.png")
attachment(action="register", path="exports/report.csv")
attachment(action="inline_image", path="plots/result.png", alt="Result")
matrix_message(action="send", message="Here is the report.", attachments=["att_abc123", "exports/report.csv"])
```

Attachment arguments must be `att_*` IDs available in the current conversation or registered earlier in the same tool run.
Metadata includes the kind, filename, MIME type, size, room ID, thread ID, sender, timestamps, and an `available` flag that reports whether the file still exists.
It also includes the runtime-local path, except for agents whose workspace tools run on a worker, where that path does not exist; their metadata has a `usage` note saying to save the file with `mindroom_output_path` instead.
To post files into Matrix, pass attachment IDs or file paths to `matrix_message`; see [`matrix_message` attachments](https://docs.mindroom.chat/tools/matrix-message/#attachments).

### Viewing Content

`attachment(action="get", attachment_id=..., view=True)` makes an attachment available to the model: up to 64 MiB for original videos and 20 MiB for images, audio, and documents (including PDF and plain text).
The model and its provider must support that media type and may have stricter limits.
`view=True` cannot be combined with `mindroom_output_path`.
If the model cannot take the media, the agent is told so and can save the file and use other extraction or transcription tools instead.

`view_file` opens an image or video for the calling model.
To view a retained attachment, use `attachment(action="get", attachment_id=..., view=True)`.
Use `read_file` for ordinary text and code.
Video views retain up to 64 MiB of original bytes and require a provider that can inspect video.
A worker can return up to 10 MiB per media item.
Video views share a 128 MiB limit for inline snapshots retained by a run, including across tool batches and approval pauses.
If a view would exceed that limit, try a smaller clip or open it in a new turn.
Completed turns keep the tool receipt and any retained attachment ID, not the inline copy of a viewed video; to inspect it again, reopen the attachment or file.
Retained attachments still use disk space, and a turn waiting for approval can also store a separate copy of the video to resume from.
Workspace paths resolve inside the agent's worker when it has one, otherwise inside its workspace, or in a [headless run](https://docs.mindroom.chat/headless/#files) with a `workdir`, inside that directory.
Turns without a Matrix room, in [headless runs](https://docs.mindroom.chat/headless/) and through the [OpenAI-compatible API](https://docs.mindroom.chat/openai-api/), offer `view_file` alone of the `attachments` functions.
It accepts PNG, JPEG, GIF, and WebP images up to 20 MiB and 40 million pixels.
Images larger than 2048 pixels on the longest edge or 5 MiB are scaled down, animated images show only the first frame, and the result metadata reports these changes.
Image viewing through `attachment(action="get", attachment_id=..., view=True)` follows the same limits.
Viewing does not post anything to Matrix; to share the image, pass the returned attachment ID to `matrix_message`.
That ID works within the same tool run; in later turns, view the original path again.
When conversation history exceeds 8 viewed images or 10 MiB of viewed images, MindRoom drops the oldest in a batch to keep at most 4 images and 5 MiB, and adds a notice where each image was omitted.

### Saving Files to the Workspace

`attachment(action="get", attachment_id=..., mindroom_output_path="incoming/file.ext")` saves the file into the agent workspace and returns a receipt with the path, byte count, and SHA-256.
Save attachments this way before processing them with `filesystem` or `shell` on a worker, because attachment storage is not visible inside the worker.
The path must be a workspace-relative file path; it cannot be absolute, contain `..`, start with `~`, or contain `$` or `%`.
Saves into a worker are limited by [`MINDROOM_ATTACHMENT_INLINE_SAVE_MAX_BYTES`](https://docs.mindroom.chat/deployment/sandbox-proxy/#environment-variable-reference), which defaults to 64 MiB so that every attachment MindRoom accepts can be saved.
See [Sandbox Proxy](https://docs.mindroom.chat/deployment/sandbox-proxy/) for how the workspace appears as `$MINDROOM_AGENT_WORKSPACE` and `~` inside worker tools.

### Inline Images

`attachment(action="inline_image", attachment_id=...|path=..., alt=None)` accepts either a context attachment ID (`attachment_id`) or a local file path (`path`),
using the same path rules as registering attachments. It uploads the image to Matrix and returns
`attachment_id`, `mxc_uri`, and `markdown`, for example `![cat.png](mxc://homeserver/media-id)`.
Paste the returned `markdown` into the reply or `matrix_message` text where the image should appear.
The alt text defaults to the filename.

Only images with an `image/*` MIME type and a recognized image byte signature are accepted,
up to the existing 20 MiB media read limit. Uploads use the MIME type detected from the bytes.
In encrypted rooms, MindRoom encrypts the upload (or reuses turn-scoped encrypted image media)
and attaches decryption keys under `io.mindroom.inline_media` for each embedded image.
When `attachment(action="inline_image", ...)` refuses, send the image through `matrix_message(action="send", attachments=[...])` instead.

### Registering Local Files

`attachment(action="register", path=...)` copies a local file into attachment storage and returns a new attachment ID for the current room and thread, usable by later calls in the same run.
Later changes to the source file do not change the attachment.
Registered files are limited to 64 MiB.
Paths, including the targets of symbolic links, follow the agent's [`file_access`](https://docs.mindroom.chat/architecture/security-posture/#file-access) setting:

- With the default `workspace`, paths resolve from the agent workspace and must stay inside it, so pass workspace-relative paths such as `incoming/file.txt`.
  Leading `~` is treated literally inside the workspace rather than expanding to the host home directory.
- With `unrestricted`, any file the MindRoom process can read is accepted, including absolute paths and leading `~` home paths.

## Retention

Attachment bytes are stored under `incoming_media/` and metadata under `attachments/` in the storage directory (`mindroom_data/` by default).
MindRoom prunes attachments older than 30 days; deletion is not immediate at the 30-day mark.
Pruning never deletes workspace files, the source files of registered attachments, or copies on the Matrix homeserver.

## Limits

- **Incoming media size**: received files must be at most 64 MiB (67,108,864 bytes), including after decryption; send a smaller file if one is rejected.
  Homeservers and model providers may set lower limits.
- **Auto-inlined files per turn**: incoming text files are included inline automatically up to 50 KiB (51,200 bytes) per turn (matching the inline tool-output threshold), and all incoming files (text, PDFs, and other documents) share a cap of half the remaining context headroom when a context or replay window applies; PDFs are sized by page count rather than byte size.
  Larger files are omitted from the inline prompt with a note telling the agent to save or inspect them with `attachment(action="get", ...)` instead.
- **Earlier media per turn**: a turn fetches at most 10 earlier files, images, or videos that are not stored yet, newest first, and leaves the rest for later turns.
  An earlier file that fails to download is not tried again for an hour.
