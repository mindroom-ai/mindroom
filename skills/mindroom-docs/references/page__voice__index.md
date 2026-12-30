# Voice Messages

This page covers Matrix voice messages sent to agents and teams: speech-to-text (STT) setup, transcript cleanup, what appears in the room, and what happens without STT.
For live spoken conversations in Matrix calls, see [Voice Calls](https://docs.mindroom.chat/voice-calls/).

<video controls playsinline preload="metadata" aria-label="A voice message is transcribed and becomes a scheduled reminder" style="width: 100%" poster="https://github.com/user-attachments/assets/97f79ac0-a8b4-457a-b492-a9c83aeee183">
  <source src="https://github.com/user-attachments/assets/ccb003fd-520c-45ea-aa00-eef8db948fc1" type="video/mp4">
</video>

With voice enabled, MindRoom transcribes each voice message, cleans up the transcript, and handles it like a text message prefixed with `🎤`.
The responder also receives the original audio as an attachment.
Without STT, voice messages still reach responders as raw audio; see [Voice Fallback](#voice-fallback-no-stt-available).

## Setup

Configure voice in `config.yaml` or in the dashboard's Voice tab.

### OpenAI transcription

```yaml
voice:
  enabled: true
  stt:
    provider: openai
    model: gpt-transcribe
  intelligence:
    model: default  # Model used for mention normalization and light ASR cleanup
```

Cloud OpenAI transcription uses the `openai` credential service by default, which resolves a stored OpenAI credential or `OPENAI_API_KEY`.
Set `voice.stt.api_key` or a different `voice.stt.credentials_service` to use another key.

### Self-hosted Whisper

Any service that implements the OpenAI-compatible `/v1/audio/transcriptions` endpoint works, such as [faster-whisper-server](https://github.com/fedirz/faster-whisper-server):

```yaml
voice:
  enabled: true
  stt:
    provider: openai_compatible
    model: whisper-1
    host: http://localhost:8080
    api_key: your-custom-api-key  # Optional
```

`host` may be the service root or its `/v1` base URL.
Without `api_key` or `credentials_service`, MindRoom sends a non-secret placeholder key, so keyless local servers work and your OpenAI key is never sent to them.

## Configuration Reference

| Field | Default | Description |
|-------|---------|-------------|
| `voice.enabled` | `false` | Transcribe voice messages; when `false`, voice messages use the [raw-audio fallback](#voice-fallback-no-stt-available). |
| `voice.dictation` | `null` (follows `voice.enabled`) | Enable streaming composer dictation via `voice.stt`; set `true` or `false` to override `voice.enabled`. |
| `voice.visible_router_echo` | `true` | Post the transcript of a voice message before the reply ("Voice Transcript" in the dashboard); see [Voice Message Processing](#voice-message-processing). |
| `voice.stt.provider` | `openai` | `openai` or `openai_compatible`. |
| `voice.stt.model` | `gpt-transcribe` | STT model name. |
| `voice.stt.tags` | `[]` | List of [AI policy tags](https://docs.mindroom.chat/ai-policy/#tagging-destinations) for this speech service. |
| `voice.stt.host` | none | Service root or `/v1` base URL; must be an HTTP(S) URL. Required for `openai_compatible`. |
| `voice.stt.api_key` | none | Inline API key. |
| `voice.stt.credentials_service` | `openai` for `provider: openai`, otherwise none | Named credential service holding the API key. |
| `voice.stt.extra_kwargs` | `{}` | Extra form fields sent with each transcription request, such as `language`; must not set `api_key`, `base_url`, `client`, or `model`. |
| `voice.intelligence.model` | `default` | Name of a `models` entry used for transcript cleanup. |

`provider: openai` requires `api_key` or `credentials_service`, and `provider: openai_compatible` requires `host`.

Each transcription request has a 60-second limit and is not retried.
On timeout or service error, the message uses the raw-audio fallback.

## Voice Message Processing

What appears in the room depends on whether the responder is already clear.
Voice messages follow the same mention, thread, and access rules as text from the original sender.

**Transcript.**
With `voice.visible_router_echo: true`, one agent or team that answers a voice message posts its transcript just before its reply, except in a contact room, where no transcript is posted.
No transcript appears for a voice message nobody answers, or for one that could not be transcribed.

**Responder already clear.**
If only one agent or team can respond, the transcript or caption mentions one, or thread context picks one, that responder answers the voice message directly.

**Routing must choose.**
If several agents or teams can respond and none is targeted, [routing](https://docs.mindroom.chat/configuration/router/#how-routing-works) chooses from the transcript as it does for text, and no handoff message appears in the room.
The chosen responder answers the voice message and still receives the original audio attachment.

**Sender is not routed.**
When `router.access` leaves out the sender, agents and teams handle the voice message directly with the same rules as text.
If several responders remain and none is targeted, nobody answers until the user mentions an agent or team.

## Transcript Normalization

The `voice.intelligence.model` cleans up each raw transcript before dispatch:

- Spoken agent or team names become `@agent` or `@team` mentions, using display names such as "HomeAssistant" to produce `@home`.
- Mentions of agents or teams not available to the sender in the room lose their `@`, so they do not trigger a response.
- Spoken text is never rewritten into `!command` syntax.
- Light speech-recognition errors are corrected.

If cleanup fails, times out, or is blocked by [AI policy or the room's responder trust zones](https://docs.mindroom.chat/ai-policy/#agent-trust-zones-allow_ai_tags), MindRoom uses the raw transcript.
Choose a faster or stronger model in `voice.intelligence.model` to trade cleanup speed against accuracy.

## Voice Fallback (No STT Available)

When voice is disabled, STT is unavailable, or transcription fails, the voice message is dispatched as `🎤 [Attached voice message]`, or as `🎤` followed by the message caption when it has one.
The audio is registered as an attachment, so responders with audio-capable models receive it directly and tool-using responders can fetch it with the `attachments` tool.
Attachment IDs follow the context-scoping rules in [File & Video Attachments](https://docs.mindroom.chat/attachments/).
If the audio cannot be downloaded from Matrix, the fallback text is dispatched without an attachment.
When voice is enabled but [AI policy or the room's responder trust zones](https://docs.mindroom.chat/ai-policy/#agent-trust-zones-allow_ai_tags) block `voice.stt` for the sender, MindRoom does not download the audio or use the raw-audio fallback.
It posts a Matrix notice where it can reply.

Without a transcript, routing has little text to work with, so use explicit `@mentions` or reply in an existing thread in rooms with several responders.

## Streaming Composer Dictation

Clients with a Matrix client session can dictate directly into the message composer using the server's `voice.stt` backend.
Server dictation is enabled when `voice.dictation` is `true`, or when it is unset and `voice.enabled` is `true`.
Unlike inbound voice messages, server dictation uses only the [instance-wide AI policy](https://docs.mindroom.chat/ai-policy/#instance-policy-ai_policy), not the room's responder trust zones.

On supported iOS 26 or later devices, MindRoom Chat can transcribe on the device when there is no eligible server route or when server dictation is unconfigured or disabled.
The server's AI policy governs server transcription, not on-device dictation.
A temporary server or network failure does not by itself trigger on-device dictation.

- `GET /api/dictation/v1/status` (optional `?room_id=...`): returns `{"enabled": true, "maxSegmentSeconds": 30, "maxSegmentBytes": 1000000}` for authorized users when STT is available.
  If AI policy blocks `voice.stt`, it returns the same limits with `"enabled": false`.
  It returns `404` when dictation is off, or when policy permits `voice.stt` but STT credentials are unavailable.
- `POST /api/dictation/v1/transcribe` (optional `?room_id=...`): accepts `multipart/form-data` with `audio` (16 kHz mono 16-bit PCM WAV, up to 30 seconds and 1,000,000 bytes) and optional `prompt` and `language`, returning `{"text": "...", "seconds": ...}`.
  If AI policy blocks `voice.stt`, it returns `403` without reading the request body.

MindRoom itself keeps dictation audio strictly in memory and never writes audio or transcripts to disk or logs (if you run behind a reverse proxy such as nginx and require zero proxy-side buffering, disable request buffering, e.g. `proxy_request_buffering off;`).
Provider token usage is recorded under `voice_dictation` in [usage](https://docs.mindroom.chat/usage/#token-usage).

## Limitations and Tips

- Server transcription supports only OpenAI-compatible STT APIs.
- Audio quality and background noise affect transcription accuracy.
- Say the agent or team name first, for example "Hey assistant, what's the weather?"

## Text-to-Speech

Agents can also send spoken replies, which is separate from voice message transcription.
The `matrix_voice_message` tool sends a playable Matrix voice note to the current room or thread; see [Matrix & Attachments tools](https://docs.mindroom.chat/tools/matrix-and-attachments/).
The `openai`, `eleven_labs`, `cartesia`, and `groq` tools generate speech audio; see [AI & Generation tools](https://docs.mindroom.chat/tools/ai-and-generation/).
