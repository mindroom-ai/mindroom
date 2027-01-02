# Voice Calls

MindRoom agents can join Element Call voice calls (MatrixRTC, also used by Element X and recent Cinny releases) in their rooms and talk with the caller in real time.
Compatible clients can also call an agent directly over WebSocket from a Matrix room or thread.
Use this page to set up calls, choose a voice backend, and find out why an agent did or did not join a call.
MindRoom can also transcribe calls between people; see [Call transcripts](#call-transcripts).
Voice messages (recorded audio clips) are covered on [Voice Messages](https://docs.mindroom.chat/voice/).

Each calls-enabled agent uses one of three backends:

| Backend | What it does |
|---------|--------------|
| `realtime` | OpenAI realtime speech-to-speech runs the conversation with the agent's prompt and tools. |
| `live` | OpenAI Live handles speech and delegates substantive requests to the normal MindRoom agent. |
| `cascaded` | Separate speech-to-text and text-to-speech services wrap the agent's normal MindRoom response, so any model provider works, including fully local setups. |

## Setup

1. MindRoom installs the `matrix_calls` extra automatically when a calls-enabled agent starts, including after a config reload, unless `MINDROOM_NO_AUTO_INSTALL_TOOLS=1` is set.
   If auto-install is disabled or fails, install it yourself with `pip install "mindroom[matrix_calls]"` or `uv sync --extra matrix_calls`.
   An agent with native video enabled requires both `matrix_calls` and `matrix_live_video` at startup; see [Native viewing with GPT-Live 1.2](#native-viewing-with-gpt-live-12) for manual installation.
   If either required extra is unavailable, that agent cannot take calls, including direct WebSocket calls.
2. Define call profiles, set their speech credentials, and assign one profile to each calls-enabled agent.
3. For MatrixRTC calls only, set up the MatrixRTC backend; see [Server requirements](#server-requirements).
   Direct WebSocket calls use the same call profiles and speech dependencies but do not need a LiveKit SFU, a MatrixRTC authorization service, or `calls.livekit_service_url`.

```yaml
calls:
  enabled: true
  profiles:
    openai-realtime:
      backend: realtime
      model: gpt-realtime-2.1
      credentials_service: openai-voice
      voice: marin
  agents:
    assistant: openai-realtime
  # livekit_service_url: https://rtc.example.org
```

Calls can also be configured in the dashboard's [Voice tab](https://docs.mindroom.chat/dashboard/#voice).
A calls-enabled agent shows `📞 Voice calls` in its Matrix presence status when the extra is installed and its profile's credentials resolve, so clients can offer the call action only where it will be answered.

## Calls configuration

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `calls.enabled` | bool | `false` | Lets agents join voice calls. |
| `calls.profiles` | map of name to profile | `{}` | Reusable, complete voice pipelines; each has a `backend` and the fields below. |
| `calls.agents` | map of agent name to profile name | `{}` | Each calls-enabled agent uses exactly one profile. A [`personal_agents`](https://docs.mindroom.chat/personal-agents/#voice-calls) template key gives every user's agent from that template the profile. |
| `calls.livekit_service_url` | string | discovered | MatrixRTC authorization service URL to use instead of discovering it from the agent homeserver's `.well-known/matrix/client`. |

`enabled` and `livekit_service_url` are global and cannot be set per agent.
Profiles have no inherited defaults and credentials never fall back to another key, so a missing credential service leaves calls unavailable rather than using a different OpenAI key.
Set a dedicated credential service when voice and chat use different OpenAI credentials.

Configuration loading fails with one of these errors when references are wrong:

- `calls.agents references unknown profile(s): ...`
- `calls.agents references unknown agent(s): ...`
- `calls.profiles references unknown cascaded model(s): ...` or `calls.profiles references unknown Live agent model(s): ...`, when a profile's model alias is not in the top-level `models` mapping.

### Realtime profile fields

| Field | Required | Description |
|-------|----------|-------------|
| `backend` | yes | `realtime` |
| `tags` | no | List of [AI policy tags](https://docs.mindroom.chat/ai-policy/#tagging-destinations) for the speech transport; defaults to `[]`. |
| `model` | yes | OpenAI realtime speech-to-speech model ID. |
| `credentials_service` | yes | Named credential service holding the OpenAI API key. |
| `voice` | yes | Realtime voice preset. |
| `speed` | no | Initial speaking rate multiplier (`0.25` to `1.5`; default `1.0`). |

### Live profile fields

| Field | Required | Description |
|-------|----------|-------------|
| `backend` | yes | `live` |
| `tags` | no | List of [AI policy tags](https://docs.mindroom.chat/ai-policy/#tagging-destinations) for the speech transport; defaults to `[]`. |
| `model` | yes | OpenAI Live speech model ID, independent of `agent_model`. |
| `native_video` | no | Boolean, default `false`; set to `true` only with the exact model `gpt-live-1.2` for [native viewing](#native-viewing-with-gpt-live-12) on MatrixRTC, not for direct WebSocket calls, which stay voice-only. |
| `credentials_service` | yes | Named credential service holding the OpenAI API key; Live needs no separate STT or TTS credentials. |
| `voice` | yes | Live voice preset name, or a custom prompt-to-voice reference (`{id: "voice_..."}`). |
| `speed` | no | Initial speaking rate multiplier (`0.25` to `1.5`; default `1.0`), applied as a standing pacing instruction. |
| `agent_model` | no | Name of a top-level `models` entry used for delegated agent turns; omitted keeps normal room and agent model resolution. |

### Cascaded profile fields

| Field | Required | Description |
|-------|----------|-------------|
| `backend` | yes | `cascaded` |
| `model` | no | Name of a top-level `models` entry for call turns; it takes precedence over room and agent models, and omitting it keeps normal model resolution. |
| `stt` | yes | Speech-to-text service. |
| `tts` | yes | Text-to-speech service. |
| `speed` | no | Initial speaking rate multiplier (`0.25` to `4.0`, or `0.25` to `1.5` for `gpt-realtime` TTS; default `1.0`); do not also set `tts.extra_kwargs.speed`. |

Each speech service (`stt` and `tts`) has these fields:

| Field | Default | Description |
|-------|---------|-------------|
| `provider` | `openai` | `openai` or `openai_compatible`. |
| `model` | required | Speech model name. |
| `tags` | `[]` | List of [AI policy tags](https://docs.mindroom.chat/ai-policy/#tagging-destinations) for this speech service. |
| `credentials_service` | none | Named credential service holding the API key. |
| `api_key` | none | Inline API key. |
| `host` | none | Service root or its `/v1` base URL; must be an HTTP(S) URL. |
| `extra_kwargs` | `{}` | Provider options such as `language` for STT or `voice` for TTS; must not set `api_key`, `base_url`, `client`, or `model`. |

`openai` services require `credentials_service` or `api_key`.
`openai_compatible` services require `host` and may omit credentials, in which case MindRoom sends a non-secret placeholder key.
STT services must expose `/v1/audio/transcriptions` and TTS services `/v1/audio/speech`, except `gpt-realtime` TTS models, which speak through the OpenAI Realtime API and take only `voice` and `speed` in `extra_kwargs`.
The two legs may use the same credential service or different ones.

### Speaking rate

Every call profile accepts an optional `speed` multiplier for the call's starting speaking rate.
During a call, the agent also gets a call-only `set_speaking_rate` tool so the caller can ask it to speak faster, slower, or return to normal speed (`1.0`) without restarting the call.
`realtime` and `cascaded` calls apply the new rate directly to the speech model for subsequent turns or segments (`0.25` to `1.5` on `realtime` and `gpt-realtime` TTS, or `0.25` to `4.0` on `/v1/audio/speech` TTS).
`live` calls have no numeric speed parameter in OpenAI's Live API, so MindRoom translates `speed` (`0.25` to `1.5`) into a standing pacing instruction at startup, updates it mid-call via `session.instructions.append`, and re-applies mid-call adjustments after reconnects.
On `live` profiles, `voice` can also be a custom voice object (`voice: {id: "voice_..."}`) instead of a built-in voice preset name.

## Choosing a backend

### Realtime

The realtime model runs the whole conversation itself, using the agent's rendered prompt and its tools.
See the example in [Setup](#setup).

### Live with agent delegation

Live answers from the agent's full rendered system prompt, including its context files and caller-specific workspace, and delegates requests that need tools, research, more memory, or actions to the normal MindRoom agent, then relays the result conversationally.
If the agent's prompt plus voice guidance exceeds about 16,000 tokens (a local estimate, not a provider limit), Live instead delegates substantive requests, including questions about identity and preferences, to the normal agent.
Direct questions about a live view are an exception on native-video profiles: the speech model still answers them without delegating.
Delegated turns keep their history while the call lasts, and each new call starts a fresh delegate session.
For MatrixRTC calls, Live runs audio in a separate Python process, so a busy MindRoom process does not interrupt the call's audio; expect one extra process per active call, plus one idle process (about 130 MB) that MindRoom starts ahead of the next call so pickup stays fast.

This example uses GPT-Live for speech and the `default` model for delegated turns, with a voice credential independent of the agent's model provider:

```yaml
models:
  default:
    provider: anthropic
    id: claude-opus-5-6

agents:
  assistant:
    display_name: Assistant
    model: default

calls:
  enabled: true
  profiles:
    openai-live:
      backend: live
      model: gpt-live-1.1
      credentials_service: openai-live
      voice: marin
      agent_model: default
  agents:
    assistant: openai-live
```



### Sharing a screen or camera with the agent

Share only in a private, invite-only MatrixRTC call with the agent.
Sharing uses the call room's existing encryption mode.
In a call without end-to-end encryption the media server can read or alter audio and shared video, so share only if you trust it.
[Live desktop actions](https://docs.mindroom.chat/tools/desktop/#live-window-assistance-in-a-private-call) require separate consent and stay end-to-end encrypted even when call media is not.
Stop sharing to keep talking without sending more frames.
Sharing does not grant desktop control, and the agent does not receive screen audio.
The `realtime` and `cascaded` profiles decline the share without interrupting voice.
A generic screen or camera track is not enough in either sharing mode.
On any profile, once the agent verifies your request to share, the call cannot use ordinary paired desktop or browser commands, even if sharing fails, you stop, or the call reconnects.
Only the caller and agent may be joined to the call room, with one device each in the call.
A change of participants or encryption mode, failed encryption, a muted or stalled video source, or a disconnect ends the share.
If the view stalls, start sharing again once the connection is stable.
Joining from a second device can disable sharing for the rest of the call, even after that device leaves.
To resume sharing in that case, leave the private call on all devices and rejoin on just one.

Once MindRoom admits a still for a delegated answer or the first frame for native viewing, only the sharing device can continue that voice conversation, even after Stop or a reconnect.
If only the second device remains, the agent leaves rather than continuing there.
End the call and start a new one to switch devices.

#### Stills for delegated questions

Stills are screen-only: on a supported MindRoom Chat Mac client, choose still sharing in the screen picker and select a source.
Use a `live` profile with a vision-capable GPT-5 or newer delegate on the official OpenAI Responses or Codex endpoint, not a custom endpoint or text-only model.
For example, point the profile's `agent_model` at an OpenAI model with `api: responses` and `id: gpt-5.4`, rather than the Anthropic model in the example above.
Requests that prewarm a cache, explicitly extend retention or disable generation cannot carry a still.
Wait for the agent to confirm that it received a frame, then ask a question aloud; this confirmation does not mean a reply used that frame.
The speech model does not watch a live feed, and silence alone does not send an image to a model.
For a delegated request, MindRoom can send one recent still to the selected agent model when it can attribute speech to the sharing device.
It skips missing or stale frames, model fallbacks, retries, and turns that need a saved provider compaction checkpoint.
MindRoom does not save the images in chat, call transcripts, agent history, or request logs.
The request uses `store: false`, but the provider's own data controls and prompt caching still apply.
The agent's normal text and tool records can contain information it read on screen, and the speech service receives the delegated answer.
Do not share information you would not send to these services.

#### Native viewing with GPT-Live 1.2

When native video is enabled, MindRoom installs the `matrix_live_video` extra alongside `matrix_calls` at agent startup unless auto-install is disabled.
For a manual install, use `pip install "mindroom[matrix_calls,matrix_live_video]"` or `uv sync --extra matrix_calls --extra matrix_live_video`.
Use a profile with native video enabled, then explicitly choose what to share with OpenAI:

- **Screen:** On a supported MindRoom Chat Mac client, choose OpenAI live viewing in the screen picker and select a window or a whole display.
  Sharing a whole display can expose newly visible content, including other windows and the menu bar.
- **Camera:** On a client that supports in-call camera sharing with agents, choose Camera and confirm sharing with OpenAI.

Only one source can be shared at a time.
Ask questions about the live view naturally.
Ask for ordinary delegated work, such as research, memory, or a speaking-rate change, in your own words, including after Stop.
If an ordinary request goes unanswered, check whether it took effect before asking again.
Before you request sharing, ordinary spoken requests can also use the agent's usual paired Desktop and browser tools if configured and permitted.
Paired control is available only for an eligible shared window and requires a [separate spoken request](#spoken-requests-for-paired-window-actions).
GPT-Live receives live video of the selected source even during silence, so it can follow changes and comment without another spoken prompt.
The active sharing indicator waits until the agent admits the first fresh frame, not until the model sees or understands it.
If native sharing cannot be confirmed, sharing stops without switching to stills.
Neither the live view nor the model's commentary authorizes delegated work; ask for it explicitly aloud.
Native viewing does not attach screen stills to delegated requests.

Stop ends the live view but cannot recall frames already sent.
While the same authorized speech session lasts, GPT-Live can still use what it saw before Stop or a protected-window interruption as historical context, not as a current view.
A new share requires a fresh approval for the selected source.
MindRoom does not save the video or replay it to a replacement session.
The session requests `store: false`, which does not guarantee that the provider retains nothing.

#### Spoken requests for paired window actions

Native viewing itself does not require an image-capable delegate, but paired window actions require a delegate that meets the [image eligibility requirements for stills](#stills-for-delegated-questions).
For a MatrixRTC profile with native video enabled, use the following English wording for a paired action even if you explicitly choose still sharing.
Start with “MindRoom, ask the agent to”, say exactly one action, and finish with “end request”.
Use `click <target>`, `drag <target>`, `annotate <target>`, or `clear annotations`.
For example, say “MindRoom, ask the agent to click the blue button, end request”.
An ordinary request cannot use the paired window controls, and a yes or a visual instruction cannot authorize them.
An invalid or unavailable paired window action never falls back to ordinary Desktop or paired browser control.
The delegated agent gets the spoken request, not pixels from the video track; the paired helper must supply its own fresh observation before control is possible.

### Cascaded

Each finalized transcript goes through the agent's normal response path, with the same model resolution, system prompt, instructions, knowledge, skills, tools, requester identity, and history.
`tool:*` hooks run on the agent's tool calls, but `message:*`, `system:enrich`, and `turn:*` hooks do not run for call transcripts.
The profile's `model` changes only the LLM; speech services, prompts, history, memory, and tools stay the same.
Turn ends are detected locally, and the caller can interrupt the agent by speaking.

This example uses OpenAI speech services and the faster `call_fast` model for call turns, while text chat uses `default`:

```yaml
models:
  default:
    provider: anthropic
    id: claude-opus-5-6
  call_fast:
    provider: anthropic
    id: claude-haiku-5-5

agents:
  assistant:
    display_name: Assistant
    model: default

calls:
  enabled: true
  profiles:
    fast-cascaded:
      backend: cascaded
      model: call_fast
      stt:
        provider: openai
        model: gpt-transcribe
        credentials_service: openai-voice
        extra_kwargs:
          language: en
      tts:
        provider: openai
        model: gpt-realtime-2.1-mini
        credentials_service: openai-voice
        extra_kwargs:
          voice: ash
  agents:
    assistant: fast-cascaded
```

OpenAI documents [`gpt-transcribe`](https://developers.openai.com/api/docs/models/gpt-transcribe) for transcription and [`gpt-realtime-2.1-mini`](https://developers.openai.com/api/docs/models/gpt-realtime-2.1-mini) for text-to-speech.

### Completely local cascaded setup

This configuration sends STT, LLM, and TTS requests only to localhost services and needs no cloud API key:

```yaml
models:
  default:
    provider: openai
    id: local-chat-model
    extra_kwargs:
      api_key: sk-no-key-required
      base_url: http://127.0.0.1:9292/v1

memory: none

agents:
  assistant:
    display_name: Assistant
    role: Help the caller.
    rooms: [lobby]

calls:
  enabled: true
  profiles:
    local-cascaded:
      backend: cascaded
      stt:
        provider: openai_compatible
        model: whisper-large-v3
        host: http://127.0.0.1:9000
        extra_kwargs:
          language: en
      tts:
        provider: openai_compatible
        model: kokoro
        host: http://127.0.0.1:9001
        extra_kwargs:
          voice: af_heart
  agents:
    assistant: local-cascaded
```

Different agents can use different profiles, for example one agent on `realtime` and another on this local profile.

## When an agent joins a call

An agent auto-joins a direct room call when it is the sole calls-enabled agent for that room — whether through its configured `rooms`, a [personal room](https://docs.mindroom.chat/personal-rooms/) the agent created for its owner, or an ad-hoc room whose invitation the agent accepted under its [`accept_invites`](https://docs.mindroom.chat/configuration/agents/) setting or that [one of its rooms lists](https://docs.mindroom.chat/rooms/#rooms-under-a-room).
Ad-hoc rooms let a Matrix client create a private voice room and invite one agent without adding the room to `config.yaml`.
Multiple calls-enabled agents can share a room; when more than one is configured for the room (or when none is configured there and more than one is present through personal rooms, invites, or listed rooms), none of them auto-joins direct calls in that room.
A sole configured calls-enabled agent wins over personal rooms, invites, and listed rooms.
In shared rooms, MindRoom Chat still lets you pick any voice-capable agent from the room or thread header to call in a private 1:1 call room, and other Matrix clients can call an agent in a 1:1 room with that agent.

The agent stays in a call only while one Matrix user is in it (that user may join from several devices) and only while that user passes the normal room and per-agent reply permissions.
That user is the requester for tools, and requester-private agents use that user's workspace, memory, credentials, history, and knowledge.

Tools that need confirmation, user input, external execution, or [`tool_approval`](https://docs.mindroom.chat/tool-approval/) are unavailable during calls in every backend, because a call has no approval UI.
With `cascaded` and `live`, the agent tells the caller to use text chat for them.
[Deferred tools](https://docs.mindroom.chat/tools/dynamic-tools/) are available from the start of a call in every backend, with no search or loading step.

The agent leaves the call when the caller leaves, the caller loses access to the agent (for example by leaving a `members_of_rooms` grant room), a second Matrix user joins, the voice session ends, or MindRoom shuts down.
It also leaves and logs `call_roster_absent_from_sfu` after a minute in which none of the caller's call devices is connected to the LiveKit SFU, which happens when a client closes without removing its call membership, for example on a page reload.
After that it joins the call again only when the caller rejoins it or MindRoom restarts; after a restart it leaves again a minute later if the caller is still not connected.
A restart also drops it from the call, and so does any configuration change applied while the agent is in a call, except a change limited to the `knowledge_graph` section.

The agent prepares its voice session while it connects to the call's media, and logs `call_join_timing` once it is in the call, with the milliseconds from the start of the join to each step.
If the agent joins but cannot hear or speak, look for a `Voice call error:` notice in the room, which names the failing service and how to fix it.
For a rejected credential, update the credential MindRoom uses, restart MindRoom, then leave and rejoin the call; retrying with the same credential does not help.

## Calling an agent about a thread

In MindRoom Chat, start the call from a thread's header, or from the agent's profile while a thread is open.
When the agent picks up, it receives a snapshot of that conversation, plus the thread title when the thread has one.
The snapshot is the newest part of the thread that fits the call budget (about 6,000 tokens), with a note when older messages were left out.
Each message is cut to 2,000 characters.
Starting a call from a room's main timeline gives the agent the newest unthreaded messages of that room instead.

The snapshot is taken once, when the agent joins; messages sent during the call are not added.
It works with all three call profiles; with `live`, the voice model skips it when the agent's prompt leaves too little room, but the delegated agent always gets it.

The agent gets the snapshot only when you are a member of the room the call came from, the agent's `access` admits you there, and the agent has joined it.
Otherwise, or when reading the conversation takes longer than 5 seconds, the call starts without it.

When you hang up, the agent posts the [transcript](#transcripts-and-memory) back into that conversation: as a reply in the same thread, or as a new room message for a call started from the main timeline.
For a main-timeline call in [thread mode](https://docs.mindroom.chat/configuration/threads/#thread-mode-resolution), MindRoom automatically titles the thread rooted at the transcript message.
The message reads `📞 Voice call · N min` with the spoken transcript collapsed underneath, each turn prefixed with its time in the call as `[m:ss]`, so later replies in the thread know what was said.
The event also carries `io.mindroom.call_transcript`, `{"duration_seconds": <int>, "turns": [{"sender": <Matrix user ID>, "text": <spoken text>, "offset_seconds": <int>}]}`, so clients can show each turn with its speaker's avatar and name.
The call's clock starts once the agent can hear the caller, so `duration_seconds` leaves out the time it took to join.
`offset_seconds` is when the speaker started the turn, as the voice provider reports it, in whole seconds on that clock, rounded down; it is never negative and never exceeds `duration_seconds`.
Turns are listed in the order they were spoken, in the event and in the message text, so `offset_seconds` never decreases from one turn to the next.
`offset_seconds` is optional; clients show no time without it.
The message is posted after the call ends, once the transcript and its memory are saved and replies are admitted, which a config reload holds back, so the event's time minus `duration_seconds` only approximates when the call started; the call started no later than that.
When the message is too large for one event, that key is only in its sidecar, so clients read it from the full content once they load it.
Calls shorter than 10 seconds on that clock, calls in which the caller said nothing, calls that started without a conversation snapshot, and calls cut off by a MindRoom restart post nothing.
The transcript holds only what was said; tool use is left out.
Before posting, the agent checks the caller's access to the origin room again, and posts nothing if the caller lost that access during the call.
If the agent's media connection drops and it rejoins the same call, each part of the call posts its own message.

An agent with the `matrix_message` tool is also told how to start longer work during a call.
It sends a self-contained task to the thread or room the call came from, and names itself or another agent as `recipient`, so the work runs there while you keep talking.
A call without an origin makes it ask you which room to use.

Other Matrix clients ask for a conversation snapshot with the `origin` field of the call room's `io.mindroom.agent_call` state event:

```json
{
  "version": 1,
  "agent_user_id": "@mindroom_assistant:example.org",
  "creator_user_id": "@alice:example.org",
  "ephemeral": false,
  "origin": { "room_id": "!abc:example.org", "thread_id": "$root" }
}
```

`thread_id` is `null` when the call starts from the room's main timeline, and `origin` may be left out entirely.
The agent uses `origin` only when the caller sent the event with an empty state key and `version: 1`, with `creator_user_id` and `agent_user_id` naming the caller and this agent, `thread_id` is the thread's root event, and `room_id` is not the call room.
Write `origin` before each call, because the agent reads it when it joins.

## Transcripts and memory

Calls write a markdown transcript as they go.
MindRoom keeps all speech in the live, saved, and posted transcripts during and after screen or camera sharing, including after a reconnect.
Shared frames and stills are never added to transcripts.
Spoken references to the shared screen or camera appear in the transcript posted to the room or thread where the call started, where anyone who can read that room can see them.
A shared agent with file memory or Mem0 can also recall them later in conversations with other people.
The file, and the copy Mem0 stores, keep the order in which speech arrived, each line stamped with the time it arrived.

| Agent | Transcript location |
|-------|---------------------|
| Shared, file memory | `calls/` in the agent's workspace, readable later by its file tools |
| Shared, other memory | `<storage>/calls/<agent>/` |
| Requester-private, file memory | `calls/` in the requester's workspace |
| Requester-private, other memory | `calls/` in the requester-scoped state directory |

When the call ends, file memory stores a reference to the transcript, Mem0 stores the transcript as recallable context, and `memory: none` keeps only the transcript file.

## Call transcripts

MindRoom transcribes calls between people in rooms where one of its agents is a member, for people who call from MindRoom Chat.
Each person's MindRoom Chat finds stretches of speech in the microphone it already sends to the call and uploads them to MindRoom, which turns them into text, so each line is under the right name and nobody extra joins the call.
Calls with a MindRoom agent are not transcribed this way; the agent posts its own transcript, as described in [Calling an agent about a thread](#calling-an-agent-about-a-thread).
MindRoom Chat still shows a call with an agent live, through the same route as a call between people, also while `calls.transcripts.enabled` is off.

```yaml
calls:
  transcripts:
    enabled: true
    notes_model: default
    languages: [en]
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `calls.transcripts.enabled` | bool | `false` | Transcribes calls between people. |
| `calls.transcripts.notes_model` | string | none | Name of a top-level `models` entry that writes each call's notes; without one, a call gets no notes. |
| `calls.transcripts.languages` | list of language codes | `[]` | Hints for speech-to-text; only the first is sent. |
| `calls.transcripts.ogg_opus_uploads` | bool | `false` | Accept the mono Ogg/Opus upload profile as well as WAV. Enable only after verifying that your configured STT endpoint accepts it. |
| `calls.transcripts.participant_name_hints` | bool | `false` | Send eligible native-call participant display names as vocabulary hints to the speech-to-text provider. |
| `calls.transcripts.nemotron_model_dir` | absolute path | unset | Opt in to [local remote speaker estimates](#local-remote-speaker-estimates) for completed external meetings. |

Speech-to-text uses the voice-message settings under [`voice.stt`](https://docs.mindroom.chat/voice/#configuration-reference), by default OpenAI's `gpt-transcribe` with the `openai` credential, whether or not `voice.enabled` is on.
When name hints are enabled, MindRoom combines them with any operator vocabulary in `voice.stt.extra_kwargs.prompt` using the same voice STT prompt support. Models without prompt support, such as `gpt-4o-transcribe-diarize`, do not receive it.
Changes to these settings apply to the next stretch of speech or call, without a restart.
Turning `calls.transcripts.enabled` off stops all reading and posting in Matrix for calls at once.
While disabled, a call not heard from for a day ends then, and a message still not posted a day after its call's end is dropped along with the call's lines.
Turned back on within that day, calls carry on as usual: a call nobody checked in to for a minute, as nobody can while it is off, ends at its last check-in and posts its message.
Configuration loading fails with `calls.transcripts.notes_model references unknown model: <name>` when the notes model is not in `models`.
MindRoom Chat finds MindRoom as it does for [worker computers](https://docs.mindroom.chat/tools/worker-computer/) and signs in with a client session, so the homeserver must bind OpenID tokens to this deployment (see [Token Binding](https://docs.mindroom.chat/connections-portal/#token-binding)), and Chat's origin must be in `MINDROOM_COMPUTER_ALLOWED_ORIGINS`; otherwise calls go on without transcripts.

What people see in MindRoom Chat:

- A new call gets a `Call started` row in the room, posted by MindRoom, that lists who is in the call and offers Join and Transcript.
- Transcript opens the live transcript: each person's words under their name as they speak, and a gap for a paused or untranscribed stretch.
- Anyone in the call can pause transcription for everyone, and anyone in it can resume it; while paused, nothing anyone says is transcribed, and the transcript shows one gap for each pause.
- Once the call is over, the row changes to `Call ended · N min`.
- About 30 seconds after the end, MindRoom posts a single message in the row's thread, and the row then links to it: the full transcript under the notes (a summary, decisions, action items with their owners, and open questions), or under `Call · N min` when no notes model is set.
- When there are notes, MindRoom titles the row's thread from them, as it does after an agent's reply, unless someone pinned the thread's title or resolved the thread.
- The finished transcript holds only what was said and transcribed: it leaves out the gaps for pauses and the stretches that could not be transcribed.
- The row and the message notify nobody and start no agent reply, and mentions in the notes ping nobody.

The rules:

- Starting or joining a call needs permission to post messages in the room; reading the live call needs room membership.
- A person's app stays in the call as long as it checks in at least once a minute, which it does every 20 seconds, and leaving takes it out right away.
- A check-in from someone already in the call counts even while MindRoom cannot read the room and answers 503, so a MindRoom restart or a homeserver outage ends no call; someone who has left the room is out of the call at their first request once it can be read.
- Leaving on one device takes the person out of the call, and another device of theirs still in the call rejoins at its next check-in.
- Only people whose MindRoom Chat takes part are in the call: people in it from other Matrix apps are neither listed nor transcribed.
- A call ends when nobody is in it, checked when someone joins or leaves and every 15 seconds; after MindRoom starts, apps get a full minute to check in again.
- A call's length runs to the last check-in or leave MindRoom recorded from anyone in it, not to when MindRoom notices it is empty, so a call that ended while MindRoom was down shows as shorter than it really was.
- A pause lasts until someone in the call resumes it or the call ends, and a stretch said during any part of a pause is never transcribed.
- A stretch of speech is a 16-bit PCM mono WAV, or negotiated mono Ogg/Opus, of at most 30 seconds and 1,000,000 bytes, sent by someone in the call; each person sends one stretch at a time, until it is transcribed or, once all of it has arrived, until 25 seconds after its upload began, and at most 240 a minute.
- A stretch that fails to transcribe shows as a `Not transcribed` gap, and the call goes on.
- A stretch said before the call ended is still added when it arrives within 30 seconds of the end, and refused after that, so the posted message and its notes cover everything that was added.
- Notes that fail are tried once more a minute later; after that, the message is posted without notes.
- A message that cannot be posted is tried again every minute for up to a day after the call, with any notes already written until MindRoom restarts; after a restart, new notes may be written, or the message posted without notes.
- A call in which nobody spoke, or speech-to-text heard no words, posts no message; one without words but with a stretch that failed to transcribe posts `Call · N min. Nothing could be transcribed.` without a transcript.

Privacy:

- Each stretch of speech goes to the speech-to-text provider, in encrypted rooms too, the transcript goes to the `notes_model` provider when notes are on, and the notes go to the thread summary model that titles the thread.
- Optional name hints contain only display names of active participants whose joined membership was verified by the upload's authorization read, with the recorder first (at most eight names and 360 characters). MindRoom sends no room title, topic, nonparticipant names, or Matrix IDs as hints. It omits hints when the necessary state is unavailable and for external, ended, or encrypted calls. In a native call in a private assistant room, only the recorder's name can be hinted.
- MindRoom keeps a call's lines only until its message is posted; the finished transcript lives in the room as that message, encrypted where the room is, readable by whoever the room's history visibility allows, and removed by redacting it.
- Redacting the message removes it from the room, but a transcript too large for one event leaves its sidecar file in the homeserver's media store until the homeserver's operator purges it, and clients may keep copies they already loaded.
- A message that cannot be posted, because no agent is in the room any more or MindRoom may not post in it, or for a day after the call, is dropped along with the call's lines, also when MindRoom was down for longer than that.
- Speech-to-text and notes count as internal AI work under `call_transcript` in [usage](https://docs.mindroom.chat/usage/#token-usage).

### Routes for clients

Clients reach the transcripts under `/api/call-transcripts/v1` with a client session, `Authorization: Bearer <session_token>` from `POST /api/client-sessions` (see [Plugin HTTP routes](https://docs.mindroom.chat/plugins/#http-routes)).
URL-encode IDs in path and query parameters, for example `/destination?roomId=%21room%3Aexample.org`.

| Route | Answer |
|-------|--------|
| `GET /destination?roomId=<room ID>` | `{"id": string, "label": string, "isPersonalAssistant": boolean}` for that exact recording destination only |
| `POST /rooms/{room_id}/call` | `{"call": Call}` with optional top-level `acceptedAudioTypes`: join or renew a native call, or start or renew [external capture](#recording-calls-from-another-app) |
| `POST /calls/{call_id}/leave` | `{}` |
| `POST /calls/{call_id}/pause` with `{"paused": true}` or `{"paused": false}` | `{"call": Call}` |
| `POST /calls/{call_id}/speech`, multipart form data with `audio` and `startedAt` (ISO 8601 time with its time zone) | `{"line": Line or null}`: a line, a gap, or null when speech-to-text heard no words |
| `GET /rooms/{room_id}/call`, with optional `after` and `agentOnly` query parameters | `{"call": Call or null, "lines": [Line], "names": {user ID: display name or null}}`; `lines` are those added after `after`, or all without it |

A `Call` has `id`, `roomId`, `rowEventId` (null until the row is posted), `startedAt`, `endedAt` (null while live), `members` (whose apps are in the call now), and `pausedBy` (who paused, or null while not paused), with times in ISO 8601 UTC.
A `Line` has `id`, `callId`, `userId`, `saidAt`, `seconds`, `kind` (`speech` or `gap`), and either `text` or, for a gap, `reason` (`paused` or `not-transcribed`).
On well-formed requests both GET routes check the client session first; the POST routes return 404 before checking the session when `calls.transcripts.enabled` is off.
With transcripts off, authenticated destination checks return 404, and live reads return 404 except in rooms an agent answers calls in.
The destination response uses `Cache-Control: no-store`; `id` and `label` are both the requested Matrix room ID, and `isPersonalAssistant` is true only for the caller's verified private assistant room.
Destination preflight checks eligibility without starting or reserving a call or authorizing later writes; start independently checks the destination and consent mode.
A destination check can return 403 for ineligible destinations such as encrypted rooms, 404 for unavailable call transcripts or missing room access, 503 when verification is unavailable, or 422 for a missing or malformed `roomId`.
In such a room without a live call between people, `GET /rooms/{room_id}/call` answers its caller with the agent's call while it runs (other members of the room read no call): `members` are the caller and the agent, `rowEventId` and `pausedBy` are null, each line is a `speech` line with `seconds` 0 in the order it was heard, and the agent's name is its configured `display_name`.
Routes with `{call_id}` take the room from the call itself and answer 404 to anyone not in that room.
Refusals answer `{"error": "<sentence>", "code": "<code>"}` with 400 `invalid`, 403 `forbidden`, 404 `not-found`, 409 `paused` or `call-in-progress`, 413 `too-large`, 415 `unsupported-audio`, 429 `too-many-requests` with `Retry-After`, or 503 `unavailable` while the room cannot be checked.
A missing, unknown, or expired session answers 401 with `{"detail": "<sentence>"}` instead, as other errors from outside these rules do.
Clients poll `GET /rooms/{room_id}/call` for new lines and the paused state: `lines` come in the order they were added, so the last one's ID is the next `after`, and an `after` that is not one of the live call's lines answers all of them.
To read only the caller's live agent call, pass `agentOnly=true`; this works even during an external capture or when call transcripts are off.
With that flag, the read returns an empty call if the agent is idle or the signed-in room member is not its caller, and 404 if no agent answers calls in the room.
The row's content is `io.mindroom.call: {"call_id"}`; its edits add `ended_at`, `duration_seconds`, and, once the transcript is posted, `transcript_event_id`.
If external speech could not be transcribed at all, its thread gets a diagnostic instead, without a transcript link on the row.
The message carries `io.mindroom.call_transcript` (see [Calling an agent about a thread](#calling-an-agent-about-a-thread)) and `io.mindroom.call_notes: {"call_id"}`.

#### Speech upload formats

Use WAV when `acceptedAudioTypes` is absent. If enabled, the join/heartbeat response adds `"acceptedAudioTypes": ["audio/wav", "audio/ogg"]` at the top level, not inside `call` or on destination preflight. WAV remains valid either way, and need not be sampled at 16 kHz.
MindRoom detects the format from the bytes and forwards it as `audio/wav` or `audio/ogg`, without transcoding. `audio/ogg` means only this Ogg/Opus profile, not generic Ogg audio or WebM:

- Every upload is a complete standalone Ogg v0 clip, one logical stream with sequence numbers starting at zero, valid page checksums, BOS and EOS, and no trailing bytes.
- It starts with an isolated OpusHead v1 packet with one channel and mapping family zero. OpusTags ends its page. Packets including headers and padding are limited to 64 KiB; audio packets are mono and decode to at most 120 ms each.
- Granules count from zero at 48 kHz, with pre-skip at most 3,840 samples and trimming only from the last packet. Playable samples (`final granule − pre-skip`) must be positive and at most 1,440,000. Decoded samples have a separate bound, so a small final granule cannot hide a long clip.

If Ogg is disabled, an otherwise valid Ogg/Opus upload returns **415 `unsupported-audio` before speech admission or transcription**; a client can submit that clip as WAV instead. Malformed audio is 400 `invalid` and over-limit audio is 413 `too-large`. Do not retry timeouts, lost responses, or a transcription gap as WAV: uploads are not idempotent and the server may already have accepted the clip.

### Recording calls from another app

A client that supports external capture can send microphone and remote app audio separately without starting a MatrixRTC call or inviting a bot into the external meeting.
The recording is transcribed in the selected Matrix room, so choose a private assistant DM unless you want that room's members to see it.
The recorder and the elected MindRoom posting account must be joined and allowed to post in the destination; the posting account can be the deployment's owner, an agent, or a team.
External capture posts to unencrypted rooms only.
Only the recorder can pause, resume, upload to, or end that capture. Members of an explicitly shared destination can read the live transcript and the posted notes.
Live remote audio from the built-in transcriber is labeled **Others**.
A completed transcript can carry anonymous estimates such as **Speaker 2** with [local remote speaker estimates](#local-remote-speaker-estimates) enabled.
Later assistant replies can read the attributed transcript from the call's thread even without a notes model, but if the transcript attachment exceeds the 2 MiB assistant history limit, the assistant sees only the preview.
Stopping does not confirm delivery: a successor posting account can deliver the transcript in the original thread even if it cannot edit the old row to link it, so check the thread if no receipt appears.

MindRoom processes uploaded audio in memory and does not store direct HTTP audio; uploads carried over Matrix HTTP can leave encrypted audio in the homeserver's media store.
A large transcript can leave an unencrypted attachment in the homeserver's media store even if the final room post is refused, until the homeserver's operator purges it.

For clients:

- Start with `POST /rooms/{room_id}/call` and `{"source":"external","appName":"…"}` (at most 1 KiB; `appName` optional).
- For a private assistant destination, include `"personalOnly":true` on the initial request; only the recorder can read live, and the same assistant must still be verified.
  Omit the flag for an explicitly shared room.
  Either way, the destination and recorder must remain eligible through upload, heartbeat, live reads, and delivery.
  Confirmed loss discards unsent speech with no fallback; unavailable verification blocks access and delays delivery.
- Starting external capture in a room with an active transcript call returns `409 call-in-progress`, even for the same recorder.
- An active external call also blocks a native transcript in the same room, but does not control MatrixRTC media.
- Every 30 seconds, heartbeat on the same route with `{"source":"external","callId":"<id from start>"}` to renew that call.
- If the ID does not match the room's live external call or the recorder's 60-second presence expires, the heartbeat returns `404 not-found`; stop capture rather than retrying as a new start.
- The call's JSON includes `source: "external"` and `appName` (a fixed single-line label up to 64 characters, or `null`).
- Speech forms may pass `source: "self"` (default) or `"remote"` (external only); use a separate upload slot for each source, still capped at 240 stretches per minute in total.
- Remote lines and finished turns have `speaker: "others"`, with `userId` and `sender` still identifying the authenticated recorder; the Matrix row and transcript include `source: "external"` and `app_name`, and finished external turns also carry `offset_seconds`.
- Only remote speech may include an optional integer `remoteSpeaker` on live lines or `remote_speaker` on finished turns (`1`–`16`); without it, show **Others**.
- Speech uploads cannot assign labels, and POST returns only the first persisted `line` (or `null` if none); live polling supplies the rest even when using that first line's ID as a cursor.
- Pause and leave use the same routes as native transcripts; leave does not wait for the notes or transcript to be posted.
- A live pause refuses all uploads until resumed, even audio recorded before it. For completed pauses, both external sources are checked over `[said_at, said_at + seconds)`, using the server-adjusted start and validated audio duration, so delayed pre-pause audio can be accepted. Native calls use `max(now, said_at + seconds)` as the upper bound to account for participant clocks running behind.
- Client-side offline buffering does not extend backend presence, pause, or end-of-call deadlines. Replay still targets the original call and is accepted only under its normal upload rules (including the 30-second window for speech recorded before the call ended). There is no backend catch-up or duplicate suppression protocol.

### Local remote speaker estimates

With the model configured when an external capture starts, MindRoom can label the remote track in its final transcript and notes after the usual 30-second upload grace, adding at most three minutes for speaker analysis.
That is usually under a minute for a 15-minute meeting and about two and a half minutes for an hour on a desktop CPU.
Labels apply only within one call and do not identify anyone; the microphone and native Matrix calls are unaffected.
The pass uses up to four CPU threads without a model service or token, and never writes the remote audio to disk.
The original STT provider still handles transcription and must already return compatible word times for the remote track.
An endpoint that returns only text cannot produce speaker labels, even if the underlying speech model supports word timing.
Every timed word gets its most likely speaker, including during overlap, so a label is a best guess and can be wrong when people talk at once.
A word without a time stays with the speaker before it.
Clips without any word times, unsupported audio, and an unavailable or busy analyzer leave the affected text under **Others** instead of dropping words or retrying transcription.
If the analyzer cannot run, for example because a model file or package is missing, MindRoom logs `call_remote_speaker_worker_failed`.
The pass is limited to 60 minutes of remote audio and 128 MiB per call, with 256 MiB shared across calls.
Remote audio expires after two hours in a live call or four minutes after the call ends, even if delivery must be retried.
Restart, reload, or disable clears retained audio without discarding the transcribed text.

The exact CPU stack below was verified on arm64 macOS in a fresh, dedicated MindRoom environment with no MindRoom extras.
Run this recipe from the root of a separate MindRoom source checkout with no existing `.venv`.
The worker runs that interpreter in isolated mode (`-I`), so it cannot see packages installed with `--user` or exposed through `PYTHONPATH`.

```bash
unset VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
test ! -e .venv && test ! -L .venv &&
  uv sync --frozen --no-dev &&
  uv pip install --python .venv/bin/python --no-build \
    'av==19.0.2' 'numpy==2.4.5' 'scipy==1.17.1' 'torch==2.12.1' 'transformers==5.27.1' &&
  uv pip check --python .venv/bin/python
```

Do not apply these pins to an existing environment or downgrade its packages.
For example, the `sentence-transformers` extra can install a version of `torchvision` that requires a newer PyTorch than this recipe pins.
For a different platform or an install with extras, resolve MindRoom, all desired extras, and the worker dependencies together using a compatible CPU PyTorch wheel, then run `uv pip check --python .venv/bin/python` before starting MindRoom.

Prepare the three public files from [NVIDIA Nemotron-3-Diarization revision `52a432672732425e4c19765b9fec9b5810e6f4ba`](https://huggingface.co/nvidia/Nemotron-3-Diarization/tree/52a432672732425e4c19765b9fec9b5810e6f4ba), licensed under [OpenMDW 1.1](https://openmdw.ai/license/1-1/).
The weights are 396,954,592 bytes (about 379 MiB); MindRoom never downloads them itself.
Use a dedicated directory with only these three regular files, owned by a trusted operator and not writable by untrusted users.
This download uses no Hugging Face account or token.

```bash
model_dir="$HOME/models/nemotron-3-diarization"
mkdir -p "$model_dir" && cd "$model_dir" || exit 1
base=https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/52a432672732425e4c19765b9fec9b5810e6f4ba
for file in config.json processor_config.json model.safetensors; do
  curl --disable --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
    --output "$file" "$base/$file" || exit 1
done
shasum -a 256 -c <<'CHECKSUMS'
dd795ec07ffa09acf18d231aa3fa8642aa5c521760953754e02559a7413b6873  config.json
91726746788a024a2f0f2f699a6c3667f0d74e6a0e9288fc44fe3018e23af68e  processor_config.json
c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6  model.safetensors
CHECKSUMS
```

Set the absolute directory path and configure a Whisper-compatible STT endpoint that accepts the `verbose_json` word-timestamp request and returns `words` entries with `word`, `start`, and `end` in seconds.
For example, add the following to a configuration already supplying credentials for `whisper-1`.
The `voice.stt` settings also apply to regular voice messages.
Enable [Ogg/Opus uploads](#speech-upload-formats) only if your STT endpoint accepts them.

```yaml
calls:
  transcripts:
    enabled: true
    nemotron_model_dir: /home/mindroom/models/nemotron-3-diarization
voice:
  stt:
    model: whisper-1
    extra_kwargs:
      response_format: verbose_json
      "timestamp_granularities[]": [word]
```

## Server requirements

For MatrixRTC calls, Matrix carries only call signaling; audio flows through a LiveKit SFU deployed next to the homeserver.
Your Matrix deployment needs the standard Element Call backend:

- A [LiveKit SFU](https://github.com/livekit/livekit) reachable by call participants.
- The [MatrixRTC authorization service](https://github.com/element-hq/lk-jwt-service) (`lk-jwt-service`).
- A `.well-known/matrix/client` on the Matrix server-name domain that advertises the service:

```json
{
  "org.matrix.msc4143.rtc_foci": [
    { "type": "livekit", "livekit_service_url": "https://rtc.example.org" }
  ]
}
```

On Kubernetes, the [MatrixRTC chart](https://github.com/mindroom-ai/mindroom/tree/main/cluster/k8s/matrixrtc) deploys LiveKit and the authorization service, and the [client chart](https://github.com/mindroom-ai/mindroom/tree/main/cluster/k8s/client) publishes the `.well-known` announcement and proxies `/livekit/jwt` and `/livekit/sfu` to them.
LiveKit media still needs a static public IP and open TCP and UDP media ports, which the chart README describes.
Element's [self-hosting guide](https://github.com/element-hq/element-call/blob/main/docs/self_hosting.md) covers the full setup, and [matrix-docker-ansible-deploy](https://github.com/spantaleev/matrix-docker-ansible-deploy) enables it with `matrix_rtc_enabled: true`.

The agent joins only calls started on your own MatrixRTC backend, meaning the one in `calls.livekit_service_url` or the agent homeserver's `.well-known`; calls started through a different backend are ignored.
The agent reuses the `.well-known` service for 10 minutes, and reads it again sooner when a call advertises a different one.
[Managed rooms](https://docs.mindroom.chat/rooms/#room-management) already let every member join calls.
In other rooms, such as ad-hoc rooms, the power levels must let members send `org.matrix.msc3401.call.member` state events, which Element Call-capable clients set up when they create rooms.
Calls work in both encrypted and unencrypted rooms.

Synapse and MindRoom's Tuwunel fork (`mindroom-tuwunel`), which mindroom.chat, hosted MindRoom, and `mindroom-stack` run, support the full MatrixRTC stack, including removing a crashed client's call membership shortly after it stops.
Upstream Tuwunel works with Element Call but does not yet support delayed events ([tuwunel#178](https://github.com/matrix-construct/tuwunel/issues/178)), so memberships of crashed clients linger until they expire.
A lingering membership keeps the agent in the call, and counted as active work by `mindroom check-active-responses`, for about a minute after each join, as described in [When an agent joins a call](#when-an-agent-joins-a-call).

## Limitations

- No outgoing video from the agent or generic screen or camera shares; [explicit sharing](#sharing-a-screen-or-camera-with-the-agent) requires the private `live` call path.
- One human Matrix user per call, possibly on several devices.
- Cascaded speech services must be OpenAI-compatible transcription and speech endpoints.
- Legacy 1:1 `m.call.*` calls (non-MatrixRTC) are not supported.
