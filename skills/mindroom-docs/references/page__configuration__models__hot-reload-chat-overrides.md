> Models — Hot reload & chat overrides. Public page: https://docs.mindroom.chat/configuration/models/ · Task map: `page__configuration__models__index.md`


## Hot Reload

After a successful config reload, changes to a model definition, including its provider options, model ID, and `context_window`, apply from the next agent or team reply and the next routing decision without restarting the bot.
Having voice calls enabled does not by itself require a restart.
[An active voice call](https://docs.mindroom.chat/voice-calls/#when-an-agent-joins-a-call) drops when a config change is applied unless the change is limited to `knowledge_graph`.
Changing an agent's call backend restarts that agent even when no call is active.

## Model Overrides in Chat

Each agent and team normally answers with its own configured `model`, and [routing](https://docs.mindroom.chat/configuration/router/) picks a responder with `router.model`.
Users can change that per thread or per room, and the most specific choice wins:

1. An explicit model for one run, such as a delegated child run.
2. The thread override set with `!model`, the `thread_model` tool, or a client's model picker.
3. The room's `model` [room setting](https://docs.mindroom.chat/configuration/threads/#room-settings), set with `!room_model` or in a client's room settings.
4. The authored room default in `room_models`.
5. The entity's configured model.

Thread and room overrides name models from the `models:` section and survive restarts.
A Matrix client's model picker changes the thread override like `!model`.
The picker and `!model` only offer and accept models that every joined agent or team you may address can use under the [AI policy for chat](https://docs.mindroom.chat/ai-policy/).
Selection checks joined agents individually and configured teams as teams.
An ad hoc team formed for a reply, even from mentions in the opening message, can refuse a model that each member may use separately.
Choose a model with a tag all participating members allow.
The picker works in encrypted and unencrypted rooms when at least one agent you may address is joined; teams alone do not qualify.
It shows each model's key, display name, provider, model ID, icon, and [reasoning levels](#reasoning-levels), never API keys, hosts, local paths, or `extra_kwargs`.
Catalogs with more than 256 models or over 64 KiB are not offered to the picker; `!model` still works.
The client protocol is described in [Model Selection Protocol](https://docs.mindroom.chat/architecture/matrix/#model-selection-protocol).

### `!model`

Show or switch the model that the agents and teams you may address, and routing, use in the current thread.

```
!model
!model list
!model opus
!model sol@high
!model reset
```

`!model` and `!model list` report overrides for agents, teams, and routing you may address, including eligible workers that are not joined to the room.
Available model names still depend on the joined responders you may address.
The override applies from the next message in the thread to the agents, teams, and routing that your access and the chat policy permit, including eligible workers that are not joined to the room.
During a configured team's turn, the team's thread override also applies to its member agents, because the team's `access` reaches them.
`!model reset` removes the override only for the entities you may address.
Other threads and rooms are unaffected.

### `!room_model`

Show or switch the default model for every agent and team, and for routing, in the current room.

```
!room_model
!room_model list
!room_model opus
!room_model reset
```

`!room_model` and `!room_model list` show the current override and available model names to authorized room members.
A room override must be allowed for chat by every joined responder and every responder configured for the room, including those the room admin cannot address.
A delegated child that is neither joined nor configured for the room can still inherit that override and may need an explicit model its own chat policy allows.
Setting and resetting require a Matrix room admin; other users get `❌ Room admin only.`
`!room_model opus` sets the room's `model` [room setting](https://docs.mindroom.chat/configuration/threads/#room-settings) without modifying `config.yaml`, so it survives restarts and room-alias changes.
When no MindRoom account in the room may send state events, the command changes nothing and answers `I need moderator rights in this room to change the room model.`
The new default applies to later turns; a turn in progress or waiting for approval keeps the model it started with.
`!room_model reset` removes the override so `room_models` or each entity's configured model applies again.

To set an authored room default in `config.yaml`, map room keys or Matrix room IDs to model names with `room_models` (default `{}`):

```yaml
room_models:
  lobby: haiku
  dev: opus
```

### [`thread_model`]

The `thread_model` tool lets an agent list models and show, switch, or reset the current thread's model override, like `!model`.
It has no tool-specific configuration.

```yaml
agents:
  assistant:
    tools:
      - thread_model
```

- `thread_model(action="list")` returns each selectable model name with its provider, model ID, and any `reasoning` block, and works outside a thread.
- `thread_model(action="get")` reports active overrides for the entities the requester may address, including unjoined workers, in `overrides`, and reports overrides for removed models in `stale_overrides`.
  Available model names still depend on the joined responders the requester may address.
- `thread_model(action="switch", model_name=..., when=...)` accepts a configured model name or `name@level` and rejects unknown or disallowed choices without changing the saved override.
  `when` is `next-turn` (default), which keeps the current response on its model, or `after-toolcall`, which continues the current response with the new model after the tool call.
  An immediate switch is refused if the model the reply would actually use, including a budget fallback, is not allowed for chat.
  In a team reply resumed after a tool approval, `after-toolcall` acts like `next-turn`.
- `thread_model(action="reset")` removes the thread override so room-level selection applies again.

All operations except `thread_model(action="list")` require an active thread and return an error outside one.
Overrides set by the tool follow the same entity scope and team rules as [`!model`](#model) and are stored per thread root and entity in `mindroom_data/tracking/thread_models.json`.
