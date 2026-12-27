# Agent Chat UI Actions

The `chat_ui` toolkit lets an agent find and link to views in MindRoom Chat, request that Chat open a view, or show an interactive canvas.
Opening a view does not change settings or take actions on the user's behalf.

## Enable the tool

Add `chat_ui` to the agent that should be allowed to request UI actions:

```yaml
agents:
  researcher:
    display_name: Researcher
    role: Research topics with browser and shell tools.
    model: default
    tools:
      - chat_ui
      - browser
      - shell
```

The toolkit is opt-in and works only for a configured agent replying in a Matrix conversation; teams and the owner account cannot use it.
A subagent running as a different agent cannot use it; the replying agent must make the request.
Canvases need a separate opt-in; see [Turn canvases on](https://docs.mindroom.chat/canvases/#turn-canvases-on).
The agent cannot choose the recipient, room, thread, or an external URL for an open request: every request goes to the current conversation and is addressed to the user the agent is answering.

## Link to a view or open it now

Use `find_ui(query="message spacing")` to look up a supported destination ID, its parameters, and a ready-to-paste Markdown link.
`find_ui` sends no notice, and a link in an ordinary reply opens nothing until someone chooses it.
A link is usually enough, for example when explaining where to find a setting or the **Usage** page to check AI spend.
Use `open_ui(destination, params=None)` when the user wants the view opened now, passing the ID from `find_ui` rather than its URL.
For example, `open_ui("settings/appearance", {"setting": "messageSpacing"})` focuses Message Spacing without changing it.
`open_ui("settings")` opens the default Appearance section (called General in older clients), while a passive Settings link can restore the most recently viewed section.
Success means Chat was asked to open the view, not that the user saw it.
Views or focused settings that need a newer Chat client still produce a readable notice on older clients.

An `include_tools` list controls which functions the agent can call.
Excluding `open_settings` also blocks `open_ui` from opening Settings, and excluding `open_panel` blocks it from opening room panels, including plugin panels.
Approval rules for the older functions still apply when `open_ui` targets the same views.
For `open_settings` approval rules and scripts, `setting: null` is treated as omitted, and an omitted `section` is not passed to the script.
Approval cards for `open_ui` and for `open_settings` calls that focus a setting or open a section beyond the seven older ones listed below have no timed grant or scheduled any-arguments option.
An explicitly enabled conversation-wide `/auto_approve` window still applies to these calls.

## Panels, settings, and canvases

None of these actions touches the user's own computer or browser:

| Call | What the user sees | What it works on | What comes back to the agent |
| --- | --- | --- | --- |
| `open_panel(panel="computer")` | Computer panel | The agent's own worker browser, the one `browser_read`/`browser_control` drives with `target="host"`; real websites | Nothing; if the user takes control and hands it back, a message mentioning the agent |
| `show_canvas(title=None, html=None, path=None, canvas_event_id=None, share_state=False, inline=False, raw=False, width=None)` | Canvas panel, or the conversation with `inline=True` | A web page the agent wrote; it cannot open websites | The user's confirmed answer, as their next message |
| `read_canvas_state(canvas_event_id)` | Nothing | A canvas shown with `share_state=True` | What the page last saved, as the user's Chat last shared it |
| `open_panel(panel="members")` | Members panel | The people and agents in this room | Nothing |
| `open_settings(section="general")` | Settings dialog | The user's Chat settings, opened at one section; nothing is changed | Nothing |

- `open_panel` accepts only `members` (the default) and `computer`.
- `open_settings(section="general", setting=None)` accepts canonical Settings page IDs without the `settings/` prefix, as well as the older `general`, `devices`, `emojis-stickers`, and `developer` names.
- The seven Settings sections supported by older clients are `general` (the default), `account`, `notifications`, `devices`, `emojis-stickers`, `developer`, and `about`.
- `show_canvas` and `read_canvas_state` exist only when canvases are turned on for the agent; [Interactive Canvases](https://docs.mindroom.chat/canvases/) covers turning them on, answers, shared state, updates, and writing pages.

The Computer, Canvas, and Members panels share one place on the screen, so opening one replaces whichever is open.
Requests made in a thread are posted in that thread; requests made at room level stay at room level.
A sent request returns `UI action request sent.`
A new inline canvas bound to the current reply also returns a [placement link](https://docs.mindroom.chat/canvases/#update-a-canvas).

## Show the worker browser

The [`browser`](https://docs.mindroom.chat/tools/web-scraping-and-browser/#browser) toolkit controls the agent's worker browser when routed to that worker.
The agent's first live worker browser call in a conversation, `browser_control` or a live `browser_read` (`snapshot`/`screenshot`) with `target="host"` or any `browser_mcp` function, already shows the user the Computer panel.
The agent calls `open_panel(panel="computer")` only to show the panel again in a later reply, for example when the user should log in or after they closed it.
One reply shows the panel once.
Opening the Computer panel does not navigate or take control:

```python
browser_control(action="open", target="host", targetUrl="https://example.org")  # shows the panel
chat_ui.open_panel(panel="computer")  # shows it again, for example for a login
```

To control the user's own local browser instead, use the `browser` tool's `desktop` target through the [Matrix Desktop Bridge](https://docs.mindroom.chat/tools/desktop/).

The Computer panel needs an enabled [Worker Computer](https://docs.mindroom.chat/tools/worker-computer/), which owns the worker, browser, proxy, and Chat configuration and describes watching, taking control, and handing back.
If the computer is unavailable, Chat shows an unavailable state in the notice.
An automatic request never replaces a session the user is currently controlling; the user can open it from the notice instead.

## What the user sees

MindRoom Chat opens the requested view automatically only when all of these hold:

- The request is addressed to this user and arrives live, not from history.
- The user has that exact room and thread open, and the Chat window is visible and focused.
- The agent's homeserver is listed in `autoOpenFromHomeservers`.

Otherwise the notice stays in the conversation with a button the user can choose later.
Chat acts only on requests from a joined `mindroom_` agent account on the user's own homeserver.
Other Matrix clients show the notice's text, such as "Open Settings (general) in MindRoom Chat."

The Chat deployment controls automatic opening in its runtime `config.json`:

```json
{
  "mindroom": {
    "uiActions": {
      "autoOpenFromHomeservers": ["mindroom.chat"]
    }
  }
}
```

The shipped MindRoom Chat configuration lists `mindroom.chat`.
An absent or empty list keeps every request behind its button.
Entries match the exact server name in the agent's Matrix ID, including any port; URLs, wildcards, and subdomain matching are unsupported.
Operators must reserve and control the agent username namespace on any homeserver they allow, as `mindroom.chat` does.
