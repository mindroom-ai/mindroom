# Agent Chat UI Actions

The `chat_ui` toolkit lets an agent explain how MindRoom Chat works, find and open views, or show an interactive canvas.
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

## Answer a question or open a view

Before answering how MindRoom Chat works or where something is, pass the question to `find_ui`, for example `find_ui(query="How do I hide a thread until later?")`.
Use the matching guides for the steps and paste their Markdown links when helpful.
Unless the query exactly matches a guide question, `topics` groups all guide questions by subject and destination titles by type, with settings under their page titles.
If the guides and results do not answer the question, pass the closest guide question, page title, or destination title back to `find_ui` verbatim.
If nothing fits, say you don't know rather than guessing button names.
`find_ui` also returns matching destination IDs, parameters, and ready-to-paste Markdown links, plus any matching plugin destination templates.
`limit` and `kind` apply to destinations, not guides.
`find_ui` sends no notice, and a link in an ordinary reply opens nothing until someone chooses it.
A link is usually enough, for example when explaining where to find a setting or the **Usage** page to check AI spend.
Use `open_ui(destination, params=None)` when the user wants the view opened now, passing the ID from `find_ui` rather than its URL.
If a result says `auto_openable: false`, share its link instead.
For example, `open_ui("settings/appearance", {"setting": "messageSpacing"})` focuses Message Spacing without changing it.
`open_ui("settings")` opens the default Appearance section (called General in older clients), while a passive Settings link can restore the most recently viewed section.
Success means Chat was asked to open the view, not that the user saw it.
Views or focused settings that need a newer Chat client still produce a readable notice on older clients.

`open_ui` replaces `open_settings` and `open_panel`.
Configs that name either retired function in `include_tools` or `exclude_tools` fail to load.
Rewrite approval rules that would treat `open_ui` differently from either retired name or still filter on `panel` or `section` for the old tool; match `open_ui` by `destination`, for example `arguments: {destination: room/panel/computer}`.
A rule sees the ID exactly as the agent wrote it, and several IDs can open the same Settings page, so match all of Settings with `arguments: {destination: "settings*"}`.

## Panels and canvases

| Call | What the user sees | What comes back to the agent |
| --- | --- | --- |
| `open_ui("room/panel/computer")` | The agent's worker browser in the Computer panel | A message mentioning the agent if the user takes control and hands it back |
| `open_ui("room/panel/members")` | The people and agents in the room | Nothing from the user |
| `show_canvas` | A web page the agent wrote, in the Canvas panel or the conversation with `inline=True` | The user's confirmed answer as their next message |
| `read_canvas_state(canvas_event_id)` | Nothing | The latest state the user's Chat shared for a canvas shown with `share_state=True` |

`show_canvas` and `read_canvas_state` are available only when canvases are enabled for the agent; see [Interactive Canvases](https://docs.mindroom.chat/canvases/).

The Computer, Canvas, and Members panels share one place on the screen, so opening one replaces whichever is open.
Requests made in a thread are posted in that thread; requests made at room level stay at room level.
A sent request returns `UI action request sent.`
A new inline canvas bound to the current reply also returns a [placement link](https://docs.mindroom.chat/canvases/#update-a-canvas).

## Show the worker browser

The [`browser`](https://docs.mindroom.chat/tools/web-scraping-and-browser/#browser) toolkit controls the agent's worker browser when routed to that worker.
The agent's first live worker browser call in a conversation, `browser_control` or a live `browser_read` (`snapshot`/`screenshot`) with `target="host"` or any `browser_mcp` function, already shows the user the Computer panel.
The agent calls `open_ui("room/panel/computer")` only to show the panel again in a later reply, for example when the user should log in or after they closed it.
One reply shows the panel once.
Opening the Computer panel does not navigate or take control:

```python
browser_control(action="open", target="host", targetUrl="https://example.org")  # shows the panel
chat_ui.open_ui("room/panel/computer")  # shows it again, for example for a login
```

To control the user's own local browser instead, use the `browser` tool's `desktop` target through the [Matrix Desktop Bridge](https://docs.mindroom.chat/tools/desktop/).

The Computer panel needs an enabled [Worker Computer](https://docs.mindroom.chat/tools/worker-computer/), which owns the worker, browser, proxy, and Chat configuration and describes watching, taking control, and handing back.
If the agent has no Worker Computer, `open_ui` refuses the request instead of sending a notice.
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
