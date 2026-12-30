# MindRoom Chat

MindRoom Chat is the Matrix chat client built for MindRoom, with native views for threaded agent conversations, streaming replies, canvases, tool approvals, and voice calls.
Open it in a browser at [chat.mindroom.chat](https://chat.mindroom.chat), or self-host it against your own Matrix homeserver.
On macOS, open it inside the [macOS App](https://docs.mindroom.chat/installation/macos-app/) or install the standalone MindRoom Chat desktop app from that app's **Overview** screen.
On iPhone, iPad, and Apple silicon Macs, use the native client described in the [iOS App](https://docs.mindroom.chat/ios/) guide.

In MindRoom Chat for macOS (Apple silicon), pair your Mac from an agent's room with **Give Mac Access**, then manage computer access in **Settings → This Mac**.
There, enable **Browser Control** with the [MindRoom Browser Control](https://chromewebstore.google.com/detail/mindroom-browser-control/fhemaejefdfpeohidegklmbpbnbbinij) extension; see [Use the Signed-In Browser Profile](https://docs.mindroom.chat/tools/desktop/#use-the-signed-in-browser-profile).

## Navigation and Layout

By default, the left rail shows **Home**, **Direct Messages**, **Activity**, your Matrix **Spaces**, and your account menu (and **Settings**) pinned at the bottom.
Optional rail buttons for **Threads**, **Canvases** (once at least one canvas exists), **Explore Community**, and **Create Space** are off by default, can be enabled in **Settings** > **Sidebar**, and stay reachable from Home's `⋮` menu while hidden.
The **Threads** view lists threads across rooms under **Mine**, **Following**, and **All**, grouped in order by **Needs you** (pending approvals and questions), **Unread** (including mentions), **Agents working**, **Recent**, **Later** (snoozed or scheduled threads), and **Automations** (under **All**).
The **Activity** bell shows mentions, replies, and items waiting on you.
Press `Cmd+\` (`Ctrl+\` on Linux and Windows) to show or hide the room list sidebar.

Choose **Archive Room** from the room menu to hide a room from your list without leaving it.
In **Settings → Archived Rooms**, select the room name to open it or choose **Restore Room** to bring it back to the list.

Inside a room, the header's **Compact view** toggle switches between **Compact** (thread cards with status, tag, and people filters) and **Threads** (room roots in timeline order with thread chips); room-level **Jump to Time** opens a flat **Classic** timeline (inside an open thread it jumps within that thread), from which **Compact view** returns to **Compact**.
Rooms and direct messages with an agent open in **Compact** by default (or **Threads** when the room's agents answer in the main timeline), rooms without agents default to **Threads**, and human-only direct messages stay in **Threads** with no view switcher.
Selecting a thread opens its dedicated thread view; press `Option+Right` (`Alt+Right` on Linux and Windows) to enter the focused thread and `Option+Left` (`Alt+Left`) to return to the room view.

Press `Cmd+K` (`Ctrl+K`) to open the command palette and jump to rooms, threads, people, messages, spaces, or actions such as toggling light/dark theme or resolving the active thread.
Press `Cmd+Shift+F` (`Ctrl+Shift+F`) to open the command palette on its **Messages** tab, then select **See all results** after typing a query to open **Message Search** with room and sort filters; Matrix homeservers cannot search encrypted rooms.

On desktop, rooms display one resizable right-hand side panel at a time beside the conversation; **Computer**, **Canvas**, **Sub-agents**, and a docked **Call** (or its live transcript) can fold to the edge or expand to fill the room, while **Members** toggles from the room header without that fold/fill frame.
On phones, side panels cover the conversation instead of sitting beside it, and calls stay in the room panel rather than floating.

- **Members** (`Cmd+Shift+M` / `Ctrl+Shift+M`) lists the people and agents in the room.
- **Computer** shows a live view of an agent's worker browser so you can watch or take control; see [Worker Computer](https://docs.mindroom.chat/tools/worker-computer/).
- **Canvas** displays interactive web pages an agent builds beside the conversation, while inline canvases render directly inside the thread; see [Interactive Canvases](https://docs.mindroom.chat/canvases/) and [Agent Chat UI Actions](https://docs.mindroom.chat/tools/chat-ui/).
- **Sub-agents** shows running and finished sub-agent turns in the current room or thread.
- **Call** (and its live transcript) floats in its own window or docks beside the room on desktop, and opens in the room panel on phones; see [Voice Calls](https://docs.mindroom.chat/voice-calls/).

## Composer and Message Formatting

The composer enables Markdown by default (toggle **Markdown Formatting** in **Settings** > **Chats**) and offers a **Formatting** toolbar for headings, bold, italic, underline, strikethrough, inline code, spoilers, block quotes, code blocks, and lists.
In the composer, you can write `**bold**`, `*italic*` or `_italic_`, `~~strikethrough~~`, `` `inline code` ``, fenced code blocks (```` ```lang ````), `||spoiler||`, links, headings, quotes, lists, tables, `$inline$` math (no spaces just inside `$`), and `$$display$$` math on its own line.
Received replies also render `<details><summary>...</summary>...</details>` collapsibles, `<span data-mx-spoiler>...</span>` spoilers (the backend Markdown renderer leaves `||spoiler||` literal), syntax-highlighted code blocks (with copy, line-wrap, and expand/collapse controls), Mermaid fences (```` ```mermaid ````), GitHub callouts (`> [!NOTE]`, `TIP`, `IMPORTANT`, `WARNING`, `CAUTION`), footnotes (`[^1]` / `[^1]: ...`), scrollable tables, and KaTeX math.
In messages, `<https://matrix.to/#/!room_id>` renders as an in-app room pill, `<https://matrix.to/#/!room_id/$event_id>` opens the target thread or message in-app as an auto-labeled pill, and `[title](https://matrix.to/#/!room_id/$event_id)` keeps its custom link label.
External `https://` image URLs are not rendered in chat Markdown.

Drag and drop files into the composer or select **Attach files** to send images, videos, audio, and files.
Pasting text large enough to exceed Matrix's event size budget automatically converts the paste into a text file attachment so long logs or snippets send cleanly.
Select **Record voice message** to record, pause, resume, or discard a voice message; see [Voice Messages](https://docs.mindroom.chat/voice/) for transcription setup.

Use a message's reply action to quote-reply in context, or press `Up` in an empty composer to edit your last message.
Inside a thread an agent answers in, the composer's **Choose model** picker sets a per-thread model override, and choosing its inherited default row (**Agent default**, **Room model**, or **Default**) clears the override; the `!model` command in [Chat Commands](https://docs.mindroom.chat/chat-commands/) does the same from any client.
On desktop, press `Enter` to send and `Shift+Enter` for a new line, or enable **ENTER for Newline** in **Settings** > **Chats** to send with `Cmd+Enter` (`Ctrl+Enter`).
On phones and tablets with a hardware keyboard, `Enter` inserts a new line and `Cmd+Enter` (iPhone/iPad) or `Ctrl+Enter` (Android) sends regardless of **ENTER for Newline**.

## Working with Conversations and Replies

<video controls playsinline preload="metadata" aria-label="The Reply stats panel shows a reply's model, tokens, and cost, then the thread's model is switched" style="width: 100%" poster="https://github.com/user-attachments/assets/5aeea956-92af-4bb6-aa9a-9cd8da1820d6">
  <source src="https://github.com/user-attachments/assets/f0eb0ba5-78cc-46c8-a3b6-c2534fdcbb9d" type="video/mp4">
</video>

- **Thread forks:** Inside an open thread, choose **Fork from here** on a message or **Fork thread** in **Thread options**, then send the first message in the draft to create a new thread inheriting history up to that point; see [Forked Threads](https://docs.mindroom.chat/configuration/threads/#forked-threads).
- **Thread organization:** From **Thread options**, use **Edit tags**, **Resolve** or **Reopen thread** (`Cmd+Shift+Enter` / `Ctrl+Shift+Enter`), **Snooze** or **Unsnooze**, **Pin thread**, and **Edit summary** or **Regenerate summary**; see [Thread Exports](https://docs.mindroom.chat/thread-exports/) for exporting thread history.
- **Streaming and stopping:** Active replies stream live with a stop button to cancel mid-turn; reasoning and tool calls stay collapsed by default and can be expanded in place.
  Turn on **Show Tool Calls** in **Settings** > **Agents & servers** to show tool calls automatically, or change it in the room or thread menu.
  When a completed reply has text or media before its last tool call and an answer after it, everything up through the last tool call (reasoning, tool calls, and earlier output) folds into a **Worked for …** toggle above the final answer; see [Streaming Responses](https://docs.mindroom.chat/streaming/) and [Stop Button](https://docs.mindroom.chat/chat-commands/#stop-button).
- **Reply stats:** Open **Reply stats** on an agent reply to inspect the model, token counts (input, cached, output), context window usage, time to first token, cost for that reply and the conversation so far, and technical IDs; see [Usage Tracking](https://docs.mindroom.chat/usage/).
- **Interactive questions:** When an agent asks a multiple-choice question, click an emoji reaction or type the option number to answer; see [Interactive Q&A](https://docs.mindroom.chat/interactive/).
- **Tool approvals:** Pending tool calls appear as approval cards with **Approve** and **Deny** actions (eligible cards offer **Approve once** alongside timed auto-approval durations); see [Tool Approval](https://docs.mindroom.chat/tool-approval/).
- **Bug reports:** When bug report admins are configured, **Report a bug** in a message's menu opens a consent dialog and leaves encrypted-room message text out unless you opt in to **Include message text**; without configured admins, **Download bug report** (shown when **Developer Tools** is enabled) saves the full bundle locally without that dialog or redaction — see [Bug Reports](https://docs.mindroom.chat/bug-reports/).

## Keyboard Shortcuts

Press `Cmd+/` (`Ctrl+/` on Linux and Windows) to open the **Keyboard shortcuts** dialog when no other dialog or focused Computer view is intercepting keys.
On Apple devices, `Cmd` is `⌘` and `Option` is `⌥`.

| Action | Apple (macOS / iOS / iPadOS) | Linux / Windows / Android |
| --- | --- | --- |
| Search and commands (command palette) | `Cmd+K` | `Ctrl+K` |
| Search messages (palette Messages tab) | `Cmd+Shift+F` | `Ctrl+Shift+F` |
| Open settings | `Cmd+,` | `Ctrl+,` |
| Show keyboard shortcuts | `Cmd+/` | `Ctrl+/` |
| Show or hide the room list | `Cmd+\` | `Ctrl+\` |
| Show or hide Members panel | `Cmd+Shift+M` | `Ctrl+Shift+M` |
| Go to the call | `Cmd+Shift+L` | `Ctrl+Shift+L` |
| Previous / next room | `Option+Up` / `Option+Down` | `Alt+Up` / `Alt+Down` |
| Previous / next unread room | `Option+Shift+Up` / `Option+Shift+Down` | `Alt+Shift+Up` / `Alt+Shift+Down` |
| Focus previous / next thread | `Cmd+Option+Up` / `Cmd+Option+Down` | `Ctrl+Alt+Up` / `Ctrl+Alt+Down` |
| Enter / leave thread | `Option+Right` / `Option+Left` | `Alt+Right` / `Alt+Left` |
| Resolve or reopen thread | `Cmd+Shift+Enter` | `Ctrl+Shift+Enter` |
| Undo thread resolve | `Cmd+Z` | `Ctrl+Z` |
| Mark as read and go to composer | `Esc` | `Esc` |
| Send / new line (desktop) | `Enter` / `Shift+Enter` | `Enter` / `Shift+Enter` |
| Send / new line (phone / tablet hardware keyboard) | `Cmd+Enter` / `Enter` | `Ctrl+Enter` / `Enter` |
| Edit your last message (empty composer) | `Up` | `Up` |
| Bold / italic / underline | `Cmd+B` / `Cmd+I` / `Cmd+U` | `Ctrl+B` / `Ctrl+I` / `Ctrl+U` |
| Strikethrough / inline code / spoiler | `Cmd+Shift+X` / `Cmd+E` / `Cmd+Shift+H` | `Ctrl+Shift+X` / `Ctrl+E` / `Ctrl+Shift+H` |
