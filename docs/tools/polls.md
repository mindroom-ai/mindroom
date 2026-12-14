---
icon: lucide/list-checks
---

# Matrix polls

Add `polls` to an agent's `tools` to create, read, edit, and close native Matrix polls.
The tool defaults to the current room; selecting another room follows the [room access rules](matrix-and-attachments.md#tool-runtime-context).

- `create` takes a question and 2–10 answers and returns the poll's `event_id` and answer IDs.
  It defaults to a disclosed poll with `max_selections=1` in the current thread; pass `thread_id="room"` for the room timeline.
- `get` returns the definition and status of a poll the requester can read.
- `edit` replaces the question and answers of a fully readable, open poll the agent sent, before any responses.
  Omit `kind` or `max_selections` to keep the poll's current value; use `{id, text}` answer objects to rename options without changing their IDs.
- `close` ends a readable, open poll when the agent and requester have authority to close it.

`get`, `edit`, and `close` take the original poll start's `event_id`.
For an open undisclosed poll, `get` can report whether there have been responses, but hides counts and total turnout until close.
If the poll cannot be read in full, `get` omits both response presence and tally rather than returning potentially stale results.

```python
polls(action="create", question="Where should we have lunch?", answers=["Pizza", "Tacos"])
polls(action="get", event_id="$poll-start")
```
