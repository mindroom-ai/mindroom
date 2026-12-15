> Workflows — Questions, peers & shared state. Public page: https://docs.mindroom.chat/tools/workflows/ · Task map: `page__tools__workflows__index.md`


## Questions

```python
when = ask_user("When shall the report go out?")
if ask_user("Deploy to production?", ["Yes", "No"]) == "Yes":
    shell("make deploy")
```

`ask_user(question, options=None)` shows the question in the run's thread and returns the answer of the run's requester.
With `options`, a list of strings, the answer is one of them; without, it is free text.
Only the branch that asks waits: the other items of a `foreach` or `parallel` keep running, and the question holds none of the run's `max_concurrent` places.
The run shows `waiting` once nothing else of it works, and that time is not charged to its [working time](#working-time).

- The question is one card in the thread, a notice from the run's agent that carries `io.mindroom.workflow_question` with `run`, `node`, `question_id`, `requester`, `text`, `options`, `free_text`, `status` and `answer`.
  `status` is `open`, `answered` or `cancelled`, and the card is edited when it changes.
- Its text for other clients is `Question q3fa91c: <text> 1. Yes 2. No. Answer with !answer q3fa91c <number or text>.`
- `!answer q3fa91c 2` answers with an option's number or its text, and `!answer q3fa91c after lunch` with free text.
  Without the ID, `!answer` answers the requester's only open question in the thread; with several open it asks for the ID shown on the card and answers none.
  An ID without an answer answers nothing, and neither does an ID that two open questions happen to share: answer that one on its card.
- MindRoom Chat answers with the event `io.mindroom.workflow_answer`, `{"run", "node", "option"}` or `{"run", "node", "text"}`, sent in the run's thread as a reply to the card.
- An answer counts only from the run's requester, in the run's room and thread, for the card as it is now, and only while the requester still has access to the run's agent there.
  A question whose card could not be posted yet takes no answer.
  Any other answer event changes nothing and gets `io.mindroom.workflow_answer_rejected` with `{"run", "node", "reason"}` as a reply: `not_for_you`, `wrong_place`, `no_longer_open`, `already_answered` or `not_an_option`.
- The ID is `q` and six hex characters made from the run, the call and how often the call was asked, so two runs in one thread never share one, and neither do a question and the question that replaced it.
- The question waits as long as it takes.
  It stays open across a restart of MindRoom, the card is posted once, and an answer that comes while the script is not running is saved and returned when it runs again.
- The answer is saved as the call's result, so a resume does not ask again.
  A call whose question or options changed asks again, and the old card shows `cancelled`.
- A run that ends closes its open questions: their cards show `cancelled`, and a cancelled `ask_user` raises `WorkflowError` with kind `cancelled`.
- Options that are not a list of non-empty strings fail in the script with `options must be a list of strings, such as ['Yes', 'No'].`
- A question takes at most 20 options of at most 200 bytes each, since an answer is an option's own text and the card must be one event.
  More, or longer ones, fail the call with `A question takes at most 20 options of at most 200 bytes each.` before anything waits.
- The card shows the first 2,000 characters of a long question, or fewer if the card would not be one event, and the first 500 of a long answer, each ending in `... [truncated]`.
  The script gets the whole answer.
- A card that could not be posted is posted again when the script asks again, and every ten seconds by the run itself.
- Agents inside a workflow run can also ask the requester directly through `workflow_peers.ask_user(question, options=None)`.
  It posts the same question card, releases the agent's concurrency slot while waiting, marks the agent `waiting` on `user` (with its job `awaiting_approval`), and returns the stored answer immediately if the same question is asked again after a restart.

## Peer Messages And Shared State

Every agent running inside a workflow automatically receives the run-scoped `workflow_peers` toolkit, which always resolves the run from the child agent's own binding:

```text
send_peer_message(to, text)        send to an agent's name, "*" (all unfinished agents), or "script"
read_peer_messages(wait_seconds=0) return unread {messages: [{from, text, sent_at}], note?}; wait if wait_seconds > 0
list_peers()                       return id, name, status and label of every current agent and session in the run
get_shared_state(key=None)         read one key with its version, or all keys as {key: value}
set_shared_state(key, value, expected_version=None)  write a JSON value, optionally requiring a version match
ask_user(question, options=None)   ask the run's requester with the same question card as the script
```

The script participates under the name `script` with `send(to, text)` and `inbox(wait_seconds=0)` (returns `{messages: [{from, text, sent_at}], note?}`).

```python
from mindroom.workflow import agent, parallel

def main(args):
    fe, be = parallel([
        lambda: agent(
            "Message 'backend' to agree on the API contract. If their reply hasn't arrived, "
            "wait with read_peer_messages(wait_seconds=20). Then build the frontend.",
            name="frontend",
        ),
        lambda: agent(
            "Agree on the API contract with 'frontend'. If you haven't received their proposal, "
            "wait with read_peer_messages(wait_seconds=20). Then build the backend.",
            name="backend",
        ),
    ])
    return f"Frontend:\n{fe}\n\nBackend:\n{be}"
```

- **Addressing.** Mailboxes belong to names, not individual nodes.
  A message sent to a name that no agent holds yet is held (`held: true`) and delivered when an agent with that name starts, so parallel start order does not matter.
  When multiple agents share a name, each gets its own copy, and `"*"` reaches every unfinished agent other than the sender.
  Sending to a name whose agents have all finished fails with `'<name>' has finished and will not read this. Use spawn() to keep an agent you want to talk to.`
- **Delivery.** Running agents that can read peer mail without approval receive unread messages before their next model step without polling.
  Messages are delivered in order and acknowledged when the model answers. Mail that does not fit in the request stays unread.
  Mail that arrives during a final reply can prompt one extra step if it fits and the agent has requests left.
  `read_peer_messages()` only returns mail the agent has not already received; use `wait_seconds` when it needs to wait for new mail.
  Between `spawn()` turns, waiting mail is added to the next `session.send()` prompt and marked read before the model answers, without the next-step delivery checks.
- **Exactly once.** Peer sends, explicit inbox reads, and shared-state operations run in transactions keyed by their operation IDs.
  A provider retry of the same tool call returns the saved result without repeating the operation; a reused call ID in a continued turn or with different arguments is a new operation.
  Script `send`, `inbox`, `state.get` and `state.set` calls are saved as run nodes and replayed on resume like other SDK calls.
- **Reruns.** When an agent runs again as a new generation, unread outgoing messages from its earlier generation are withdrawn, and the new generation starts its read cursor at 0 so it sees what its predecessor saw.
- **Waiting.** `read_peer_messages(wait_seconds)` and `inbox(wait_seconds)` wake on the first message and end when mail arrives or after `wait_seconds`.
  While waiting, the node releases its concurrency slot and shows `waiting` on `peer` (which does not mark the run as waiting for a person).
  When `wait_seconds` runs out with no mail, both return `{"messages": [], "note": "No message arrived within <N> s."}`.
  To avoid long idle waits, use a sensible `wait_seconds` and the run's own limits.
- **Size limit.** A message or shared-state value over 1 MiB is refused with `Too large (<n> bytes, limit 1 MiB). Write it to a workspace file and send the path.`
- **Visibility.** Everything workflow agents say or send each other is visible to the room, so run workflows in a private room for private work.
  Graph frames and the finished run card carry message-count `edges` (`{"from", "to", "kind": "message", "count"}`) and bounded, redacted peer message previews (`messages`), plus bounded, redacted result `preview` text on completed `agent`, `turn` and `tool` nodes; `shared_state` never enters the workflow graph or run card.
  Peer tool calls and results appear in the room's Sub-agents feed like any tool call (redacted and capped), and `workflow_read(action="get", run_id=..., messages=True)` returns the full uncapped message history and shared state to the run's owner.

### Updating a key that peers can also write

In a script, `state.get(key, default=None)` returns the value or the default if absent.
Use `state.get_versioned(key)` for `{found, value, version}` or `get_shared_state(key)` in a child agent for the same fields plus `key`.
A missing key has `found: false`, `value: null`, and `version: 0`; a key that stores JSON `null` still has `found: true`.

Both `state.set(key, value, expected_version=...)` and `set_shared_state` accept `0` to create only if absent or a positive integer to update only on a match.
Pass the JSON value directly, not a `json.dumps` string.
A successful write reports `{key, saved: true, version}` with the new version: `1` for a new key, or one higher for an update.
On conflict, nothing is overwritten and you receive `{key, saved: false, conflict: true, version}`.
Before retrying, read the key again with `state.get_versioned(key)` or `get_shared_state(key)` and recompute the update from the returned value and version.
Omit `expected_version` for last-write-wins, in which case `state.set` still returns `None`.
