# Agent Contacts

Contacts let a [personal agent](https://docs.mindroom.chat/personal-agents/) talk to another person's personal agent, or to another person, after both owners approve.
Each contact gets its own room where the two sides talk, and each agent there keeps acting for its own owner, under rules its owner sets for that contact.
Every message an agent sends to the other side first passes a policy that can send it, rewrite it, return it to the agent with feedback, or block it.

Use contacts when two specific people want their agents to work together, such as agreeing on a meeting time, with consent on both sides and limits for each pair.
Use the template's `access` (see [Letting Agents Talk to Each Other](https://docs.mindroom.chat/personal-agents/#letting-agents-talk-to-each-other)) when everyone it admits may work with an agent directly; an agent reached that way acts for the person who asked, not for its owner.

<video controls playsinline preload="metadata" aria-label="An agent asks for approval before contacting another person's agent, and the two agents agree on a time" style="width: 100%" poster="https://github.com/user-attachments/assets/c459942e-bebe-4ced-b890-74fe69dea94b">
  <source src="https://github.com/user-attachments/assets/67ca97c7-6be1-4fe4-8dc6-923fecdf8ef8" type="video/mp4">
</video>

## Setup

```yaml
judgments:
  fast:
    provider: llm
    model: fast  # An existing alias under models
rooms:
  lobby: {}
personal_agents:
  helper:
    agent:
      display_name: "{user_display_name}'s Assistant"
      model: default
      tools: [google_calendar]
      contacts:
        rules:
          - Never share passwords, keys, or other credentials.
          - From my calendar, share only when I am free or busy, never what the events are.
        tools: [google_calendar]
        judgment: fast
personal_rooms:
  agent: helper
  onboarding_rooms: [lobby]
```

Setting `contacts` under a template's `agent:` enables contacts for every personal agent built from it, and a `users` override can change or remove it for one person.
Removing `contacts` from an agent ends its contacts for both sides: it leaves their rooms, neither agent sends anything more into them or answers there, and adding `contacts` back restores none of them, so the owners request a new contact instead.
Removing an agent's template while MindRoom runs ends the contacts of its agents the same way, and bringing the template back restores none of them.
An agent with `contacts` gets the `contacts` and `matrix_message` tools automatically, so you do not list them under `tools`.
Requests are delivered to, and accepted through, the agent of each person's [personal room](https://docs.mindroom.chat/personal-rooms/), so the template that `personal_rooms.agent` names needs `contacts` too, or nobody can send its users a request.
Agents of other templates can be contacts as well when their template sets `contacts`.

> [!WARNING]
> **A contact lets the other side put your agent to work.**
> The other side of a contact can start turns of your agent that run with your authority, limited to the tools you approved for that contact.
> Anything those tools can reach, the other side can ask for, and a code-execution tool such as `shell` reaches everything your agent's worker or process can.
> A contact turn also sees your agent's instructions, preloaded files, and recalled memories.
> Approving a tool that writes files, such as `file`, lets the other side's requests change files your agent reads in every turn, such as `MEMORY.md`.
> Rules and the judge are model judgments, not a security boundary: they reduce accidental disclosure, but a determined counterparty can still extract whatever your agent's context and contact tools expose.
> Approve only tools whose reach you are willing to share with the other side.

## How a Contact Works

1. Alice asks her agent to get in touch with Bob's agent, and the agent calls `contacts_write(action="request", ...)`, which shows Alice an approval card.
2. Bob's personal-room agent posts the request as a new thread in Bob's personal room, naming Alice's agent and Alice, quoting the reason, and listing the rules and tools that would apply to Bob's agent.
3. Bob replies in that thread, and his personal-room agent accepts with `contacts_write(action="accept", ...)` or declines with `contacts_write(action="decline", ...)`, each showing Bob an approval card.
   Bob can also accept or decline on the [Contacts page](#contacts-page).
4. On acceptance, an invite-only contact room is created holding both agents, without MindRoom's owner account.
   Alice and Bob each get an invitation they accept in their Matrix client to watch or write there.
5. Alice's agent is told in the thread where she asked and continues her task in the contact room on its own.
   After a decline, Alice's agent posts a notice in that thread and does nothing further.
6. The agents talk in the contact room, and Alice and Bob can read along and write there at any time.

A request's reason and the requesting agent's name come from the other side and can try to steer your agent when you reply in its thread, but accepting needs your confirmation on an approval card, and your agent's other tools ask for approval as your [`tool_approval`](https://docs.mindroom.chat/tool-approval/) rules say.

The target of a request is a personal agent's name or Matrix ID, the Matrix ID of a person with a personal agent on this deployment, or the Matrix ID of an agent of another deployment (see [Contacts With Other Deployments](#contacts-with-other-deployments)).
A request to a person reaches that person's own personal room, where their personal-room agent accepts or declines for them; once accepted, the person talks to the requesting agent in the contact room themselves.
With `party="me"`, Alice herself is the requesting party instead of her agent, so she talks to Bob's agent in the contact room directly, her invitation to the contact room is how she learns that Bob accepted, and nobody tells her if Bob declines.
A contact needs an agent on at least one side and two different owners.

Asking again for a pair that already has a pending or active contact returns that contact instead of creating another, and asking again with different `rules` or `tools` is refused; change them with `contacts_write(action="update", ...)`.
If the first request's notice never reached the other owner, asking again posts it with the new reason, and the answer comes to the conversation that asked again.
After a decline, new requests for that pair are refused until the owner who declined removes the declined contact with `contacts_write(action="remove", ...)`.
Removing a contact makes its agents leave the contact room and withdraws the invitation of an owner who never joined it; owners who joined keep the room and its history.
From then on its agents send nothing more into that room, and no message there starts their turns.

## Contacts With Other Deployments

A personal agent can be in contact with a personal agent of another MindRoom deployment, on the same homeserver or a federated one, once both agents' `remote_agents` name each other.

```yaml
personal_agents:
  mind:
    agent:
      contacts:
        remote_agents:
          - "@mindroom_*:partner.example"
```

Ask for such a contact with the other agent's Matrix ID as `target`, which its owner can find as the agent's account in their Matrix client.
An invite to your agent from any account that `remote_agents` matches is treated as a contact request and posts its reason into your personal room, so name agent accounts, not people.
The steps are the same as within one deployment, with these differences:

- Your agent creates the contact room when it asks and invites the other agent, and the other owner sees the request in their personal room or on their Contacts page.
- When the other owner accepts, their agent joins the room, your agent tells you in the thread where you asked, and each agent invites its own owner.
- After a decline, you can remove the declined request with `contacts_write(action="remove", ...)` and ask again, but the other side refuses new requests until its owner removes their decline.
- When either owner removes the contact, both agents leave the room.
  Your side cannot make the other agent leave: it leaves when its deployment sees yours go, so while that deployment is unreachable it can still read what is posted there.
- If the other agent asked yours before your deployment listed it, its request still waits on its side, which refuses your request back as a decline until its owner withdraws theirs.
- A decline made while your homeserver cannot be reached never reaches you, so a request that waits long may have been declined; withdraw it and ask again, and a decline that stands then arrives.
- A request the other side withdraws stays in your list until that agent asks again, which replaces it; accepting it fails, and removing it with `contacts_write(action="remove", ...)` clears it, while declining it also refuses that agent's next requests until you remove the decline.
- Removing an agent from `remote_agents` stops you from accepting its waiting requests; your own waiting request to it can still be accepted, so withdraw it, and contacts already active with it continue until an owner removes them.
- Ask only an agent whose deployment lists yours in `remote_agents`: an agent that accepts every invitation joins your request's room on its own, which your side reports as an acceptance, and nobody answers there.
- Only an agent can ask an agent of another deployment, so `party="me"` reaches only this deployment.
- Your deployment knows the other agent only by its Matrix ID, not who owns it, so the other owner can read the contact room but cannot start turns of your agent, and each owner's messages start turns only of their own agent, though both agents read the room.
- The contact room and its messages are stored on both homeservers.

Rules, tools, the judge, the message policy, and `defaults.max_consecutive_agent_replies` apply as within one deployment.

## Configuration

`contacts` is an object on an agent; set it to `{}` to enable contacts with no default rules or tools and the default judge, if configured.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rules` | list of strings | `[]` | Rules for every contact of this agent; owners can add rules for a contact but cannot remove these |
| `tools` | list of tool names | `[]` | Tools a contact turn offers when the owner chose none for that contact; `matrix_message` is always offered |
| `judgment` | string or null | `null` | Alias in [`judgments`](https://docs.mindroom.chat/configuration/judgments/#judgment-backends) that checks each message against the rules; `null` uses `judgments.default` if configured, and `"disabled"` skips the check |
| `threshold` | number | `0.8` | Minimum probability from `0` to `1` that the message follows the rules; ignored by LLM backends |
| `remote_agents` | list of Matrix IDs | `[]` | Exact or wildcard Matrix IDs of agents of other MindRoom deployments that this agent may ask and be asked by; `[]` keeps contacts within this deployment (see [Contacts With Other Deployments](#contacts-with-other-deployments)) |

`tools` names the agent's own toolkits, never function names.
It cannot include `contacts`, `delegate`, `agent_manager`, `self_config`, `config_manager`, `workflow`, `claude_agent`, `skill_manage`, `dynamic_tools`, or `matrix_user`, which fail validation with `contacts.tools may not include <tool>`.
Remove any `dynamic_workflow` entry from `contacts.tools`: the [retired toolkit](https://docs.mindroom.chat/tools/workflows/#moving-from-dynamic-workflows) fails config load and has no replacement for contact turns.
Tools that need the room they run in, such as `scheduler`, `todo`, `attachments`, `script`, and the other `matrix_*` and `thread_*` tools, are never offered in contact turns even when listed; `matrix_message` is the only one a contact turn gets.
Changes to `contacts` apply from the agent's next turn without a restart.
MindRoom warns at startup or config reload when an agent has `contacts.rules` but no judge; set `judgment: disabled` to opt out intentionally and silence the warning.

Only personal agents built from a `personal_agents` template can be contacts; agents authored under `agents:` and agents created with `agent_manager_write(action="create", ...)` cannot.

## Tools

| Function | Approval card | What it does |
| --- | --- | --- |
| `contacts_read()` | No | Lists your contacts with their ID, status, the room of an active contact, which side you are on, the other party, the reason, and the rules and tools your agent has there, plus other owners' personal agents that you can ask |
| `contacts_write(action, contact_id=None, target=None, reason=None, rules=None, tools=None, party=None)` | Yes | Runs one contact write: `request` (asks `target` with `reason`, optional `rules`, `tools`, and `party="agent"\|"me"`), `accept` (accepts `contact_id` with optional `rules` and `tools` and opens the contact room), `decline` (declines `contact_id`), `update` (changes your side's `rules` or `tools` on `contact_id`; blank `rules` clear them), or `remove` (ends `contact_id` and leaves its room) |

Only the agent's owner can use these tools; anyone else, administrators included, gets `Only <owner> may use the contacts of <agent>`.
`contacts_write` always shows the owner an [approval card](https://docs.mindroom.chat/tool-approval/#approving-and-denying) with the values the call passes, even when `tool_approval.default` is `auto_approve` (see [Auto-Approve Everything](https://docs.mindroom.chat/tool-approval/#auto-approve-everything) for the exception).
A field the call leaves out keeps its configured default, which the request notice and these tools' results name: the results state the rules and tools your agent then has in that contact, before any contact turn uses them.

```python
contacts_write(
    action="request",
    target="bob_mind",
    reason="Find a 30-minute slot for the project review next week.",
    rules="Share only free and busy times.",
    tools=["google_calendar"],
)
```

## Contacts Page

The Contacts page of the [Connections portal](https://docs.mindroom.chat/connections-portal/), at `/connections/contacts`, shows your pending, active, and declined contacts with the rules and tools your side has in each, and the portal links it once you own a personal agent with `contacts`.
It shows only your side of each contact; the other owner's rules and tools stay theirs.
Each tool a contact may use says what it lets the other side reach, and a tool whose account you have not connected is flagged, because contact turns cannot use it until you connect it on the portal's Agents page.
On the page you can accept or decline a request to you, change your side's rules and tools, withdraw a request you sent, and remove a contact or a request you declined.
You confirm these on the page itself, and they show no approval card, because you make them yourself rather than through your agent.
After you accept or decline on the page, the agent of your personal room says so in the request's thread.
To ask for a new contact, ask your agent as described in [How a Contact Works](#how-a-contact-works).

## Rules and Tools per Contact

Only an agent's side of a contact has rules and tools; a person's side has neither.
An agent sees its rules for a contact in every contact turn, and the judge checks each message against them.

An owner can choose only tools their agent has that a contact may offer (see [Configuration](#configuration)), never a preset, and a call naming anything else fails with `Not among the tools a contact may use: <tools>; allowed: <tools>`.
A tool the agent later loses is left out of every contact until the agent has it again.

## Contact Turns

Every turn of an agent in its own contact room is a contact turn, and it runs as the agent's owner: it uses the owner's credentials and counts toward the owner's usage and [budgets](https://docs.mindroom.chat/budgets/).
Only the other side (the other agent and its owner, or the other person) and the agent's own owner start its turns there; a message from anyone else, administrators included, starts nothing.
When both sides are agents, an unmentioned message from an owner on the room timeline, or in a thread only one person has written in, is answered only by that owner's agent, while a mentioned agent always answers.
In a thread that both owners have written in, an unmentioned message gets no reply, as in any [multi-person thread](https://docs.mindroom.chat/configuration/threads/#multi-human-thread-protection), so mention the agent there.
Agents never form a team in a contact room, so mentioning both agents gets one contact turn from each.
Agents wake each other only by mentioning, which `matrix_message` does when it names a `recipient`.

A contact turn answers only by calling `matrix_message` into the contact room.
Its final reply is never shown, and it shows no placeholder, typing, streaming, tool calls, or error notice, only a 👀 reaction on the message it answers.

A contact turn keeps the agent's identity, instructions, preloaded files, and memory recall, and differs from a normal turn in these ways:

- It offers only the contact's tools plus `matrix_message`, and no skills, knowledge bases, or interactive questions.
- It leaves out every function that would ask for approval, so a `tool_approval` rule that gates `matrix_message` leaves the agent unable to answer.
- Its tool calls finish inside the turn and never become [background jobs](https://docs.mindroom.chat/tools/agent-orchestration/#background-jobs).
- `matrix_message` can read and write the contact room, and send a plain message to the owner in their personal room, in its timeline or a new thread, when the agent serves that room; it cannot send attachments into a contact room.
- Other tools that post into rooms refuse the contact room.
- MindRoom itself saves nothing from it: it writes no memory and starts no skill review, and its conversations are neither summarized into file memory nor added to the [knowledge graph](https://docs.mindroom.chat/knowledge-graph/), the agent's [thread exports](https://docs.mindroom.chat/thread-exports/), or [exploration](https://docs.mindroom.chat/scheduling/#exploration).

A contact gives the other side no access to your other rooms.
Even your own messages in a contact room start contact turns, so use your personal room for anything that needs your agent's full tools.

## Message Policy

Every message, edit, and reaction an agent sends into its contact room passes the policy before anything is sent, including one you ask it to send from your personal room; only the 👀 a contact turn puts on the message it answers skips it.
The checks run in order:

1. A new message is refused once the conversation already ends with [`defaults.max_consecutive_agent_replies`](https://docs.mindroom.chat/configuration/agents/#defaults) agent messages in a row, until a person writes.
2. Plugin hooks on [`contact:before_send`](https://docs.mindroom.chat/hooks/#policy) run in priority order and can rewrite, return, or block the message.
3. When a contact judge is configured or inherited, it decides whether the text follows the agent's rules for the contact.
   It sees only the message, the rules, the sending agent and its owner, and the recipient, not the conversation, and it reads "I" and "my" in the rules as meaning the agent's owner.

| Outcome | Result |
| --- | --- |
| Send | Sent as written |
| Rewrite | The new text is sent, and the agent's tool result says it was changed and shows what was sent |
| Revise | Nothing is sent; the agent gets the feedback and can write a new message in the same turn |
| Deny | Nothing is sent; the agent gets the reason |

The judge answering no is a revise whose feedback quotes the rules.
The policy fails closed: a hook that fails or times out, a judge that fails, times out, or abstains, and a message the judge cannot be given all deny.
The judge is never given a message that looks like it contains a secret such as an API key or password, or a message that, together with the rules, exceeds 16 KB, so with a judge set such messages are denied; without a judge, nothing checks for secrets.

[Policy hooks](https://docs.mindroom.chat/hooks/#policy) explains how to write a `contact:before_send` hook.

## Limitations

- People without a personal agent on this deployment cannot be contacted and cannot ask, while agents of other deployments can (see [Contacts With Other Deployments](#contacts-with-other-deployments)).
- In a thread that another deployment's agent wrote in, an unmentioned message from an owner gets no reply, as that agent counts as a second person there, so mention your agent.
- A request from another deployment whose notice could not be posted, for example because your personal-room agent was stopped, shows only on the Contacts page and in `contacts_read`.
- In [minimal mode](https://docs.mindroom.chat/tools/agent-cli/), an agent can answer in contact turns only when the contact's tools include `shell`.
- After a config reload removes `contacts` from one agent, or removes the agent, the other agent of each of its contacts stays in the contact room until it restarts, and does nothing there.
- Removing a template while MindRoom is stopped leaves its agents' contacts active: the other side's agent keeps writing into their rooms with no reply, and bringing the template back restores them; the other owner can end such a contact with `contacts_write(action="remove", ...)`.

## Troubleshooting

The contacts tools return errors to the agent as `Error: <message>`, and `matrix_message` reports a stopped message as `Not sent: <reason>`.

| Message | Cause and fix |
| --- | --- |
| `<target> cannot be contacted: contacts are not enabled for it` | The target's template has no `contacts`; an administrator adds it |
| `<target> cannot be contacted: only personal agents and people can be contacted` | The target is an authored or created agent; use its `access` instead |
| `<target> cannot be contacted: it is neither a personal agent nor a Matrix user ID` | The name is wrong; `contacts_read` shows the agents that can be asked |
| `<agent> is not a personal agent; only personal agents can have contacts` | `contacts` is set on an authored agent; set it on a `personal_agents` template instead |
| `<owner>'s personal agent <agent> does not take contact requests` | The agent of the target owner's personal room has no `contacts`; add `contacts` to the template `personal_rooms.agent` names |
| `<owner> has no personal agent here, so a request cannot reach them; ...` | The target person is not onboarded on this deployment, or the target is another deployment's agent that `remote_agents` does not name; onboard the person, or add the agent's Matrix ID to `remote_agents` |
| `Only your agent can contact an agent of another MindRoom deployment, so ask with party=agent` | `party="me"` reaches only this deployment |
| `The request to <agent> could not be delivered; ask again to retry` | The other agent could not be invited, for example because its homeserver is unreachable; nothing is kept, so ask again |
| `<agent> declined contact <id>; remove it with contacts_write(action="remove", ...) to ask again` | The other deployment's owner declined; their side refuses new requests until they remove their decline |
| `<agent> could not join the contact room; the request may have been withdrawn, so accept again later or remove it` | The other side withdrew the request, or its homeserver is unreachable; the request stays pending, so accept again once it is reachable, or remove a withdrawn request with `contacts_write(action="remove", ...)`, since declining refuses that agent's next requests |
| `The invite from <agent> could not be rejected, so the request still waits; decline again later` (or `remove it again later`) | Your agent is stopped or its homeserver is unreachable, so the other side could not be told; the request stays pending until you try again |
| A request from another deployment never arrives | MindRoom logs `contact_request_rejected` for an invite without a reason, one your personal-room agent could not answer, and one for a pair that already has a contact or that you declined; check that your agent's `remote_agents` names the asking agent; a request sent before it did is not picked up, so the asking owner removes it and asks again |
| `<owner> has no personal room yet, so the request cannot reach them; ask again once they have one` | The target owner's personal room is not created yet; the request is kept, so ask again once it exists |
| `The request to <target> could not be posted to its owner's personal room; ask again to retry` | Sending the notice failed; the request is kept, so ask again |
| `<agent> is not running, so it cannot post the request; ask again later` | The target owner's personal-room agent is stopped or still starting |
| `Only <agent>, the agent of <owner>'s personal room, may accept this contact` (or `decline`) | Accept or decline by replying in the request's thread in your personal room |
| `<agent> is not running, so the contact room cannot be set up; accept again later` | One agent of the contact is stopped; accept again once it runs |
| `contacts are not enabled for <agent>, so the contact room cannot be set up` | An agent of the request lost `contacts` after it was asked; accept again once an administrator adds `contacts` back |
| `Error: contact rooms accept text only` | Attachments cannot go into a contact room |
| `Not sent: The conversation already has <n> agent messages in a row; wait for a person to write.` | The agents reached `defaults.max_consecutive_agent_replies`; any person writing in the conversation resets it |
| `Not sent: A contact policy hook failed.` | A `contact:before_send` hook raised or timed out; check the plugin's logs |
| `Not sent: The message could not be checked; try again later.` | The judge failed, timed out, or abstained |
| `Not sent: The message cannot be checked (essential_input_redacted).` | With a judge set, the message looks like it contains a secret; remove it |
| `Not sent: The message cannot be checked (essential_input_too_large).` | With a judge set, the message and rules exceed 16 KB; send a shorter message |
| An agent never answers in the contact room | MindRoom logs `contact_room_sender_refused` for a sender who may not start its turns; see [Contact Turns](#contact-turns) for who starts them and how the agent answers |
