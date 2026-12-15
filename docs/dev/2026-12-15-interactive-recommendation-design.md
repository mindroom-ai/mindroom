# Recommended answers to interactive questions

An agent can suggest one choice without answering for the user. Today the agent has to put advice in prose or a label, which clients cannot reliably distinguish from the answer itself. Keep reasoning in the reply and add an optional hint to the existing question, not another approval or polling protocol.

## Contract

The agent may put `"recommended": true` on one option in its `interactive` block. For example:

```json
{"question":"Which format should I export?","options":[{"emoji":"📄","label":"PDF","value":"pdf"},{"emoji":"📊","label":"Spreadsheet","value":"xlsx","recommended":true}]}
```

For that example the backend adds `"recommended_key":"📊"` inside `io.mindroom.interactive`. This is the exact reaction key, not the value, label, ordinal or position. Emit it only for one unambiguous, retained choice. Missing, malformed or ambiguous advice must not choose a default or invalidate the question. Preserve the hint through frozen delivery and edits, within the existing size budget. If only the hint would overflow the budget, omit it. Keep text, order, answer handling and registration unchanged. Old clients ignore the addition; new clients must accept old prompts.

## Presentation and checks

Chat checks the hint against the displayed options of that revision. Mark the suggested action distinctly and accessibly on the unanswered card. Allow a platform shortcut only with an unambiguous active question, never instead of sending a draft or approving a tool. If several questions are visible in the active pane, require explicit card focus rather than guessing. Clicking or using the shortcut must use the existing reaction path; collapse to the actual answer. Verify omitted, invalid and multiple hints, a non-first recommendation through delivery, and choosing either answer. Check narrow layouts, keyboard conflicts and answered cards. No preference, database migration, automatic acceptance or inference from prose.
