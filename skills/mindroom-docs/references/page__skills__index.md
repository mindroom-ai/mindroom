# Skills

Skills are instruction packs: a `SKILL.md` file with optional supporting files that guide an agent through a task without adding new code capabilities.
This page covers writing, installing, and allowlisting skills, skills agents keep in their own workspace, and opt-in automatic skill learning.

## Skill directory structure

A skill is a directory containing:

```
my-skill/
├── SKILL.md         # Required: instructions; YAML frontmatter is recommended
├── scripts/         # Optional: executable scripts
│   └── audit.sh
└── references/      # Optional: reference documents
    └── examples.md
```

## SKILL.md format

```markdown
---
name: repo-quick-audit
description: Quick repository audit checklist
---

# Repo Quick Audit

1. Check CI status
2. Review open issues
```

| Field | Type | Description |
| --- | --- | --- |
| `name` | string | Unique skill identifier; defaults to the skill directory name |
| `description` | string | Brief summary shown to users and models; defaults to the skill name when omitted or blank |
| `metadata` | mapping or JSON5 string | Optional custom metadata (OpenClaw requirements do not affect loading) |
| `license` | string | Informational only; accepted but not used by the runtime |
| `compatibility` | string | Informational only; accepted but not used by the runtime |
| `allowed-tools` | list | Reserved; accepted but not enforced by the runtime |

A skill without any frontmatter still loads with the name and description fallbacks, but frontmatter gives clearer listings.
Keep each skill focused on one capability, give it a descriptive name such as `code-review`.

Workspace skill frontmatter must not use YAML aliases, `%TAG` directives, or unusually large or deeply nested structures, while bundled, plugin, and `~/.mindroom/skills` skills are parsed like any YAML.
A workspace skill whose frontmatter is not valid YAML, for example because an unquoted `description` contains `: `, or breaks these limits is skipped with a warning.

## Installing and managing skills

Install a user skill at `~/.mindroom/skills/<name>/SKILL.md`, or use the dashboard Skills page to create, view, edit, and delete user skills.
Bundled and plugin-provided skills are visible but read-only in the dashboard.

An agent can use a bundled, plugin, or user skill only after you add its name to the agent's `skills:` allowlist in `config.yaml`:

```yaml
agents:
  developer:
    display_name: Developer
    role: A coding assistant
    model: sonnet
    skills:
      - repo-quick-audit
      - code-review
```

If `skills` is empty or unset, the agent gets no bundled, plugin, or user skills.
Skills in the agent's own workspace load without being listed; see [Workspace skills](#workspace-skills).

## Skill locations and precedence

MindRoom resolves skills for each agent from these locations, in this order:

1. Bundled skills shipped with MindRoom
2. Plugin-provided skill directories (see [Plugins](https://docs.mindroom.chat/plugins/))
3. User skills: `~/.mindroom/skills/`
4. Agent workspace skills: `<resolved workspace>/skills/`

For agents without `private`, the workspace skills directory is `<storage>/agents/<agent>/workspace/skills/`.
Private instances use `<storage>/private_instances/<scope-directory>/<agent>/<private.root>/skills/`; see [Private Instances](https://docs.mindroom.chat/configuration/agents/#private-instances).

Among installed skills with the same name, user wins over plugin, and plugin wins over bundled.
An installed skill wins over a workspace skill of the same name only if the agent allowlists that installed skill.

## Workspace skills

Workspace skills are available only to the owning agent or private instance.
They do not appear in the dashboard Skills page or the skills API, because those views are not agent-scoped.
Hidden entries such as `.usage.json`, `.history/`, `.archive/`, and `.backups/` are never loaded as skills.
Place each workspace skill in its own folder: `skills/SKILL.md` is not loaded.

Agents never need write access to a global skill root to create skills, so the bundled, plugin, and user roots can stay read-only, for example in container or Kubernetes deployments.
An agent with workspace-rooted file or shell tools can write a skill to `<workspace>/skills/<skill-name>/SKILL.md`, which its file tools address as `skills/<skill-name>/SKILL.md`.
Such agents (unless `skill_manage` is offered) are told how in their system prompt through the `WORKSPACE_SKILL_AUTHORING_PROMPT` built-in prompt, which you can change through [Built-In Prompt Overrides](https://docs.mindroom.chat/configuration/#built-in-prompt-overrides).
A new or edited workspace skill is picked up on the agent's next run without a config change.

Being able to write workspace skills does not make an agent create them.
To have agents save reusable workflows on their own, add that guidance to the agent's instructions, or enable [automatic skill learning](#automatic-skill-learning).

MindRoom loads at most 256 workspace skills per agent, skips a skill whose `SKILL.md` exceeds 1 MiB or whose name exceeds 64 characters, and truncates descriptions to 1,024 characters, logging a warning in each case.
Until the file is fixed, the owning agent's system prompt names each workspace skill refused because of its frontmatter, name, or a conflict with an allowlisted skill, and why.

## Using skills at runtime

The system prompt lists each available skill by name and description.
`skill(name=...)` reads the full `SKILL.md`, including frontmatter, and lists supporting files.
To read a supporting file, pass its skill-relative POSIX path, such as `skill(name="deploy-check", path="references/cloud/rollback.md")` or `skill(name="deploy-check", path="checklist.md")`.
If a listing is truncated, a known path still works.
The tool never executes scripts; use shell if it can reach the directory the skill returns.
A worker cannot directly run scripts from an installed operator skill, but the agent can still read its supporting files with the skill tool.
For binary files, the tool returns metadata, or saves the raw bytes when `mindroom_output_path` is available and provided.

In minimal mode, `mindroom-agent context read skill:<name>` shows the instructions and lists support files.
Use [`mindroom-agent tools call agent.skill`](https://docs.mindroom.chat/tools/agent-cli/#prompt-and-minimal_instructions) to read a supporting file.

Added, removed, or edited `SKILL.md` files take effect on the agent's next request, within about a second.
A workspace skill created during a turn becomes available on the next agent run, not in the same response.

## Automatic skill learning

Automatic skill learning follows the self-improvement loop of [Hermes Agent](https://github.com/NousResearch/hermes-agent).
At the end of a turn with evidence worth reviewing, a background learner can maintain a small library of reusable skills in the agent's workspace and archive inactive learned skills.
It is opt-in for each agent:

```yaml
agents:
  assistant:
    display_name: Assistant
    skill_learning:
      enabled: true
      model: null  # Use the agent's current conversation model
      triage_model: null  # Run the editor directly
      timeout_seconds: 90
      notify: true
      archive_after_days: 30
```

`mindroom config init` and newly provisioned hosted instances enable it for the starter Mind agent; set `agents.<name>.skill_learning.enabled: false` to turn it off.
Reviews incur additional model usage, reported under `kind: skill_learning` in [usage tracking](https://docs.mindroom.chat/usage/#token-usage).
Learned skills are generated from conversation content, so review them before relying on them for sensitive work.

### Settings

All `agents.<name>.skill_learning` fields are optional, and unknown fields are rejected.

| Field | Type | Default | Bounds and behavior |
|---|---|---|---|
| `enabled` | boolean | `false` | Check eligible completed turns for learning signals and offer the `skill_manage` tool. |
| `model` | string or null | `null` | Editor model alias from `models`. With `null`, use the agent's current conversation model without chat-only budget or cheap-model substitutions. |
| `triage_model` | string or null | `null` | Optional model alias for a candidate filter before the editor. With `null`, run the editor directly. |
| `cooldown_seconds` | integer | `1800` | 0–86400 seconds between review attempts in the same conversation. |
| `review_interval` | integer | `10` | Deprecated; accepted for compatibility but ignored. |
| `timeout_seconds` | integer | `90` | 10–900 seconds for the model review, including triage if configured. |
| `max_input_tokens` | integer | `100000` | 4000–600000 editor input tokens across requests, capped at 75% of the model's `context_window` if configured. |
| `max_tool_calls` | integer | `6` | 1–32 editor tool calls per review. |
| `notify` | boolean | `true` | Post an `m.notice` in the conversation when a review changes skills. |
| `archive_after_days` | integer | `30` | 0–3650 days since the last use or creation; edits do not reset inactivity. `0` keeps learned skills indefinitely. |

### When reviews run

Successful standalone agent turns in response to a person check unreviewed conversation evidence. Team turns, contact turns, automations, job follow-ups, and approval resumes do not trigger reviews. A review starts in the background only when the evidence contains a human correction cue, significant tool friction, or a tool error after a successful skill load.

A completed turn that calls `skill_manage` marks the evidence through that turn as handled instead of starting a review.
A review attempt starts a `cooldown_seconds` wait even if it makes no edits, fails, or times out.
If a review is cancelled before editing a skill, it restores the prior cooldown instead of starting a new one.
Unreviewed evidence retains its place during the cooldown; there is no timer that starts a review on its own.

A new turn in the same conversation stops the running review without marking its evidence as reviewed.
Any config reload cancels all running reviews and notices and waits for them to stop, preserving pending evidence for scopes that remain configured.
Cooldowns and review watermarks live in memory per agent or private instance and conversation, not per requester, and reset on process restart.

### What a review sees

A review sends a compact digest of stored conversation evidence, an index of headings and rules from the agent's workspace context files and `MEMORY.md`, and a skill catalog. The digest emphasizes human corrections, failed tools and possible recovery, loaded skills, and final outcomes. Credential redaction is best-effort and runs before evidence is clipped.

If `triage_model` is set, it proposes candidates for the editor to verify.
An invalid result, failure, or `NO_OP` skips the editor.
Both stages use the `memory` purpose for [AI policy](https://docs.mindroom.chat/configuration/#ai-policy-ai_policy).

The reviewer limits MindRoom's tools to `skill` and `skill_manage`, but the configured editor model alias still controls provider-hosted tools such as Gemini Google Search.
Choose an editor alias without hosted search for skill writing, since search can replace function tools.

The editor defaults to no change. It only saves durable standing preferences or workflows, or verified non-obvious local fixes, that are not already covered by standing context or an existing skill. Override the instructions with `SKILL_REVIEW_PROMPT` and `SKILL_TRIAGE_PROMPT` in [built-in prompt overrides](https://docs.mindroom.chat/configuration/#built-in-prompt-overrides).

### The skill_manage tool

Agents with skill learning enabled get a `skill_manage` tool, and the review writes skills with the same tool.
When an agent with skill learning also has active tool search (at least one other deferred toolkit), auto-injected `skill_manage` is automatically deferred behind tool search.
Other agents can list `skill_manage` in `tools` (inline or with `defer: true`) to save skills from chat.
Its actions are `create` a skill from a full `SKILL.md`, `patch` text in `SKILL.md` or a support file, `edit` to replace `SKILL.md`, and `write_file` or `remove_file` for one support file at a skill-relative path such as `checklist.md`, `assets/template.json`, or `references/cloud/rollback.md`.
It cannot delete a skill; unused learned skills are archived, and you remove any skill by deleting its directory.

In chat, `skill_manage` can change any workspace skill, and a skill it creates belongs to the person, not the learner.
Configured bundled, plugin, and user skills are read-only.
Tool approval rules apply to chat calls as to any tool.
`skill_manage` creates and edits skills in their own `skills/<name>/` directories.
A stray `skills/SKILL.md` is refused but does not block loading or editing child skills.

A new skill needs a lowercase hyphenated name matching its directory and a description of at most 60 characters.
Files that contain a likely literal credential are refused with the offending line named: a quoted API key, token, secret, or password of at least 20 characters that does not name an environment variable, a private key header, or a GitHub, OpenAI, Anthropic, AWS, or GitLab token.
This check is a heuristic for common formats, not a guarantee.

### Ownership

The review edits only learned skills, never bundled, plugin, or user skills or workspace skills someone else wrote, and its new skills cannot reuse their names.
Ownership is recorded in `skills/.usage.json`, so a learned skill stays learner-owned when the agent or a person later rewrites it.
Skills the review creates also carry a visible marker in their frontmatter:

```yaml
metadata:
  mindroom:
    learned: true
```

Add this marker to a skill you wrote to hand it to the learner.
Add `pinned: true` under `metadata.mindroom` to any skill to keep the review and archival from ever editing or archiving it.
Private agents learn only from and into the requester's private workspace, and shared agents use `<storage>/agents/<agent>/workspace/skills/`.

### History, archive, and notices

Before `skill_manage` replaces or removes a file, in chat or in a review, it saves the previous version under `skills/.history/<skill>/`, keeping the ten newest versions.
Copy a saved version back to restore it.

Before each review, learned skills with no use or creation for `archive_after_days` days move to `skills/.archive/<skill>--<timestamp>`; nothing is deleted.
Move a directory back to `skills/<skill>/` to restore it.
Archiving a skill forgets its ownership record, and a deleted skill's record is forgotten at the next review, so a skill restored or recreated after that starts a new inactivity period.
A restored learned skill still carries `learned: true` and stays learner-owned; add `pinned: true` to keep the learner from editing or archiving it.
Loading a workspace skill or one of its files through the skill tools counts as a use, also for agents without skill learning.
In minimal mode, reading `mindroom-agent context read skill:<name>` also counts as a use; listing skills does not.
Archival is logged rather than announced, because other conversations may share the workspace.

With `notify: true`, a review that changed skills posts an `m.notice` in the conversation naming those skills, such as ``💾 Skill review: created `deploy-checks` ``.
The notice is also posted when a new response stopped the review after its changes landed, and it is left out of later model context.
Review log lines carry `kind: skill_learning`, so you can filter logs for them.

## Compacting learned skills

After a successful skill review, MindRoom can compact one oversized, unpinned learner-owned skill per workspace every 24 hours, independently of the review cooldown.
Automatic backup timestamps preserve this limit across restarts.
It considers skills actually used in the past 14 days, newest use first, and skips any skill whose evidence would be truncated.
If a skill fails to compact, other eligible skills take priority; a failure specific to the plan only delays retries of that skill with the same editor model.
Automatic compaction uses the review's editor model, logs its result without posting to chat, and keeps up to five text backups per skill under `skills/.backups/auto/`, separate from CLI backups.
Automatic compaction allows up to 600 seconds for planning, or longer if `skill_learning.timeout_seconds` is higher.

Use `mindroom skills compact` to review and shrink oversized learner-owned skills without editing pinned, human-owned, or installed skills.
Start with one skill and inspect the proposed change:

```sh
mindroom skills compact --agent assistant --skill deploy-checks --diff
```

The default is a dry run: it calls the model and reports proposed sizes without changing skill files.
Without `--skill`, the command considers every learner-owned skill in the selected agent's workspace; use `--force` to include skills already within their caps.
For a private agent, pass `--requester` with the Matrix user ID that owns the workspace.
Compaction uses `--model`, then `skill_learning.model`, then the agent's configured model, subject to the `memory` [AI policy](https://docs.mindroom.chat/configuration/#ai-policy-ai_policy).
The evidence budget for the skill, its text support files, and the standing context index scales with the model's context window up to 800,000 characters.
If the preview warns that evidence was truncated, the model may have missed rules; see [the compaction flags](https://docs.mindroom.chat/cli/#skills-compact) before applying.

To rewrite the skill, stop the instance or ensure nothing else is editing the workspace, then add `--apply`.
This generates a fresh proposal, removes obsolete text support files, and leaves the skill's usage history unchanged.
Opaque assets stay unchanged and count toward the skill's byte and support-file caps.
Symlinks and other special files stay in place and cannot be used as replacement paths.
To restore the original text, copy the files from the printed backup into the existing skill directory and remove any files compaction added; the backup does not contain the whole skill.
