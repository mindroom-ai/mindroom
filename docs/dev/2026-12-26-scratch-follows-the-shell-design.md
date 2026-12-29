# Auxiliary scratch follows the shell

## Rule

Beside a Docker primary, any supported run that can use the agent's trusted local shell can also use `run_worker_command` in auxiliary scratch.
That includes direct replies, job follow-ups, subagents at any depth, workflow agents and workflow shell steps, relays, and scheduled or triggered turns.

## Why

Today auxiliary scratch needs a live top-level reply to one direct human Matrix author.
The same agent already has a local shell with network access in the refused runs, so the refusal protects little and keeps test and build jobs on the primary's machine.

## What still decides access

- The operator's opt-in: `MINDROOM_SCRATCH_WORKER_BACKEND`, `named_workers` above zero, `worker_tools: []`, and `defaults.allow_shell_without_worker`.
- The live tool grant, rechecked before and after worker startup, so revoked tools, turn restrictions, approvals and narrowed subagent tools still apply.
- The `named_workers` limit, counted per requester and agent across all of their runs.
- Worker size, idle expiry and maximum age.

The primary runs no check on who wrote the message.

## Workers start empty, and sending more is explicit

Nothing from the primary is copied to a worker by default: no workspace, credentials, Agent Keys or environment.
A call can name workspace files in `inputs`, including hidden files such as `.env`.
A call can name environment variables to pass, so a credential does not have to be written into the command, where it would be logged.
This is a default, not a security boundary: a run with a shell can put any text it can read into a command.

## Ownership

Workers belong to the run that started them and are retired when that run ends, is cancelled, or the primary shuts down.
A child or workflow does not lose its workers because the reply that started it ended.
Two sibling runs can use the same worker name without sharing a worker.

## Not included

- Named workers in background scripts; workflow shell steps are supported.
- Durable spend budgets, extra per-child limits, and per-launch opt-in flags.
- Moving ordinary `run_shell_command` calls to scratch.
- Automatic copying of a workspace or credentials.
