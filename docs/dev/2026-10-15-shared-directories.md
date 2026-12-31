# Shared Directories Between Agents

Design record for letting an agent create a directory, invite other agents, and have them use it from their own dedicated workers.

## Goal

An agent on dedicated Docker or Kubernetes workers creates a directory, writes into it from its worker, and invites other agents, who read it, or edit it too, from their own workers.
The worker boundary between agents must not weaken for anything else.

## Decisions and assumptions

- Invited agents only read unless the owner gives them write access (added 2026-12-31).
  The first version had the owner as its single writer to avoid concurrent-edit semantics, which kept two agents from working in one directory.
  Concurrent edits are not coordinated: the last write wins, as for two processes in one workspace, because locks would not bind `shell`.
- Writers are recorded in a `writers` list beside `members`, and a pending invitation's access beside its other fields, so an older image treats every member as read-only; its next change to the ledger drops the write access.
- Only the owner invites and changes access, so a writer cannot widen who reaches the directory.
  An access change to a member needs no new acceptance: acceptance protects the invited agent from an unwanted directory, which it already accepted.
  Write access does give the member's worker a place to write its data back to the owner, which the security posture page states.
- A shared directory belongs to an agent, not to a requester, matching how a non-private agent's workspace is already shared by all of its requesters.
- Private agents can neither own nor join a directory, because their data is per requester while a member's worker may serve every requester.
- An invitation from a requester with access to the invited agent applies at once, matching the rule that a mentioned entity acts for the requesting human.
  Any other invitation waits until a user who may use the invited agent accepts it through that agent, so people whose agents only they may use can still share with each other.
  A pending invitation is recorded beside the record's `members`, which is all an older image reads, so an older image ignores it instead of granting access; its next change to the ledger drops it.
  The invited agent's prompt names a pending invitation by owner, directory name, and offered access only, so the agent can ask its user, and nothing is mounted before the accept.
  An agent holds at most 10 pending invitations, which keeps that prompt line short; who asked and when stay in `list_shared_directories`.
- Membership changes recreate the affected workers, because neither Docker nor Kubernetes adds a mount to a running container.
- The tool reports the path the agent's code tools see, which differs between the primary and a dedicated worker because workers mount storage at their own mount path.
- Deleting a directory empties it instead of removing it.
  Docker bind mounts and Kubernetes `subPath` mounts keep pointing at a removed directory, so a directory created again under the same name before a worker's next call would stay invisible to that worker; reusing the same directory keeps every existing mount current.

## Approaches considered

### Per-directory mounts from a primary-owned ledger (chosen)

Data lives at `shared_directories/<owner>/<name>/` and membership in a ledger below `tracking/`, and each dedicated worker mounts every directory its agents own or may write (read-write) or only read (read-only), like read-only knowledge mounts.
Each directory is its own mount whose parent directories no dedicated worker can write, so per-directory access holds against worker code, and existing drift detection recreates workers when their mounts change.

### Directories declared in `config.yaml`

A `shared_directories:` section edited through the validated config write path would reuse hot reload and be operator-visible.
Rejected because agent config writes require a platform administrator and a human confirmation, so ordinary users could not share, and because runtime collaboration state does not belong in authored config.

### One common volume for all participating agents

A single mounted `shared/` directory avoids restarts after the first mount.
Rejected because it has no per-directory access, so an invitation would mean nothing.

### Rejected variants

- **Directory inside the owner's workspace.**
  Worker code writes that workspace, so it could swap the folder for a link between the primary's check and the container runtime's mount; Kubernetes `subPath` resolution and Docker bind sources both follow links within reach, which would mount credentials or another agent's workspace into a member.
- **Owner mounts all of `shared_directories/<owner>/` writable to avoid a restart on create.**
  The same link swap at `<name>` before a member's worker starts.
- **Mount propagation into running workers.**
  Kubernetes supports it only for `hostPath` volumes and Docker only with host-side mounting, neither of which the worker backends use.
- **Mount targets nested inside each member's workspace.**
  Primary-process tools would see an empty placeholder at that path instead of the files, and placeholders would accumulate in workspaces.
- **Teaching every `file` and `coding` helper about several roots.**
  A path inside a shared directory is instead handed to a copy of the toolkit rooted there, so the existing single-root confinement applies unchanged.

## Constraints

- The `static_runner` sidecar can write `shared_directories/`, so it mounts every directory and keeps none apart, consistent with it already seeing every agent's state; the charts never combine it with dedicated workers, whose mount sources it could otherwise redirect.
- Primary-process `file` and `coding` reach shared directories only when no worker is configured.
  Worker code writes shared directories, the sidecar can even replace an owner directory with a link, and these tools list and search by path after checking it, so a swapped entry, or a share named after a primary-only directory such as `tracking`, would lead a primary path tool into primary-only storage.
  Agents that keep `file` or `coding` in the primary beside workers read shared directories with their worker tools instead.
- In a worker, the share roots `file` and `coding` accept are the directories mounted there, because the worker cannot read the primary-only ledger.

## Limitations and open questions

- A removed or downgraded member's running worker keeps its old access until its next tool call recreates it.
  Because deletion keeps the directory itself, a former writer's background process can also leave files in a deleted directory, which appear when the owner creates it again under the same name.
- A writer can remove its own and every other agent's permission on the directory with `chmod`, since all workers run as one user; an operator then has to restore the mode.
- Directories of an agent removed from config stay on disk and in the ledger, and nothing cleans them up.
- Teams as members, private agents, and quotas are not implemented.
- Primary-process path tools such as `attachments` cannot read shared directories, so agents copy files into their workspace first.
