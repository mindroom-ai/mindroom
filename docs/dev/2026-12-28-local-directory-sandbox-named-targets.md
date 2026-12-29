# Local directory sandboxes for named subagents

Extend the Linux Bubblewrap directory sandbox from #5468 to configured named delegates so a caller can explicitly share one project without giving the child the caller's workspace or tools.
Both the caller and target must independently have unrestricted, unsandboxed local shell authority without a shell approval gate, but neither needs permission to delegate to itself.
Ordinary delegation still decides the allowed target, requester, depth, model, and storage binding, and the shell launch rechecks live authorization.

Relative mounts resolve against the caller's workspace, not the target's.
Only the caller's workspace qualifies for the workspace exception to the hidden-storage block; a target workspace inside hidden storage does not qualify merely because that agent was named.
The child uses the named target's configured model and AI trust zone, as in #5461, and gets only the confined shell.
An explicit `mount_dir` intentionally shares the selected directory, including files it contains, without changing #5461's rules for inheriting attachments registered by the caller's turn.

Confinement limits what the specialist can do, not who it is: a named child keeps the configured subagent identity template and the target's role and instructions, while a self-copy keeps its existing prompt and caller-authored persona behavior.
Sandbox limits take precedence over any assumptions in the role or instructions about tools, workspace context, skills, or memory.
Text resolved by the operator's configuration, including `!include_text`, is prompt input rather than a runtime file read, and does not grant access to other files or ambient context.

This applies only to the non-Kubernetes Linux primary's Bubblewrap subagent mode.
Kubernetes dedicated workers, off-cluster scratch workers, other worker backends, and macOS Seatbelt do not gain named directory mounts.
