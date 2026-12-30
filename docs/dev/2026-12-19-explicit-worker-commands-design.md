# Explicit worker commands

## Why separate the tools?

An ordinary command should not require the model to choose a computer or understand how to start one.
Putting placement on `run_shell_command` makes that decision part of every call, while a CLI-only interface makes discovery and structured approval harder.
Use one shell toolkit and one execution path, with a separate, discoverable `run_worker_command` for agents that can name workers.
Keep ordinary execution in its configured place, including when that place is itself a worker.
Never infer placement from command text or ignore obsolete placement arguments.

## Authority and discovery

Use the existing capability and tool filters before advertising remote execution, and defer the worker function independently of an eager shell wherever tool search is available.
Preserve the registered shell identity and check existing shell approval requirements as well as worker-specific policy.
An ordinary shell grant must not silently authorize a separately gated worker call.
The streaming CLI is another client of this operation, not a second permission or execution path.
Retain the live requester and grant checks around provisioning, including the direct-human-only boundary for auxiliary scratch.
Preserve durable workflow shell placement and replay separately from the model-facing schema change.

## What a worker name means

The named fleet owns first admission, reuse, resource limits, cancellation and retirement.
A new optional environment selects software independently of compute size, never from an image reference supplied by a caller.
Operators define aliases and short public descriptions for compatible, digest-pinned runner images alongside the Kubernetes resource profiles.
Only aliases and descriptions belong in discovery.
Lock the effective environment with the other placement choices and reject conflicts rather than replacing a live worker or silently changing software.
Approval must not survive a change to the selected image or isolation mode.
An omitted environment on a fresh worker uses the normal image.

## Explicit files, not synchronization

Keep ordinary workspace-backed workers and their existing sandbox and mount choices.
An alternate image or explicit file transfer requires an isolated worker without mounts, not access to a credential-bearing workspace.
Such a worker starts empty but can retain files across commands within its existing lifetime.
The caller names individual input and output files relative to the authorized agent workspace and the worker workspace, not the command directory.
Use the same relative names on each side, including for uncommitted files, without interpreting archives, expanding globs or walking directories.
Keep the streaming CLI available for large data and custom pipelines.

Follow the [primary trust boundary](../architecture/security-posture.md) even when an operator trusts the ordinary shell.
Bind primary operations to the requesting workspace, reject hidden components and traversal, and use descriptor-relative regular-file operations without following links.
Do not introduce a primary file lock, broad host access, an implicit attachment grant or a credential mirror.
Bound each direction by the existing inline media envelope's count, per-file and aggregate size limits, checking before allocation where possible.
Stage inputs before execution and validate the entire requested output set after successful completion, without interpreting worker-returned names as primary destinations.
Publish each output atomically without replacement and report any partial publication rather than promising a multi-file transaction.
Transfer failure must be visible even after a successful command exit and must not cause a replay.
Keep file bytes out of tool arguments, traces and command streams.

## Delivery and evidence

Test the split and stale-call refusal before adding environment selection and file exchange to the same dispatch.
Exercise approvals, revocation, reuse, hostile file responses, cancellation and byte-exact CLI pipes as well as the ordinary route.
A real model should run an ordinary command without placement, then discover a worker, run software supplied by a selected image, and bring back only the requested result.
No project-specific runtime, scheduler or automatic offloading is needed.
