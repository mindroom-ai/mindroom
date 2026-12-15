> Workflows — Fan-out & parallel edits. Public page: https://docs.mindroom.chat/tools/workflows/ · Task map: `page__tools__workflows__index.md`


## Fan-Out

```python
from mindroom.workflow import PartialFailure, agent, foreach, parallel

def main(args):
    try:
        notes = foreach(args["topics"], lambda topic: agent(f"Research {topic}. Cite sources."))
    except PartialFailure as failure:
        notes = failure.ok
    summary, critique = parallel([
        lambda: agent("Summarize these notes:\n\n" + "\n\n".join(notes)),
        lambda: agent("List what these notes leave open:\n\n" + "\n\n".join(notes)),
    ])
    return summary + "\n\nOpen points:\n" + critique
```

- `foreach(items, fn)` calls `fn(item)` for every item in parallel and returns the results in the order of the items.
- `parallel(fn1, fn2)` and `parallel([fn1, fn2])` call zero-argument functions in parallel and return results in the order of the functions.
  Use `parallel(fn1)` for a single function.
  For a loop over items use `foreach`: `parallel([lambda: agent(p) for p in prompts])` is refused with `These functions capture the same loop variable, so each would see its last value. Use foreach(prompts, lambda p: agent(p)).`
  `parallel([agent(a), agent(b)])` is refused with `parallel() takes functions. Write parallel([lambda: agent(a), lambda: agent(b)]) or use foreach(items, fn).`
- A function may make several calls, one after the other, and may itself call `foreach` or `parallel`.
- There is no limit on the number of items.
  The run's `max_concurrent`, 16 unless `workflow_write(action="start", ...)` was given another number, is how many agent and tool calls of the run work at the same time; the others wait `queued` and start in the order they were made.
  A call that waits for an approval keeps its concurrency place until it finishes, so queued calls wait for a free place.
  A queued call has started nothing: when the run is cancelled it never starts, and after a restart the next attempt runs it.
  An agent that kept working over a restart goes on at once, so for that time the run may work on more calls than its limit.
  `foreach(items, fn, max_concurrent=4)` and `parallel(fns, max_concurrent=4)` hold one fan-out to fewer.
  The script itself works on at most 256 items of one fan-out at a time, whatever the limit.
- When calls fail, the others still finish, and then the fan-out raises `PartialFailure`.
  Its `.ok` holds the results that succeeded, in input order.
  `.results` has one entry per position, with `None` where the call failed; since `None` can also be a successful result, check `i in e.errors` to identify failures.
  `.errors` is a `dict[int, BaseException]` keyed by 0-based position for failures only; iterate `for i, exc in e.errors.items()`, not `zip(e.items, e.errors)`.
  `.items` is the original `foreach()` input list in input order, including failed positions, or `None` for `parallel()`.
  Its message names the failures, for example `2 of 5 calls failed: [1] AgentError(failed): ...; [3] KeyError: 'x'`.
  A `PartialFailure` that the script does not catch fails the run.
- An exception of the script's own code inside a function, such as a `KeyError`, fails only that item, and the run shows it as a failed call of kind `error` where it happened.
- A run that completed although calls failed says so in the first line of its report: `3 calls failed, handled by script (n4, n9, n12); workflow_read(action="get", run_id=..., nodes="failed") shows them.`

On a resume each item is matched by its value, not by its position, so adding, removing, or reordering items reuses the saved calls of the items that stayed.
Of two equal items the first and the second are told apart by their order.
An item that is not a JSON value, such as an object of the script's own class, is matched by its position.
The functions of `parallel` are matched by position.
An item whose calls all completed is not run again, and one whose call failed before it started any tool is: such an agent in a fan-out of 500 reruns that one agent.
What follows the fan-out in the script then runs again too, because it may depend on the item that ran again.

### Agents That Edit The Same Repository

Agents that run in parallel share the agent's workspace, so two of them editing one checkout would overwrite each other.
Give each item its own git worktree and branch, and merge the branches in one step afterwards.

```python
def fix(issue):
    path = f"../wt-{issue['id']}"
    shell(f"git worktree add {path} -b fix/{issue['id']}")
    agent(f"Work only in {path}. Fix and commit: {issue['text']}")
    return f"fix/{issue['id']}"

def main(args):
    branches = foreach(args["issues"], fix)
    return agent(f"Merge these branches into the current branch one by one and resolve conflicts: {branches}")
```

`agent(..., dedicated_worker=True)` gives an agent its own container when files outside git must not collide either.
