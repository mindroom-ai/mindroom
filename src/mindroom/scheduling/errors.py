"""The failure a scheduling operation reports, which each surface renders in its own way.

Chat commands prefix the reason with ❌, the scheduler tool fails its call with it, and the schedules API maps it to
an HTTP status, so no caller reads success or failure from the wording.
"""

__all__ = [
    "ScheduledTaskInvalidLegacyError",
    "ScheduledTaskNotFoundError",
    "ScheduledTaskStateReadError",
    "ScheduledTaskStateRefusedError",
    "ScheduledTaskStorageError",
    "ScheduledTaskUpgradePendingError",
    "SchedulingError",
    "refused_for_power",
]


class SchedulingError(Exception):
    """A scheduling operation that did not happen; its text is the reason shown to whoever asked."""


class ScheduledTaskNotFoundError(SchedulingError):
    """The task an operation names is not stored in the room."""

    def __init__(self, task_id: str) -> None:
        super().__init__(f"Task `{task_id}` not found.")


class ScheduledTaskUpgradePendingError(SchedulingError):
    """A pending legacy task cannot be mutated until its slot is available."""

    def __init__(self, task_id: str) -> None:
        super().__init__(f"Task `{task_id}` is still pending a schedule upgrade and was not changed. Try again later.")


class ScheduledTaskInvalidLegacyError(SchedulingError):
    """A trusted legacy source exists but needs repair before it can be upgraded."""

    def __init__(self, task_id: str) -> None:
        super().__init__(f"Task `{task_id}` has an invalid legacy source and was not changed; repair is required.")


class ScheduledTaskStorageError(SchedulingError):
    """Reading or writing a task's room state, or withdrawing its call approval, failed; a retry may succeed."""


class ScheduledTaskStateReadError(ScheduledTaskStorageError):
    """A scheduled-task state read failed without proving the task absent."""


class ScheduledTaskStateRefusedError(ScheduledTaskStorageError):
    """The room refused a task's state for lack of power; its text is the whole answer to whoever asked."""


def refused_for_power(error: BaseException | None) -> ScheduledTaskStateRefusedError | None:
    """Return the power refusal behind a scheduling failure, through the operations that wrapped it."""
    while error is not None and not isinstance(error, ScheduledTaskStateRefusedError):
        error = error.__cause__
    return error
