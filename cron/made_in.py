"""The chat platform a scheduled job was made in (``made_in`` in its record).

``create_job`` stores it itself, from the session or the slash command that creates the job: it is no argument, and
``update_job`` refuses to change it. ``origin`` can't serve here, because a chat that can't receive a later report leaves none.
A job without the field (made in no chat, or before the field existed) has no limits of its own.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from functools import wraps
from typing import Any

from gateway.session_context import COMMAND_CHAT, get_session_env


_JOB_READS: ContextVar[tuple[str, ...]] = ContextVar("cron_job_reads", default=())


def job_reads() -> tuple[str, ...]:
    """The channels (``platform:id``) the running job may read, as the person named them when it was made; () outside a job.
    For the plugin that reads them. In this process only: no environment variable, so a child process can't claim any."""
    return _JOB_READS.get()


def _reads_of(job: dict) -> tuple[str, ...]:
    from cron.report_only import listed, may_read  # That module imports cron.jobs, which reads from this one.
    reads = job.get("reads")
    if not isinstance(reads, list) or not all(isinstance(one, str) for one in reads):
        return ()
    changer = job.get("last_changed_by")  # Who last edited it or started it by hand gets its channels only from the same chat.
    if changer is not None and (not isinstance(changer, dict) or changer.get("platform") != job.get("made_in")):
        return ()
    return tuple(reads) if may_read() and listed(str(job.get("made_in") or "")) else ()


def chat_now(origin: Any = None) -> str:
    """The chat platform of this turn, or the one the running job was made in; "" outside both. A slash command runs with no
    turn bound, so there the job's *origin* names the chat."""
    return (get_session_env("HERMES_SESSION_PLATFORM", "") or get_session_env(COMMAND_CHAT.name, "")
            or str((origin.get("platform") if isinstance(origin, dict) else "") or ""))


def keeps_chat_limits(run: Callable[..., Any]) -> Callable[..., Any]:
    """*run*, which executes the job it gets first, with that job's chat bound for ``outbound_policy.read_only_from`` and
    the channels it may read for ``job_reads``."""
    @wraps(run)
    def bound(job: dict, *args: Any, **kwargs: Any) -> Any:
        token = COMMAND_CHAT.set(str(job.get("made_in") or ""))
        reads = _JOB_READS.set(_reads_of(job))
        try:
            return run(job, *args, **kwargs)
        finally:
            _JOB_READS.reset(reads)
            COMMAND_CHAT.reset(token)
    return bound
