"""The chat platform a scheduled job was made in (``made_in`` in its record).

``create_job`` stores it itself, from the session or the slash command that creates the job: it is no argument, and
``update_job`` refuses to change it. ``origin`` can't serve here, because a chat that can't receive a later report leaves none.
A job without the field (made in no chat, or before the field existed) has no limits of its own.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any

from gateway.session_context import COMMAND_CHAT, get_session_env


def chat_now(origin: Any = None) -> str:
    """The chat platform of this turn, or the one the running job was made in; "" outside both. A slash command runs with no
    turn bound, so there the job's *origin* names the chat."""
    return (get_session_env("HERMES_SESSION_PLATFORM", "") or get_session_env(COMMAND_CHAT.name, "")
            or str((origin.get("platform") if isinstance(origin, dict) else "") or ""))


def keeps_chat_limits(run: Callable[..., Any]) -> Callable[..., Any]:
    """*run*, which executes the job it gets first, with that job's chat bound for ``outbound_policy.read_only_from``."""
    @wraps(run)
    def bound(job: dict, *args: Any, **kwargs: Any) -> Any:
        token = COMMAND_CHAT.set(str(job.get("made_in") or ""))
        try:
            return run(job, *args, **kwargs)
        finally:
            COMMAND_CHAT.reset(token)
    return bound
