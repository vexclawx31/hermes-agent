"""One bounded recovery turn for a failed cron run, and the plain failure message that follows it.

Off by default; a profile turns it on in config.yaml::

    cron:
      recovery:
        enabled: true
        max_seconds: 300          # wall-clock cap for the recovery turn
        max_turns: 15             # model/tool iteration cap for the recovery turn
        technical_notice: log     # "log", or a delivery target (e.g. "slack:C0OPS") for the operator notice

When an agent run fails for a reason a retry can plausibly fix, ``run_job`` builds a fresh agent and runs
the job once more with the error in front of it (:func:`prompt`), under both caps and without the ``cronjob``
toolset (``messaging`` is never available to a cron agent), so the turn cannot edit jobs or send anywhere but
the job's own delivery. A failure a retry cannot fix (sign-in, billing, a blocked or missing model, a policy
block, a stopped run, the unreachable-model and quota-hold cases that have their own handling) gets no turn.

With recovery enabled every failure message that reaches the job's failure lane is plain language
(:func:`plain_notice`; a blocked setup and an agent-declared failure included): what failed, what was tried, what is needed. The operator notice with its
``hermes cron ...`` commands goes to the log, or to ``technical_notice`` when that names a target.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Stamped on the job dict by ``run_job`` and carried across the authority boundary with the other run
# flags (gateway/session_cron.py RUN_JOB_FLAGS): {"tried": bool, "technical_notice": str}.
FLAG = "_recovery"

DEFAULT_MAX_SECONDS = 300.0
DEFAULT_MAX_TURNS = 15

# FailoverReason values a second attempt cannot fix: they need the owner (sign in, pay, change the job).
_NEEDS_OWNER = {
    "auth": "the model service refused the sign-in",
    "auth_permanent": "the model service refused the sign-in",
    "billing": "the model service account is out of credit or over its limit",
    "billing_unverified": "the model service account is out of credit or over its limit",
    "upstream_blocked": "the model service blocked the request",
    "model_not_found": "the model this job is set to use is not available",
    "content_policy_blocked": "the model service refused the content",
    "provider_policy_blocked": "the model service refused the request under its policy",
    "data_policy_denied": "the model service refused the request under its data policy",
}
_WHAT_IS_NEEDED = {
    "auth": "Please sign the model service in again.",
    "auth_permanent": "Please sign the model service in again.",
    "billing": "Please check the model service's billing or limits.",
    "billing_unverified": "Please check the model service's billing or limits.",
    "model_not_found": "Please pick another model for this job.",
}
_PLAIN_CAUSE = {
    "timeout": "the model service took too long to answer",
    "rate_limit": "the model service was rate limited",
    "upstream_rate_limit": "the model service was rate limited",
    "overloaded": "the model service was overloaded",
    "server_error": "the model service had an error",
    "context_overflow": "the job's material was too large for the model",
    "payload_too_large": "the job's material was too large to send",
    "image_corrupt": "the model service could not read an image",
    "format_error": "the model service rejected the request as malformed",
}


@dataclass(frozen=True)
class Settings:
    enabled: bool = False
    max_seconds: float = DEFAULT_MAX_SECONDS
    max_turns: int = DEFAULT_MAX_TURNS
    technical_notice: str = "log"


def settings(cfg: Any) -> Settings:
    """``cron.recovery`` from an effective config dict; anything malformed reads as its default (off)."""
    cron = cfg.get("cron") if isinstance(cfg, dict) else None
    raw = cron.get("recovery") if isinstance(cron, dict) else None
    if not isinstance(raw, dict):
        return Settings()

    def _number(key: str, default: float) -> float:
        value = raw.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            return default
        return float(value)

    target = raw.get("technical_notice")
    return Settings(
        enabled=raw.get("enabled") is True,
        max_seconds=_number("max_seconds", DEFAULT_MAX_SECONDS),
        max_turns=max(1, int(_number("max_turns", DEFAULT_MAX_TURNS))),
        technical_notice=target.strip() if isinstance(target, str) and target.strip() else "log",
    )


def reason(error_text: str) -> str:
    """The classifier's reason for a failure string ("unknown" when it cannot tell, or on any error)."""
    try:
        from cron.scheduler_failure_copy import classify_cron_failure_reason

        return classify_cron_failure_reason(str(error_text or ""))
    except Exception:  # classification must never mask the real failure
        return "unknown"


def recoverable(error_text: str, *, stopped: bool = False, unreachable: bool = False,
                quota_hold: bool = False) -> bool:
    """Whether one more attempt can plausibly fix this failure. Not when the run was stopped (operator
    cancel, lost claim), when the model was never reached or its usage window is closed (each has its own
    re-run handling), or when the cause needs the owner (:data:`_NEEDS_OWNER`)."""
    if stopped or unreachable or quota_hold:
        return False
    return reason(error_text) not in _NEEDS_OWNER


def prompt(job_prompt: str, error_text: str) -> str:
    """The recovery turn's prompt: the job as written, then what went wrong and the rules for this turn."""
    error = " ".join(str(error_text or "").split())[:600]
    return (
        f"{job_prompt}\n\n"
        "[Recovery attempt. The first run of this scheduled job failed with this error:\n"
        f"{error}\n"
        "Do the job again now, once, working around the step that failed (for example: skip or describe a "
        "file or image that cannot be read, use another source, or leave that part out and say so in one "
        "line). Rules for this attempt: do not create, edit, pause or remove scheduled jobs; do not change "
        "any configuration, credentials or settings; do not send messages yourself (your final answer is "
        "delivered the usual way). If the job cannot be done, answer in two or three plain sentences: what "
        "failed, what you tried, and what you need from the owner. No commands, no stack traces.]"
    )


class Deadline:
    """A cancel source that is set when the caller's own source is, or once *seconds* have passed."""

    def __init__(self, outer: Any, seconds: float, clock=time.monotonic):
        self._outer, self._clock = outer, clock
        self._until = clock() + max(1.0, float(seconds))
        self._forced = False

    def timed_out(self) -> bool:
        return self._clock() >= self._until

    def is_set(self) -> bool:
        return self._forced or self.timed_out() or bool(self._outer is not None and self._outer.is_set())

    def set(self) -> None:
        self._forced = True

    @property
    def reason(self) -> str:
        outer = getattr(self._outer, "reason", None) if self._outer is not None and self._outer.is_set() else None
        return outer or "the recovery attempt ran out of time"


def success_note(final_response: str) -> str:
    """The delivered answer of a recovered run: the answer, plus one line saying a retry produced it."""
    return f"{final_response.rstrip()}\n\n(The first attempt failed; this is from one automatic retry.)"


def plain_notice(job_name: str, error_text: str, *, tried: bool, cause: Optional[str] = None) -> str:
    """The failure message for the job's own lane: what failed, what was tried, what is needed. Plain
    language only: no commands, ids, paths or raw error text. *cause*: the caller's own plain cause (a
    blocked setup, a failure the agent declared itself), instead of the classifier's."""
    why = "" if cause else reason(error_text)
    if why in ("format_error", "unknown") and "image" in str(error_text or "").lower():
        why = "image_corrupt"  # a rejected image arrives here as a plain 400 (the 2026-12-11 failure)
    cause = cause or _NEEDS_OWNER.get(why) or _PLAIN_CAUSE.get(why) or "it hit an error I could not work around"
    did = ("I tried once more with a workaround and that failed too." if tried
           else "I did not retry, because trying again cannot fix this." if why in _NEEDS_OWNER
           else "I did not retry.")
    need = _WHAT_IS_NEEDED.get(why, "Please take a look when you can; the details are in the run log.")
    return f"⚠️ '{job_name}' did not run: {cause}. {did} Nothing was posted. {need}"


def flag(job: dict, *, tried: bool, cfg_settings: Settings) -> None:
    """Record on the job dict that this failed fire's notice is the plain one (read by the scheduler)."""
    job[FLAG] = {"tried": bool(tried), "technical_notice": cfg_settings.technical_notice}


def flagged(job: dict) -> Optional[dict]:
    value = job.get(FLAG)
    return value if isinstance(value, dict) else None
