"""One bounded recovery turn for a failed cron run, and the plain failure message that follows it.

Off by default; a profile turns it on in config.yaml::

    cron:
      recovery:
        enabled: true
        max_seconds: 300          # wall-clock cap for the recovery turn
        max_turns: 15             # model/tool iteration cap for the recovery turn
        read_tools: []            # extra read-only tool names the recovery turn may call (e.g. a recall tool)

When an agent run fails for a reason a retry can plausibly fix, ``run_job`` builds a fresh agent and runs
the job once more with the error in front of it (:func:`prompt`), under both caps. The retry is restricted:

* It may only call read-type tools. :class:`ReadOnlyGate` is installed on the retry agent and consulted at
  the one tool dispatch seam (``agent/tool_executor.py`` ``_dispatch_authorized_once``), before plugin hooks
  and before the tool runs. It is an allowlist (:data:`READ_TOOLS` plus ``read_tools``): terminal, code
  execution, file writes, memory and skill writes, delegation, sends, job and config edits, connector and
  plugin tools and anything unknown are refused. A retry that was refused a tool is not delivered: the job
  needs tools a retry may not use, so it gets the plain notice instead.
* A job that needs acting tools gets no retry at all (:func:`needs_acting_tools`): its own toolset list names
  one, or the failed attempt had already called one (it may have acted; replaying could repeat that).
* No retry while the failed worker is still running (:func:`worker_settled`; its tool history is read only
  after it has finished), or when the model runtime executes tools outside Hermes' dispatch
  (:func:`external_runtime`), where the gate cannot be enforced. The retry has no fallback models, so it
  cannot move to such a runtime mid-turn.

A failure a retry cannot fix (sign-in, billing, a blocked or missing model, a policy block, a stopped run,
the unreachable-model and quota-hold cases that have their own handling) gets no turn either.

With recovery enabled every failure message that reaches the job's failure lane is plain language
(:func:`plain_notice`; a blocked setup and an agent-declared failure included): what failed, what was tried,
what is needed. The operator notice with its ``hermes cron ...`` commands goes to the log only.
"""

from __future__ import annotations

import concurrent.futures
import logging
import time
from dataclasses import dataclass
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

# Stamped on the job dict by ``run_job`` and carried across the authority boundary with the other run
# flags (gateway/session_cron.py RUN_JOB_FLAGS): {"tried": bool}.
FLAG = "_recovery"

DEFAULT_MAX_SECONDS = 300.0
DEFAULT_MAX_TURNS = 15
# How long the failed attempt's worker gets to finish before the retry is given up.
SETTLE_SECONDS = 10.0

# The only tools a recovery turn may call: they read, search or look, and change nothing outside the turn
# (``todo_list`` is the turn's own in-memory plan). Everything else is refused at dispatch.
READ_TOOLS = frozenset({
    "read_file", "search_files", "web_search", "web_extract", "vision_analyze", "session_search",
    "skill_view", "skills_list", "todo_list", "tool_search", "tool_describe",
})
# Toolsets whose purpose is acting. A job whose own ``enabled_toolsets`` names one is a job that needs to act.
ACTING_TOOLSETS = frozenset({
    "terminal", "code_execution", "delegation", "cronjob", "messaging", "browser", "computer_use",
    "debugging", "coding", "connections", "kanban", "image_gen", "video_gen", "tts",
})
# Model runtimes that run tools themselves, outside Hermes' dispatch.
_EXTERNAL_API_MODES = frozenset({"codex_app_server"})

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
    read_tools: tuple[str, ...] = ()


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

    extra = raw.get("read_tools")
    names = tuple(sorted({n.strip() for n in extra if isinstance(n, str) and n.strip()})) if isinstance(extra, list) else ()
    return Settings(
        enabled=raw.get("enabled") is True,
        max_seconds=_number("max_seconds", DEFAULT_MAX_SECONDS),
        max_turns=max(1, int(_number("max_turns", DEFAULT_MAX_TURNS))),
        read_tools=names,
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
        "line). This attempt is read-only: only reading, searching and looking tools work; commands, file "
        "changes, memory or skill changes, delegation, job or settings changes and sending messages are "
        "refused (your final answer is delivered the usual way). If the job needs one of those, do not work "
        "around it. If the job cannot be done, answer in two or three plain sentences: what failed, what you "
        "tried, and what you need from the owner. No commands, no stack traces.]"
    )


class ReadOnlyGate:
    """The recovery turn's tool policy: an allowlist consulted at dispatch for every tool call of the agent
    it is installed on (``agent._tool_call_policy``). Returns None to let a call run, or the refusal the model
    sees. Unknown tools are refused. ``refused`` records what was turned away."""

    def __init__(self, extra: Iterable[str] = ()):
        self.allowed = READ_TOOLS | frozenset(extra)
        self.refused: list[str] = []

    def __call__(self, tool_name: str, args: Any = None) -> Optional[str]:
        if tool_name in self.allowed:
            return None
        self.refused.append(str(tool_name))
        return (f"'{tool_name}' was not run: this is a read-only recovery attempt, and only reading and "
                "searching tools are available. Do not try another way to do the same thing. If the job needs "
                "it, say so in your final answer.")


def install_gate(agent: Any, cfg_settings: Settings) -> ReadOnlyGate:
    """Put the read-only gate on *agent* (the dispatch seam reads ``_tool_call_policy`` from the instance)."""
    gate = ReadOnlyGate(cfg_settings.read_tools)
    agent._tool_call_policy = gate
    return gate


def pin_runtime(agent: Any) -> None:
    """Empty the retry agent's fallback chain: it was built without one, and this makes sure nothing else
    (a config default, a later change to construction) gives it a second runtime to move to."""
    if getattr(agent, "__dict__", {}).get("_fallback_chain"):
        agent._fallback_chain = []
        agent._fallback_model = None  # the legacy single-entry mirror of the chain


def _called_tools(agent: Any) -> Optional[list[str]]:
    """Tool names the agent's transcript shows it called; None when the transcript cannot be read."""
    messages = getattr(agent, "_session_messages", None)
    if not isinstance(messages, list):
        return None
    names: list[str] = []
    for message in messages:
        calls = message.get("tool_calls") if isinstance(message, dict) else None
        for call in calls if isinstance(calls, list) else ():
            function = call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
            name = function.get("name") if isinstance(function, dict) else getattr(function, "name", None)
            names.append(str(name or "?"))
    return names


def needs_acting_tools(job: dict, failed_agent: Any, cfg_settings: Settings) -> Optional[str]:
    """Why this job gets no read-only retry, or None. It needs acting tools when its own toolset list names
    one, or when the failed attempt had already called a tool outside the read list (it may have acted, and
    a replay could repeat that). A transcript that cannot be read counts as "may have acted"."""
    per_job = job.get("enabled_toolsets")
    declared = sorted(ACTING_TOOLSETS.intersection(str(n) for n in per_job)) if isinstance(per_job, list) else []
    if declared:
        return f"the job's toolsets include {', '.join(declared)}"
    called = _called_tools(failed_agent)
    if called is None:
        return "the failed attempt's tool calls could not be read"
    allowed = READ_TOOLS | frozenset(cfg_settings.read_tools)
    acted = sorted({name for name in called if name not in allowed})
    if acted:
        return f"the failed attempt had already called {', '.join(acted)}"
    return None


def external_runtime(runtime: Any) -> bool:
    """Whether the model runtime executes tools itself (an ACP command, the Codex app server), so the
    read-only gate at Hermes' dispatch would not cover them."""
    if not isinstance(runtime, dict):
        return True
    return bool(runtime.get("command")) or str(runtime.get("api_mode") or "") in _EXTERNAL_API_MODES


def worker_settled(worker_state: Any, seconds: float = SETTLE_SECONDS) -> bool:
    """Whether the failed attempt's worker has finished (waits up to *seconds*). No recorded worker, or one
    still running after the wait, is not settled: the retry must never run beside the attempt it replaces.

    This proves the agent's own run has returned or raised, nothing more. Work that run handed off (a
    background process, a delegated child) is not tracked here; a failed attempt that used such a tool gets
    no retry through :func:`needs_acting_tools`, which the caller checks after this."""
    future = worker_state.get("future") if isinstance(worker_state, dict) else None
    if future is None or not hasattr(future, "done"):
        return False
    if not future.done():
        try:
            concurrent.futures.wait({future}, timeout=max(0.0, float(seconds)))
        except Exception:
            return False
    return bool(future.done())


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
    return f"⚠️ '{job_name}' failed: {cause}. {did} The scheduled post did not go out. {need}"


def flag(job: dict, *, tried: bool) -> None:
    """Record on the job dict that this failed fire's notice is the plain one (read by the scheduler)."""
    job[FLAG] = {"tried": bool(tried)}


def flagged(job: dict) -> Optional[dict]:
    value = job.get(FLAG)
    return value if isinstance(value, dict) else None
