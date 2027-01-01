"""Chats that may only schedule reports (``cron.reports_only_from``).

From a chat platform on that list the job tool creates jobs whose report goes to one channel that the person named
themselves, and lists, pauses and resumes the jobs made there. Other jobs aren't even named. Changing, running or removing
jobs, scripts, links to other jobs and an own tool list are refused there. Every other chat, and every agent without the
setting, is unaffected; a malformed setting counts for every chat.

The line between a report and a post made right now: the first run, also after a pause, is at least ``LEAD`` away, which
leaves the person time to read what was scheduled and stop it. Any two runs are at least ``APART`` apart, so that no job
fills a channel before somebody notices. A job told to "say exactly this" still posts that sentence. After downtime the
scheduler may catch up a missed run shortly before the next one.

With ``cron.report_jobs_may_read`` such a job can also name channels to read. The person must have typed each of them, like
the report channel. They are stored with the job; ``cron.made_in.job_reads`` tells the plugin that reads them.

The channel is checked by the same outbound policy as at delivery (``gateway.outbound_policy``), which must be on
``enforce`` for its platform. The policy plugin may add ``channel: {"name", "shared_outside"}`` to its answer. Reports go
only where that says the channel stays inside the organization, when the job is made and again at each delivery: whom the
report would reach is not for the agent to judge. What the person wrote comes from ``gateway.typed_words``, never from the
stored conversation, whose user rows hold other text as well.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta
from typing import Any, Callable

import hermes_time
from cron.job_args import _changer_from_context
from cron.jobs import (
    _jobs_lock, compute_next_run, effective_job_state, list_jobs, parse_schedule, pause_job, resume_job,
)
from gateway import typed_words
from gateway.channel_directory import load_directory
from gateway.outbound_policy import authorize_outbound, canonical_platform, policy_mode, profile_config
from gateway.session_context import bound_session_env
from tools.registry import tool_error

logger = logging.getLogger(__name__)

LEAD, APART = timedelta(minutes=5), timedelta(hours=1)
_TOLERANCE = timedelta(seconds=5)  # "in 5m" was worked out a moment ago.
_MAX_READ, _MAX_FINISHED = 5, 10
_ALLOWED_ARGS = frozenset({"action", "prompt", "schedule", "name", "repeat", "deliver", "skill", "skills", "timezone",
                           "include_disabled", "session_id", "paused", "read_channels"})
_NOT_CHATS = frozenset({"local", "cron"})
# For these an empty value or "off" is a choice too, not "nothing given".
_MEANT_WHEN_EMPTY = frozenset({"enabled_toolsets", "wrap_response", "catch_up", "grace_minutes"})
_CHANNEL_TYPES = frozenset({"channel", "private", "group"})


class _Refused(Exception):
    pass


def applies() -> bool:
    """Whether the chat this turn runs in may only schedule reports."""
    platform = _changer_from_context()["platform"]
    return platform not in _NOT_CHATS and listed(platform)


def listed(platform: str) -> bool:
    """Whether *platform* is on the list. A malformed list, or a config without a readable copy, counts for every chat."""
    try:
        section = profile_config().get("cron")
        names = section.get("reports_only_from") if isinstance(section, dict) else section
        if names is None:
            return False
        if isinstance(section, dict) and isinstance(names, list) and all(isinstance(n, str) and n.strip() for n in names):
            return canonical_platform(platform) in {canonical_platform(name) for name in names}
        logger.warning("cron.reports_only_from is malformed: every chat may only schedule reports")
    except Exception:
        logger.exception("cron.reports_only_from can't be read: every chat may only schedule reports")
    return True


def may_read() -> bool:
    """Whether jobs made in such a chat may read channels (``cron.report_jobs_may_read``). Anything but true means no."""
    try:
        section = profile_config().get("cron")
        return isinstance(section, dict) and section.get("report_jobs_may_read") is True
    except Exception:
        logger.exception("cron.report_jobs_may_read can't be read: such jobs read no channel")
        return False


def tool_changes(schema: dict[str, Any]) -> dict[str, Any]:
    """What the job tool's description says in addition for an agent with the setting; nothing for any other agent."""
    section = profile_config().get("cron")
    names = section.get("reports_only_from") if isinstance(section, dict) else None
    if names is None and isinstance(section, dict | None) or names == []:
        return {}
    well_formed = isinstance(names, list) and all(isinstance(name, str) and name.strip() for name in names)
    chats = f"From these chats only: {', '.join(names)}" if well_formed else "From every chat (cron.reports_only_from is malformed)"
    note = (f"\n\n{chats}. Jobs report to one channel the person typed themselves. "
            f"The first run is at least {LEAD.seconds // 60} minutes away (say so at once if they want it sooner), any two runs "
            "at least one hour apart. Besides create, only list, pause and resume work, and only for jobs made there. "
            "Create takes nothing but prompt, skills, schedule, timezone, repeat, name and deliver: no wrap_response, "
            "catch_up, failure_deliver or anything else.")
    changes = {"description": schema["description"] + note}
    if may_read():
        changes["description"] += " read_channels is allowed too."
        parameters = schema["parameters"]
        changes["parameters"] = {**parameters, "properties": {**parameters["properties"], "read_channels": {
            "type": "array", "items": {"type": "string"}, "maxItems": _MAX_READ,
            "description": "Create only, and only from the chats named above: channels the job may read when it runs, such as "
                           "['slack:#team']. The person must have typed each one. Without it the job can't read any channel."}}}
    return changes


def answer(action: str, args: dict[str, Any], store: Callable[[dict[str, Any]], str]) -> str:
    """The job tool's answer in such a chat: *store* creates the job once everything is checked."""
    try:
        if action in _OWN_JOBS:
            _private_chat()
            return json.dumps({"success": True, **_OWN_JOBS[action](str(args.get("job_id") or ""))}, indent=2)
        return _create(action, args, store)
    except _Refused as refused:
        return tool_error(f"{refused} No job was created or changed.", success=False)


def _create(action: str, args: dict[str, Any], store: Callable[[dict[str, Any]], str]) -> str:
    channel = _checked(action, args)
    reads = _channels_to_read(args.get("read_channels"))
    _check_schedule(args)  # Again: Slack's answers may have taken a while.
    stored = store({**args, "deliver": _target_of(channel), "reads": [_target_of(one) for one in reads] or None})
    result = json.loads(stored)
    if not result.get("success"):
        return stored
    reading = f", that it reads {' and '.join('#' + one['name'] for one in reads)}" if reads else ""
    return json.dumps({**result, "report_channel": channel, "reads": reads, "report_text_or_task": args.get("prompt"),
                       "tell_the_person": f"Repeat the channel (#{channel['name']}), when it runs first and how often{reading}, "
                       "and word for word what it will post or do, so that they can stop it in time. They can pause and "
                       "resume it here; changing or removing it works from another chat."}, indent=2)


def _target_of(channel: dict[str, Any]) -> str:
    return f"{channel['platform']}:{channel['id']}"


def _own_jobs() -> list[dict[str, Any]]:
    """The jobs made in this chat's platform, which one it was being the record's own, unchangeable word."""
    here = canonical_platform(_changer_from_context()["platform"])
    return [job for job in list_jobs(include_disabled=True) if job.get("made_in") and canonical_platform(str(job["made_in"])) == here]


def _view(job: dict[str, Any]) -> dict[str, Any]:
    target = str(job.get("deliver") or "")
    platform, _, channel_id = target.partition(":")
    names = {entry.get("id"): entry.get("name") for entry in load_directory().get("platforms", {}).get(platform, [])
             if isinstance(entry, dict)}
    return {"job_id": job["id"], "name": job.get("name"), "text_or_task": job.get("prompt"), "skills": job.get("skills") or [],
            "schedule": job.get("schedule_display"), "state": effective_job_state(job), "next_run_at": job.get("next_run_at"),
            "deliver": target, "channel_name": names.get(channel_id), "reads": job.get("reads") or [],
            "running_now": bool(job.get("live_execution")), "last_run_at": job.get("last_run_at"),
            "last_status": job.get("last_status"), "last_delivery_error": job.get("last_delivery_error")}


def _list(_job_id: str) -> dict[str, Any]:
    jobs = [_view(job) for job in _own_jobs()]
    finished = sorted((job for job in jobs if job["state"] == "completed"), key=lambda job: str(job["last_run_at"] or ""))
    shown = [job for job in jobs if job["state"] != "completed"] + finished[::-1][:_MAX_FINISHED]
    return {"count": len(shown), "jobs": shown, "older_finished_jobs_left_out": len(jobs) - len(shown),
            "note": "Only jobs made in this chat. Others are listed in another chat."}


def _own(job_id: str) -> dict[str, Any]:
    found = next((job for job in _own_jobs() if job["id"] == job_id), None)
    if found is None:
        raise _Refused("No job made in this chat has that job_id; list shows them. Other jobs are managed from another chat.")
    return found


def _pause(job_id: str) -> dict[str, Any]:
    job = _own(job_id)
    if effective_job_state(job) == "completed":
        raise _Refused("That job has finished; there is nothing left to pause.")
    # Also when it is paused already: the scheduler lifts a pause of its own by itself, this one only the person ends.
    # A run missed meanwhile isn't made up for: resuming must never post right away.
    pause_job(job_id, reason="paused from the chat it was made in", skip_missed=True)
    running = " A run that has already started isn't stopped and may still post." if job.get("live_execution") else ""
    return {"job": _view(_own(job_id)), "tell_the_person": f"It is paused and can be resumed here.{running}"}


def _resume(job_id: str) -> dict[str, Any]:
    with _jobs_lock():  # Nobody changes the schedule between the check and the resume.
        job = _own(job_id)
        if effective_job_state(job) != "paused":
            raise _Refused("That job isn't paused.")
        _check_times(job["schedule"], job.get("timezone"))  # Another chat may have changed it during the pause.
        pause_job(job_id, reason=job.get("paused_reason"), skip_missed=True)  # Another chat's pause may keep a missed run due.
        resume_job(job_id)
    return {"job": _view(_own(job_id)), "tell_the_person": "Say when it runs next. Runs missed during the pause are skipped."}


_OWN_JOBS: dict[str, Callable[[str], dict[str, Any]]] = {"list": _list, "pause": _pause, "resume": _resume}


def _private_chat() -> str:
    """The one known person of this private chat."""
    person = _changer_from_context()["user_id"]
    if bound_session_env("HERMES_SESSION_CHAT_TYPE") != "dm" or not person:
        raise _Refused("Jobs from this chat need a private chat and a message that one known person wrote.")
    return person


def _checked(action: str, args: dict[str, Any]) -> dict[str, Any]:
    """The channel the report goes to; raises ``_Refused`` with what to tell the person."""
    if action != "create":
        raise _Refused("From this chat jobs can only be created, listed, paused and resumed. Changing, running and removing "
                       "them works from another chat.")
    extra = sorted(name for name, value in args.items() if name not in _ALLOWED_ARGS
                   and (value is not None if name in _MEANT_WHEN_EMPTY else value not in (None, False, "", [])))
    if extra or args.get("paused"):
        raise _Refused(f"From this chat a job can't have: {', '.join(extra or ['paused'])}. Only prompt, skills, schedule, "
                       "timezone, repeat, name and deliver.")
    _private_chat()
    _check_schedule(args)
    channel = _typed_channel(args.get("deliver"))
    platform = channel["platform"]
    if _ask_policy(platform, channel).get("shared_outside") is not False:
        raise _Refused(f"#{channel['name']} is shared outside the organization, or that couldn't be checked, so a report from "
                       f"this chat can't go there; the person can ask for it in {platform.title()} itself.")
    return channel


def _typed_channel(target: Any) -> dict[str, Any]:
    """The one channel *target* means, which the person must have named themselves in this conversation."""
    channel = _find(*_target(target))
    if not any(_names_channel(text, channel) for text in typed_words.by(_session_key(), _private_chat())):
        raise _Refused(f"The person hasn't named #{channel['name']} themselves in this conversation. Ask them which channel; "
                       "they should write it with # or paste its link, in a message without an attachment.")
    return channel


def _channels_to_read(wanted: Any) -> list[dict[str, Any]]:
    if wanted in (None, "", []):
        return []
    if not may_read():
        raise _Refused("Jobs from this chat can't read channels (cron.report_jobs_may_read is off).")
    if not isinstance(wanted, list) or len(wanted) > _MAX_READ:
        raise _Refused(f"read_channels is a list of at most {_MAX_READ} channels, such as ['slack:#team'].")
    found = {_target_of(channel): channel for channel in map(_typed_channel, wanted)}
    for channel in found.values():
        _ask_policy(channel["platform"], channel)  # The bot is in it, and it still has the name the person will read.
    return list(found.values())


def refusal_at_delivery(job: dict[str, Any], facts: dict[str, Any]) -> str | None:
    """Why the report of a job made in such a chat may not go out now, given what the policy said about the channel."""
    made_in = str(job.get("made_in") or "")
    if not made_in or made_in in _NOT_CHATS or facts.get("shared_outside") is False or not listed(made_in):
        return None
    return ("not sent: the channel is shared outside the organization, or that couldn't be checked, and jobs made in "
            f"{made_in} may only report inside it")


def _session_key() -> str:
    return bound_session_env("HERMES_SESSION_KEY")


def _check_schedule(args: dict[str, Any]) -> None:
    """Raises ``_Refused`` for runs that are too close, ``ValueError`` for an invalid schedule."""
    if not isinstance(args.get("schedule"), str) or not args["schedule"].strip():
        raise _Refused("A schedule is required.")
    zone = str(args.get("timezone") or "").strip() or None
    _check_times(parse_schedule(args["schedule"], timezone=zone), zone)


def _check_times(schedule: dict[str, Any], zone: str | None) -> None:
    """The first run is at least ``LEAD`` away, any two runs are at least ``APART``."""
    if schedule["kind"] == "interval":
        close = timedelta(minutes=schedule["minutes"]) < APART
    elif schedule["kind"] == "cron":
        fields = schedule["expr"].split()  # One fixed minute: two runs are whole hours apart.
        close = len(fields) != 5 or not fields[0].isdigit()
    else:
        close = False
    if close:
        raise _Refused("From this chat a job's runs must be at least one hour apart: 'every 1h' or longer, or a cron "
                       "expression with one fixed minute.")
    first = schedule.get("run_at") if schedule["kind"] == "once" else compute_next_run(schedule, timezone=zone)
    if not first or datetime.fromisoformat(first) - hermes_time.now() < LEAD - _TOLERANCE:
        raise _Refused(f"From this chat a job's next run must be at least {LEAD.seconds // 60} minutes away.")


def _target(deliver: Any) -> tuple[str, str]:
    """``("slack", "#name" or an id)`` from one explicit target."""
    platform, _, wanted = (deliver if isinstance(deliver, str) else "").strip().partition(":")
    wanted = wanted.strip()
    if not platform or not wanted or re.search(r"[,:\s]", wanted):
        raise _Refused("Name exactly one channel in deliver, such as 'slack:#team'. No thread, no list, no default.")
    platform = canonical_platform(platform)
    if policy_mode(platform) != "enforce":
        raise _Refused(f"Reports to {platform} aren't possible from this chat, because no outbound policy is enforced for it.")
    return platform, wanted


def _find(platform: str, wanted: str) -> dict[str, Any]:
    """The one known channel with exactly this id or name. The shared lookup also accepts the beginning of a name."""
    entries = [entry for entry in load_directory().get("platforms", {}).get(platform, [])
               if isinstance(entry, dict) and isinstance(entry.get("id"), str) and isinstance(entry.get("name"), str)
               and entry.get("type") in _CHANNEL_TYPES and not entry.get("thread_id") and ":" not in entry["id"]]
    matches = {entry["id"]: entry["name"] for entry in entries if entry["id"] == wanted}
    if not matches:
        name = wanted.removeprefix("#").lower()
        matches = {entry["id"]: entry["name"] for entry in entries if entry["name"].removeprefix("#").lower() == name}
    if len(matches) != 1:
        raise _Refused(f"{'Several channels are' if matches else 'No channel is'} called exactly {wanted}. Ask the person for "
                       "the channel's exact name or its link.")
    (channel_id, name), = matches.items()
    return {"platform": platform, "id": channel_id, "name": name.removeprefix("#")}


def _ask_policy(platform: str, channel: dict[str, Any]) -> dict[str, Any]:
    """The same question as at delivery. The job has no id yet, so a placeholder stands for it."""
    facts: dict[str, Any] = {}
    refusal = authorize_outbound(platform, action="send", chat_id=channel["id"], path="cron", cron_job_id="new",
                                 cron_target=f"explicit:{platform}:{channel['id']}", facts=facts)
    if refusal:
        raise _Refused(refusal)
    name = facts.get("name")
    if isinstance(name, str) and name.lower() != channel["name"].lower():
        raise _Refused(f"That channel is now called #{name}. Ask the person which channel they mean.")
    return facts


def _names_channel(text: str, channel: dict[str, Any]) -> bool:
    """Whether *text* names the channel: its id, ``#name``, or the bare name when that can't be an ordinary word."""
    if re.search(rf"(?<![A-Za-z0-9]){re.escape(channel['id'])}(?![A-Za-z0-9])", text):
        return True
    name = re.escape(channel["name"])
    mark = "#" if not re.search(r"[-_\d]", channel["name"]) else "#?"
    # A dot ends a sentence, but "#team.x" is another name.
    return re.search(rf"(?<![\w#.-]){mark}{name}(?![\w-]|\.\w)", text, re.IGNORECASE) is not None
