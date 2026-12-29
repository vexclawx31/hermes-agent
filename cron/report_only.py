"""Chats that may only schedule reports (``cron.reports_only_from``).

From a chat platform on that list the job tool does one thing: it creates a job whose report goes to one channel that the
person named themselves. Changing, running, listing or removing jobs, scripts, links to other jobs and an own tool list
are refused there. Every other chat, and every agent without the setting, is unaffected.

The line between a report and a post made right now: the first run, and any two runs, are at least ``LEAD`` apart from now
and from each other, and the agent writes the report when the job runs. A job told to "say exactly this" still posts that
sentence, an hour later at the earliest.

The channel is checked by the same outbound policy as at delivery (``gateway.outbound_policy``), which must be on
``enforce`` for its platform. The policy plugin may add ``channel: {"name", "shared_outside"}`` to its answer. A channel
that isn't positively known to stay inside the organization is used only after the person has written again since
they were told. The code sees that they wrote, not what they meant.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta
from typing import Any, Callable, Iterator, Optional

import hermes_time
from cron.job_args import _changer_from_context
from cron.jobs import compute_next_run, parse_schedule
from gateway.channel_directory import load_directory
from gateway.outbound_policy import authorize_outbound, policy_mode
from gateway.session_context import bound_session_env
from persistence.conversation.messages import TranscriptRead, TranscriptView
from tools.registry import tool_error

logger = logging.getLogger(__name__)

LEAD = timedelta(hours=1)
_ALLOWED_ARGS = frozenset({"action", "prompt", "schedule", "name", "repeat", "deliver", "skill", "skills", "timezone",
                           "include_disabled", "session_id", "paused"})
_NOT_CHATS = frozenset({"local", "cron"})
_TOOL_NAMES = frozenset({"cronjob_manage", "cronjob"})


class _Refused(Exception):
    def __init__(self, text: str, **extra: Any) -> None:
        super().__init__(text)
        self.extra = extra


def applies() -> bool:
    """Whether the chat this turn runs in may only schedule reports. A malformed list or an unreadable config counts for
    every chat."""
    platform = _changer_from_context()["platform"].strip().lower()
    if platform in _NOT_CHATS:
        return False
    try:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
        if getattr(config, "fallback", None) == "defaults":
            raise config.read_error
        section = config.get("cron")
        names = section.get("reports_only_from") if isinstance(section, dict) else section
        if names is None:
            return False
        if isinstance(section, dict) and isinstance(names, list) and all(isinstance(n, str) and n.strip() for n in names):
            return platform in {name.strip().lower() for name in names}
        logger.warning("cron.reports_only_from is malformed: every chat may only schedule reports")
    except Exception:
        logger.exception("cron.reports_only_from can't be read: every chat may only schedule reports")
    return True


def create(action: str, args: dict[str, Any], store: Callable[[dict[str, Any]], str]) -> str:
    """The job tool's answer in such a chat: *store* creates the job once everything is checked."""
    try:
        channel = _checked(action, args)
    except _Refused as refused:
        return tool_error(f"{refused} No job was created or changed.", success=False, **refused.extra)
    answer = store({**args, "deliver": f"{channel['platform']}:{channel['id']}"})
    result = json.loads(answer)
    if not result.get("success"):
        return answer
    return json.dumps({**result, "report_channel": channel, "tell_the_person":
                       f"Repeat the channel (#{channel['name']}) and the schedule. From this chat the job can't be changed "
                       "or removed; that works from another chat."}, indent=2)


def _checked(action: str, args: dict[str, Any]) -> dict[str, Any]:
    """The channel the report goes to; raises ``_Refused`` with what to tell the person."""
    if action != "create":
        raise _Refused("From this chat jobs can only be created. Listing, changing, running and removing them works from another chat.")
    extra = sorted(name for name, value in args.items() if name not in _ALLOWED_ARGS and value not in (None, False, "", []))
    if extra or args.get("paused"):
        raise _Refused(f"From this chat a job can't have: {', '.join(extra or ['paused'])}. Only prompt, skills, schedule, "
                       "timezone, repeat, name and deliver.")
    if bound_session_env("HERMES_SESSION_CHAT_TYPE") != "dm" or not _changer_from_context()["user_id"]:
        raise _Refused("Jobs from this chat need a private chat and a message that one known person wrote.")
    _check_schedule(args)
    platform, wanted = _target(args.get("deliver"))
    channel = _find(platform, wanted)
    rows = _rows(str(args.get("session_id") or "") or bound_session_env("HERMES_SESSION_ID"))
    if not any(_names_channel(text, channel) for kind, text in rows if kind == "typed"):
        raise _Refused(f"The person hasn't named #{channel['name']} themselves in this conversation. Ask them which channel; "
                       "they should write it with # or paste its link.")
    facts = _ask_policy(platform, channel)
    shared = facts.get("shared_outside")
    channel["shared_outside"] = shared if isinstance(shared, bool) else None
    if channel["shared_outside"] is not False and not _confirmed(rows, channel["id"]):
        why = "is shared with people outside the organization" if shared is True else "may be shared with people outside the organization (that couldn't be checked)"
        raise _Refused(f"#{channel['name']} {why}. Tell the person so and ask whether the report should go there. Call this "
                       "again only after they have said yes.", needs_confirmation_for=channel["id"])
    return channel


def _check_schedule(args: dict[str, Any]) -> None:
    """The first run and any two runs are at least ``LEAD`` away. Raises ``ValueError`` for an invalid schedule."""
    if not isinstance(args.get("schedule"), str) or not args["schedule"].strip():
        raise _Refused("A schedule is required.")
    zone = str(args.get("timezone") or "").strip() or None
    schedule = parse_schedule(args["schedule"], timezone=zone)
    if schedule["kind"] == "interval":
        close = timedelta(minutes=schedule["minutes"]) < LEAD
    elif schedule["kind"] == "cron":
        fields = schedule["expr"].split()  # One fixed minute: two runs are whole hours apart.
        close = len(fields) != 5 or not fields[0].isdigit()
    else:
        close = False
    if close:
        raise _Refused("From this chat a job's runs must be at least one hour apart: 'every 1h' or longer, or a cron "
                       "expression with one fixed minute.")
    first = schedule.get("run_at") if schedule["kind"] == "once" else compute_next_run(schedule, timezone=zone)
    # A minute of tolerance: "in 1h" was worked out a moment ago.
    if not first or datetime.fromisoformat(first) - hermes_time.now() < LEAD - timedelta(minutes=1):
        raise _Refused("From this chat a job's first run must be at least one hour away.")


def _target(deliver: Any) -> tuple[str, str]:
    """``("slack", "#name" or an id)`` from one explicit target."""
    platform, _, wanted = (deliver if isinstance(deliver, str) else "").strip().partition(":")
    wanted = wanted.strip()
    if not platform or not wanted or re.search(r"[,:\s]", wanted):
        raise _Refused("Name exactly one channel in deliver, such as 'slack:#team'. No thread, no list, no default.")
    platform = platform.strip().lower()
    if policy_mode(platform) != "enforce":
        raise _Refused(f"Reports to {platform} aren't possible from this chat, because no outbound policy is enforced for it.")
    return platform, wanted


def _find(platform: str, wanted: str) -> dict[str, Any]:
    """The one known channel with exactly this id or name. The shared lookup also accepts the beginning of a name."""
    entries = [entry for entry in load_directory().get("platforms", {}).get(platform, [])
               if isinstance(entry, dict) and isinstance(entry.get("id"), str) and isinstance(entry.get("name"), str)]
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


def _confirmed(rows: list[tuple[str, Any]], channel_id: str) -> bool:
    """Whether the person has written since they were told about this channel. One confirmation is for one job."""
    asked = answered = False
    for kind, value in rows:
        if kind == "typed":
            answered = asked
        elif value.get("needs_confirmation_for") == channel_id:
            asked, answered = True, False
        elif value.get("success") and (value.get("report_channel") or {}).get("id") == channel_id:
            asked = answered = False
    return answered


def _rows(session_id: str) -> list[tuple[str, Any]]:
    """This conversation in order: ``("typed", text)`` for what the person wrote, ``("told", answer)`` for this tool's answers."""
    if not session_id:
        raise _Refused("This conversation isn't stored, so it can't be checked who named the channel.")
    from persistence_assembly import open_persistence, profile_scope
    persistence = open_persistence(profile_scope(), eager=True)
    try:
        page = persistence.messages.read_transcript(session_id, TranscriptRead(view=TranscriptView.DISPLAY, include_lineage=True))
        return [row for stored in page for row in _read(stored.as_wire_row())]
    finally:
        persistence.close()


def _read(row: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    content = row.get("content")
    if isinstance(content, list):
        content = "\n".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
    if not isinstance(content, str):
        return
    if row.get("role") == "user":
        metadata = row.get("display_metadata")
        machine = (row.get("display_kind") or row.get("observed") or row.get("_compressed_summary")
                   or (isinstance(metadata, dict) and metadata.get("plugin_author")))
        if not machine:
            yield "typed", content
    elif row.get("role") == "tool" and row.get("tool_name") in _TOOL_NAMES and "{" in content:
        told = _leading_json(content[content.index("{"):])
        if isinstance(told, dict):
            yield "told", told


def _leading_json(text: str) -> Optional[Any]:
    """The object at the start of *text*; the loop may have added a note after it."""
    try:
        return json.JSONDecoder().raw_decode(text)[0]
    except ValueError:
        return None
