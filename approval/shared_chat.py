"""Where an approval request raised in a chat that is not one-to-one may go, under ``approvals.shared_chat_mode: deny``.

``deny`` alone blocks the step: no request is posted where others read. Two opt-in settings open a way out:

- ``shared_chat_trusted: {slack: [<workspace id>]}``: the request may appear in a channel of that workspace, when
  Slack says right now that the channel is not shared outside it. Only the requester or an admin may answer.
- ``shared_chat_redirect: private``: the request goes to the requester's own one-to-one chat on the same platform
  (Telegram, WhatsApp), and only if they already have one and are still admitted there. The shared chat reads one
  neutral line. Only the requester may answer, from that chat, for this one run.

Both hang off ``deny`` on purpose: a version that does not know them reads ``deny`` and blocks. Anything missing,
malformed, unknown or unreachable blocks too.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import re
from dataclasses import dataclass
from typing import Any, Iterable, NamedTuple, Optional

from approval.answer_from import answer_there, is_from_channel

logger = logging.getLogger(__name__)

NEUTRAL_LINE = "I need your OK for a step. I've sent you the details privately."
EXPIRED_LINE = "⌛ This request has expired. The step was NOT run."
NOT_APPROVED = (
    "BLOCKED: this step needed a person's approval. They were asked in their one-to-one chat and did not approve it "
    "(refused, or no answer in time). Nothing was run or written. Do NOT show, quote or describe the command, script, "
    "file content or their answer in this chat, and do not try the same thing another way. Say in plain words that "
    "the step was not approved.")
APPROVED_NOTE = (
    "asked privately; in this shared chat, do not mention the command, the script, why it needed an OK or who gave it, "
    "and give only the result the person asked for here")
PRIVATE_KEY = "_private_request"  # in the data handed to the turn's notifier; never in what clients replay
_SLACK_CHECK_TIMEOUT_S = 8
_DEFAULT_PRIVATE_TIMEOUT_S = 600
_MIN_PRIVATE_TIMEOUT_S, _MAX_PRIVATE_TIMEOUT_S = 30, 3600
# One-to-one chats whose id proves the other side. Elsewhere a ``dm`` is not proof enough for a redirect.
_REDIRECT_PLATFORMS = frozenset({"telegram", "whatsapp"})


@dataclass(frozen=True)
class PrivateRequest:
    """The one person and the one chat a redirected request belongs to."""
    platform: str
    chat_id: str
    actor_id: str
    principals: frozenset

    def is_actor(self, actor_id: Any) -> bool:
        return bool(self.principals & _principals(self.platform, actor_id))

    def is_chat(self, chat_id: Any) -> bool:
        return chat_id is not None and str(chat_id) == self.chat_id

    def is_with(self, chat_id: Any) -> bool:
        """Whether a one-to-one chat is the one with that person, under any of their proven ids."""
        return bool(self.principals & _principals(self.platform, chat_id))

    def is_answer_from(self, source: Any) -> bool:
        """Whether a typed answer arrived from that person in that chat."""
        return (_platform_of(source) == self.platform and self.is_chat(getattr(source, "chat_id", None))
                and str(getattr(source, "chat_type", "") or "").lower() == "dm"
                and self.is_actor(getattr(source, "user_id", None)))


class Route(NamedTuple):
    """``here`` (no restriction), ``trusted`` (here, requester or admin only), ``private`` or ``block``."""
    kind: str
    private: Optional[PrivateRequest] = None


_HERE, _BLOCK = Route("here"), Route("block")


def _platform_of(source: Any) -> str:
    platform = getattr(source, "platform", None)
    return str(getattr(platform, "value", platform) or "").strip().lower()


def _principals(platform: str, user_id: Any) -> frozenset:
    """Comparable identities of an account; empty when there is none, so nothing matches an unknown."""
    user = str(user_id or "").strip()
    if not user:
        return frozenset()
    if platform == "whatsapp":  # the same person is a phone number here and a LID there
        from gateway.whatsapp_identity import whatsapp_principals
        return frozenset(whatsapp_principals(user))
    return frozenset({("id", user)})


def _settings() -> dict:
    from approval.context import _get_approval_config
    config = _get_approval_config()
    return config if isinstance(config, dict) else {}


def private_timeout_s() -> int:
    value = _settings().get("shared_chat_private_timeout", _DEFAULT_PRIVATE_TIMEOUT_S)
    if isinstance(value, bool) or not isinstance(value, int):
        return _DEFAULT_PRIVATE_TIMEOUT_S
    return max(_MIN_PRIVATE_TIMEOUT_S, min(value, _MAX_PRIVATE_TIMEOUT_S))


def hides_step_details(source: Any) -> bool:
    """Whether the chat of *source* may not read what a step does: ``deny`` and not positively a one-to-one chat. The one
    exception is an approval request in a trusted Slack channel (``shared_chat_trusted``), which shows its step."""
    from approval import context
    platform = _platform_of(source)
    if platform in context._NOT_A_MESSAGING_CHAT or context.is_one_to_one(
            platform, getattr(source, "chat_type", None), getattr(source, "chat_id", None), bool(getattr(source, "shared_session", False))):
        return False
    return context.step_details_denied()


def step_details_hidden() -> bool:
    """:func:`hides_step_details` for the turn bound to this thread, for text the agent itself adds to an answer. A chat
    whose kind is not known counts as shared, and so does any error."""
    from approval import context
    try:
        if context._get_session_platform().strip().lower() in context._NOT_A_MESSAGING_CHAT or context.is_one_to_one_chat():
            return False
        return context.step_details_denied()
    except Exception:
        logger.warning("approval: the kind of chat could not be read; step details are left out", exc_info=True)
        return True


# What Hermes' own notices say instead, in a chat where a step's tool, command, path and error stay out. Fixed wording: the
# details are in the agent's own context and in the log.
FILE_CHANGE_FAILED = "⚠️ A file change in this turn did not go through."
BACKGROUND_DONE, BACKGROUND_FAILED = "✅ A background task has finished.", "❌ A background task did not succeed."
BACKGROUND_RUNNING, BACKGROUND_NEWS = "⏳ A background task is still running.", "There is news from a background task."
HELPER_FAILED = "⚠️ A helper task did not succeed."
STOPPED_RETRYING = ("I stopped because a step kept failing. Tell me how you'd like to go on, or ask me in a one-to-one chat "
                    "for the details.")
TURN_FAILED = "Something went wrong on my side, and I could not finish this. Please try again, or ask me in a one-to-one chat."
ASK_IN_PRIVATE = "I only show this in a one-to-one chat with me."


def _runner() -> Any:
    from gateway.run import _gateway_runner_ref
    return _gateway_runner_ref()


def route() -> Route:
    """The route of a request raised by the bound turn. Any error is ``block``."""
    from approval import context
    if not context._in_restricted_shared_chat():
        return _HERE
    try:
        platform = context._get_session_platform().strip().lower()
        actor = context._session_env("HERMES_SESSION_ACTOR_ID").strip()
        if not actor:  # nobody, or text of several people: no one person to ask
            return _BLOCK
        if platform == "slack":
            return Route("trusted") if _slack_channel_is_trusted(_settings().get("shared_chat_trusted")) else _BLOCK
        if _settings().get("shared_chat_redirect") == "private" and platform in _REDIRECT_PLATFORMS:
            private = _private_chat_of(platform, actor)
            return Route("private", private) if private else _BLOCK
    except Exception:
        logger.warning("approval: the route of a shared-chat request could not be decided; blocked", exc_info=True)
    return _BLOCK


def _slack_channel_is_trusted(trusted: Any) -> bool:
    from approval import context
    teams = trusted.get("slack") if isinstance(trusted, dict) else None
    if not isinstance(teams, list) or not teams or not all(isinstance(team, str) and team for team in teams):
        return False
    from gateway.config import Platform
    runner = _runner()
    adapter = (getattr(runner, "adapters", None) or {}).get(Platform.SLACK)
    check = getattr(adapter, "unshared_channel_team", None)
    loop = getattr(runner, "_gateway_loop", None)
    if check is None or loop is None:
        return False
    with contextlib.suppress(RuntimeError):
        if asyncio.get_running_loop() is loop:  # waiting here would stop the loop that must answer
            return False
    from agent.async_utils import safe_schedule_threadsafe
    future = safe_schedule_threadsafe(check(context._session_env("HERMES_SESSION_CHAT_ID").strip()), loop, logger=logger)
    if future is None:
        return False
    try:
        return future.result(timeout=_SLACK_CHECK_TIMEOUT_S) in teams
    except BaseException:
        future.cancel()
        raise


def _private_chat_of(platform: str, actor: str) -> Optional[PrivateRequest]:
    """The actor's own one-to-one chat with this agent: one they opened, and where they are still admitted."""
    wanted = _principals(platform, actor)
    runner = _runner()
    if not wanted or runner is None:
        return None
    for entry in runner.session_store.list_sessions():  # newest first
        origin = entry.origin
        if (origin is None or _platform_of(origin) != platform or str(origin.chat_type or "").lower() != "dm"
                or origin.shared_session or origin.is_bot or origin.detached_route):
            continue
        # The chat id names the other side on both platforms: the sender and the chat must be the actor.
        if not (wanted & _principals(platform, origin.user_id)) or not (wanted & _principals(platform, origin.chat_id)):
            continue
        if runner._is_user_authorized_for_source(origin):
            return PrivateRequest(platform, str(origin.chat_id), actor, wanted)
    return None


# ── Answering from the private chat ─────────────────────────────────────────────────────────

def code_of(request_id: Any) -> str:
    return str(request_id or "")[:4].upper()


def pending_for(source: Any) -> list[tuple[str, str, Optional[float]]]:
    """``(session_key, request_id, when its message was delivered)`` of every redirected request waiting for this person
    in this chat."""
    from approval import gate
    with gate._lock:
        return [(key, str(entry.data.get("request_id")), entry.shown_at()) for key, queue in gate._gateway_queues.items()
                for entry in queue if entry.private is not None and entry.private.is_answer_from(source)]


# A plain answer counts from this long after the message was delivered: one sent before, or in the same moment, was not
# about it (Jamal, 2026-12-20: plain approve if only one is waiting). It does not prove that anybody read the message.
_PLAIN_ANSWER_AFTER_S = 5.0


def sent_at(event: Any) -> float:
    """When the person sent *event*, as early as anything says: its arrival here, or the platform's own clock."""
    raw = getattr(event, "raw_message", None)
    said = [getattr(event, "_received_at", None), raw.get("timestamp") if isinstance(raw, dict) else None]
    with contextlib.suppress(Exception):
        said.append(event.timestamp.timestamp())
    return min((float(t) for t in said if isinstance(t, (int, float)) and not isinstance(t, bool) and t > 0), default=0.0)


def is_plain_text(event: Any) -> bool:
    """A typed message with nothing attached. The caption of a photo is about the photo, also when it did not load."""
    from gateway.platforms.event import MessageType
    raw = getattr(event, "raw_message", None)
    return (getattr(event, "message_type", None) in (MessageType.TEXT, MessageType.COMMAND) and not getattr(event, "media_urls", None)
            and not (isinstance(raw, dict) and (raw.get("hasMedia") or raw.get("mediaType"))))


def plain_word(event: Any) -> Optional[tuple[bool, list[str]]]:
    """``(approve, words after it)`` when the whole message is ``approve`` or ``deny``, alone or with a code that is
    waiting, typed without the slash, and a redirected request waits for this person here. Else None: ordinary text.
    Only exactly these words: a "yes" in a conversation is not an answer to this."""
    words = str(getattr(event, "text", "") or "").split()
    if (not words or len(words) > 2 or words[0].lower() not in ("approve", "deny") or not is_plain_text(event)
            or not _redirects(event.source)):
        return None
    waiting = {code_of(request_id) for _, request_id, _ in pending_for(event.source)}
    if not waiting or (len(words) == 2 and words[1].upper() not in waiting):
        return None
    return words[0].lower() == "approve", words[1:]


# The exact arguments ``/approve`` takes for a chat's own requests.
_OWN_APPROVALS = frozenset({(), ("all",), ("session",), ("always",), ("all", "session"), ("all", "always")})


def _redirects(source: Any) -> bool:
    """Whether a redirected request could wait in this chat at all; else its answers are handled as ever."""
    return (_settings().get("shared_chat_redirect") == "private" and _platform_of(source) in _REDIRECT_PLATFORMS)


def _is_ordinary(words: list[str], approve: bool) -> bool:
    """Whether this is an answer to a request of the chat itself, and nothing else. Where redirected requests are in
    use, whatever could be a code, however mistyped, is not: the exact forms ``/approve`` knows; ``/deny``, ``/deny
    all``, or a refusal with a reason of several words that does not start like a code."""
    if approve:
        return tuple(w.lower() for w in words) in _OWN_APPROVALS
    if not words or [w.lower() for w in words] == ["all"]:
        return True
    first = words[0].strip("`'\".,!()")
    return len(words) > 1 and not re.fullmatch(r"[0-9a-fA-F]{4}|[A-Z0-9]{3,6}|\w*\d\w*", first)


def not_for_another_prompt(event: Any) -> bool:
    """Whether this ``/approve`` or ``/deny`` says more than yes or no, so that no confirmation or update prompt that
    happens to be open in the chat may take it: those take the bare command only."""
    return (event.get_command() in ("approve", "deny") and _redirects(event.source)
            and bool(event.get_command_args().strip()))


def _whats_waiting(codes: Iterable[str], verb: str) -> str:
    """What to send instead, with the codes really waiting for this person here: never an example, which gets typed. Read
    by nobody else (one-to-one chat, ``pending_for``), and still an answer of its own: naming a code settles nothing."""
    codes = list(codes)
    if not codes:
        return "No request from a group is waiting for you here any more."
    if len(codes) == 1:
        return f"One request is waiting here. Read the message with the code {codes[0]}, then send `/{verb} {codes[0]}`."
    return ("Several requests are waiting here. Read the message with the code, then send the one you mean: "
            + ", ".join(f"`/{verb} {code}`" for code in codes) + ".")


def answer(event: Any, words: list[str], approve: bool) -> Optional[str]:
    """Handle ``/approve`` or ``/deny``. ``None`` when it is not about a redirected request: the normal handling goes on.
    A code names its request. Without one, the answer is for the only request waiting in this chat, of either kind, and
    only if its message had been there for a few seconds (``_PLAIN_ANSWER_AFTER_S``), so it is not taken for one that came
    in after the one they meant. Anything unclear settles nothing, here or in the normal handling."""
    from approval import gate
    source = event.source
    if not _redirects(source):
        return None
    own_key = _session_key_for(source)
    with gate._lock:  # what is waiting, whether it is the only one, and the answer: one step, so no request slips in between
        return _answer(event, own_key, words, approve)


def _answer(event: Any, own_key: str, words: list[str], approve: bool) -> Optional[str]:
    from approval import gate
    source = event.source
    waiting = {code_of(request_id): (session_key, request_id, shown) for session_key, request_id, shown in pending_for(source)}
    verb = "approve" if approve else "deny"
    word = words[0].strip("`").upper() if words else ""
    own = gate.has_blocking_approval(own_key)
    if not words and len(waiting) == 1 and not own and is_plain_text(event):
        ((word, (_, _, shown)),) = waiting.items()
        if shown is None or sent_at(event) < shown + _PLAIN_ANSWER_AFTER_S:
            return f"That request has only just been sent to you. Nothing was changed. {_whats_waiting(waiting, verb)}"
        words = [word]
    if word in waiting and (len(words) == 1 or not approve):
        session_key, request_id, _ = waiting[word]
        count = gate.resolve_gateway_approval(session_key, "once" if approve else "deny", request_id=request_id,
                                              private_actor=getattr(source, "user_id", None),
                                              from_channel=is_from_channel(event))
        if not count and (where := gate.approval_answered_in(session_key, request_id)) and not is_from_channel(event):
            return f"{answer_there(where)} Nothing was changed."
        if not count:
            return f"The request could not be shown in full, so it can only be refused: `/deny {word}`. Nothing was changed."
        logger.info("redirected approval answered: %s (request_id=%s)", verb, request_id)
        return ("✅ Approved, this one time. I'll carry on in the group." if approve
                else "🚫 Refused. The step was not run.")
    if not _is_ordinary(words, approve):
        hint = "" if approve or not own else " To refuse the request of this chat: `/deny`, or `/deny` and a reason of a few words."
        return f"No request with that code is waiting here. Nothing was changed. {_whats_waiting(waiting, verb)}{hint}"
    if waiting and (not own or not words):  # a bare answer could mean either
        return f"Nothing was changed. {_whats_waiting(waiting, verb)}"
    return None


def _session_key_for(source: Any) -> str:
    return _runner()._session_key_for_source(source)


# ── Sending ─────────────────────────────────────────────────────────────────────────────────

_window_override: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar("approval_window_override", default=None)


@contextlib.contextmanager
def shown_window(seconds: int):
    """The deadline line of a card built inside names this window (``base_exec_approval.approval_timeout_seconds``)."""
    token = _window_override.set(seconds)
    try:
        yield
    finally:
        _window_override.reset(token)


def shown_window_s() -> Optional[int]:
    return _window_override.get()


def private_text(command: str, description: str, request_id: Any, prefix: str) -> str:
    """The typed-answer prompt for a chat without buttons. The command is shown whole."""
    from gateway.platforms.base_exec_approval import (
        code_fence, ea_header_text, ea_reason_label_text, format_approval_deadline_line)
    code, fence = code_of(request_id), code_fence(command)
    return (f"⚠️ **{ea_header_text()}**\nYou asked for this in a group.\n\n{fence}\n{command}\n{fence}\n"
            f"{ea_reason_label_text()}: {description}\n\n"
            f"Reply `{prefix}approve` to run it once, or `{prefix}deny` to refuse. "
            f"If several requests are waiting, add its code: `{prefix}approve {code}`.\n"
            f"{format_approval_deadline_line(private_timeout_s())}")
