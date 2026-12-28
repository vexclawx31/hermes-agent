"""Whose word counts for an approval, under ``approvals.answer_from``.

``any`` (default): every client of the gateway may answer and may take questions away, as ever.

``channel``: a messaging chat is protected. Only what came in through that chat's own channel (its button, or a message
the channel delivered) may approve its requests, switch ``/yolo`` on for it, or loosen ``/approvals`` for the agent.
Refusing, switching off and tightening are open to everyone. A chat that is not a messaging chat (CLI, TUI, Desktop, API)
has no channel to prove anything: its requests are answered as ever, but its "always" counts as "once", because the
permanent list applies to the protected chats too.

A safeguard, not a wall: whoever can write the profile's ``config.yaml`` can change this setting as well, and a gateway
that starts with an unreadable ``config.yaml`` runs on the defaults, so on ``any``.
"""

from __future__ import annotations

import logging
from typing import Any

from approval import context as _ctx

logger = logging.getLogger("approval.gate")

_MODES_BY_TRUST = ("manual", "smart", "off")  # each asks a person less often than the one before


def channel_only() -> bool:
    """Whether the active profile sets ``answer_from: channel``, read live. A value that is neither known one counts as
    ``channel``: a typo must not switch the protection off."""
    value = _ctx._get_approval_config().get("answer_from")
    word = "any" if value is None else str(value).strip().lower()
    if word not in ("any", "channel"):
        logger.warning("approvals.answer_from: unknown value; treated as 'channel'")
    return word != "any"


def _chat_platform(session_key: Any) -> str:
    """The messaging platform a gateway session key names (``agent:<profile>:<platform>:...``), else ''. A conversation
    its chat moved past (``gateway.session_detached``) goes on in the apps alone, so it has no channel either."""
    parts = str(session_key or "").split(":")
    platform = parts[2].strip().lower() if len(parts) > 3 and parts[0] == "agent" else ""
    return "" if platform == "detached" or platform in _ctx._NOT_A_MESSAGING_CHAT else platform


def protected_chat(session_key: Any) -> str:
    """The platform of a protected chat, '' when *session_key* is not one or the setting is ``any``."""
    platform = _chat_platform(session_key)
    return platform if platform and channel_only() else ""


def protected_turn(session_key: Any) -> str:
    """:func:`protected_chat` for a request raised by the bound turn. The turn's platform and its session key must both
    say that this is no messaging chat; either one alone protects it."""
    bound = _ctx._get_session_platform().strip().lower()
    platform = _chat_platform(session_key) or ("" if bound in _ctx._NOT_A_MESSAGING_CHAT else bound)
    return platform if platform and channel_only() else ""


def without_channel(choice: Any) -> Any:
    """What an answer that no channel proves is worth where it is allowed at all: "always", in any spelling
    ``gate.canonical_approval_choice`` accepts, is "once"."""
    return "once" if str(choice).strip().lower() == "always" and channel_only() else choice


def is_from_channel(event: Any) -> bool:
    """Whether a channel delivered this message (``MessageEvent._from_channel``). Unknown is no."""
    return getattr(event, "_from_channel", None) is True


def answer_there(platform: str) -> str:
    """The one line a person reads where they cannot answer."""
    from hermes_cli.platforms import platform_label
    return f"Answer in {platform_label(platform, platform.replace('_', ' ').title())}."


def yolo_refusal(session_key: Any, event: Any = None) -> str:
    """Why ``/yolo`` may not be switched ON for this chat by *event* (None: a client's own control), else ''."""
    if is_from_channel(event) or not protected_chat(session_key):
        return ""
    return "This chat's approvals can only be switched off from the chat itself. Nothing was changed."


def mode_refusal(current: str, requested: str, *, from_channel: bool = False) -> str:
    """Why ``approvals.mode`` may not go from *current* to *requested*, else ''. Asking more often is always allowed."""
    known = current in _MODES_BY_TRUST and requested in _MODES_BY_TRUST
    if from_channel or (known and _MODES_BY_TRUST.index(requested) <= _MODES_BY_TRUST.index(current)) or not channel_only():
        return ""
    return "The approval mode can only be loosened from one of the agent's chats. Nothing was changed."
