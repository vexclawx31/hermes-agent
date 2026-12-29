"""What a person themselves wrote in a private chat, exactly as the chat's own channel delivered it.

The stored conversation can't tell: its user rows also carry attached files, quotes, summaries and the agent's own to-do
list. This keeps the untouched text, in this process only and only for chats that need it (``cron.reports_only_from``).
Nothing is written anywhere, so after a restart the person has to say it again. Text that another client of the gateway
submits into the chat, messages with attachments and turns the gateway made itself don't count.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict, deque
from typing import Any

logger = logging.getLogger(__name__)

_MESSAGES, _CHARS, _CHATS = 50, 4000, 200
# Commands after which the chat holds another conversation, or no longer that message.
_ANOTHER_CONVERSATION = frozenset({"new", "reset", "undo", "branch", "fork", "resume"})

_chats: OrderedDict[str, deque[tuple[str, str]]] = OrderedDict()  # per conversation: who wrote what
_lock = threading.Lock()


def note(session_key: str, event: Any) -> None:
    """The adapter calls this for each message its channel delivered, before anything changes the text."""
    try:
        _note(session_key, event)
    except Exception:  # The message itself must still arrive; what isn't kept can only lead to a refusal.
        logger.exception("typed words: a message wasn't kept")


def _note(session_key: str, event: Any) -> None:
    from cron.report_only import listed  # That module reads from this one.
    if not listed(event.source.platform.value):
        return
    if not session_key or event.get_command() in _ANOTHER_CONVERSATION:
        with _lock:
            _chats.pop(session_key, None)
        return
    source = event.source
    person = str(source.user_id or "")
    if event._from_channel is not True or source.chat_type != "dm" or not person or event.media_urls or not event.text:
        return
    with _lock:
        _chats.setdefault(session_key, deque(maxlen=_MESSAGES)).append((person, event.text[:_CHARS]))
        _chats.move_to_end(session_key)
        while len(_chats) > _CHATS:
            _chats.popitem(last=False)


def by(session_key: str, person: str) -> list[str]:
    """The texts *person* wrote in this conversation, oldest first."""
    with _lock:
        return [text for who, text in _chats.get(session_key, ()) if who == person] if person else []
