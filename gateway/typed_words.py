"""What a person themselves wrote in a private chat, exactly as the chat's own channel delivered it.

The stored conversation can't tell: its user rows also carry attached files, quotes, summaries and the agent's own to-do
list. This keeps the untouched text, in this process only and only for chats that need it (``cron.reports_only_from``).
Nothing is written anywhere, so after a restart the person has to say it again. Text that another client of the gateway
submits into the chat, messages with attachments and turns the gateway made itself don't count.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

_MESSAGES, _CHARS, _CHATS = 50, 4000, 200
# Commands after which the chat holds another conversation, or no longer that message.
_ANOTHER_CONVERSATION = frozenset({"new", "reset", "undo", "branch", "fork", "resume"})


@dataclass
class _Chat:
    messages: deque[tuple[float, str, str]] = field(default_factory=lambda: deque(maxlen=_MESSAGES))
    told: dict[str, float] = field(default_factory=dict)


_chats: OrderedDict[str, _Chat] = OrderedDict()
_lock = threading.Lock()


def _chat(session_key: str) -> _Chat:
    chat = _chats.setdefault(session_key, _Chat())
    _chats.move_to_end(session_key)
    while len(_chats) > _CHATS:
        _chats.popitem(last=False)
    return chat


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
        _chat(session_key).messages.append((event._received_at, person, event.text[:_CHARS]))


def by(session_key: str, person: str) -> list[str]:
    """The texts *person* wrote in this conversation, oldest first."""
    with _lock:
        chat = _chats.get(session_key)
        return [text for _when, who, text in chat.messages if who == person] if chat and person else []


def told(session_key: str, about: str) -> None:
    """The agent has now been given something about *about* that the person has to answer."""
    with _lock:
        _chat(session_key).told[about] = time.time()


def take_answer(session_key: str, person: str, about: str) -> bool:
    """Whether *person* has written since the last ``told``; that answer is then used up. What they meant is not judged,
    nor whether they had already seen the agent's question: a message sent while its turn was still running counts."""
    with _lock:
        chat = _chats.get(session_key)
        if chat is None or (since := chat.told.get(about)) is None:
            return False
        if not any(when > since and who == person for when, who, _text in chat.messages):
            return False
        del chat.told[about]
        return True
