"""Text an ended turn left over starts the next turn as whoever wrote it, never as the turn's opener.

In a shared session (a trusted WhatsApp group, a shared Slack thread) a member's message can be folded into the
owner's running turn. When that turn ends without using the text, three paths put it back in the queue as a new
entry built from the turn's opener: the context ran out with another message queued, the follow-up depth cap
was hit, or interrupt text was already waiting. That entry came back with the OWNER's role and id, so the
member's words ran as the owner's (and anything that trusts the turn's sender, such as a memory plugin's owner
check, followed). The entry is now marked as carrying mixed senders whenever the turn's sender is no longer the
opener. Reproduction: project 2026-12-core-memory-upgrades, phase1/speaker_mixup_today.py (made-up people)."""

from types import SimpleNamespace

import pytest

from gateway import session_context
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.run_busy import GatewayBusySessionMixin
from gateway.sender_attribution import sender_metadata
from gateway.session import SessionSource

OWNER, MEMBER, KEY = "owner@made.up", "member@made.up", "made-up-session"
PATHS = ("compression reset", "follow-up depth cap", "interrupt text already pending")


@pytest.fixture(autouse=True)
def _fresh_session_vars():
    session_context.reset_session_vars()
    yield
    session_context.reset_session_vars()


def _source(user_id, name, role, chat_type="group"):
    source = SessionSource(platform=Platform.WHATSAPP, chat_id="123456@g.us", chat_type=chat_type,
                           user_id=user_id, user_name=name)
    if role:
        source.shared_group, source.sender_role = True, role
    return source


def _leftover(path, steer_from, *, opener_role="owner"):
    """The owner opens a turn; *steer_from* writes a message that is folded into it; the turn ends without
    using it on *path*. Returns (the queue entry the path built, the sender the next turn runs with)."""
    opener = MessageEvent(text="long task", source=_source(OWNER, "Olga", opener_role))
    steer = MessageEvent(text="delete the calendar", source=steer_from)
    agent, conversation = object(), SimpleNamespace(queued_events=[])
    turn = SimpleNamespace(agent=agent, ctx=None, event=opener)
    adapter = SimpleNamespace(_pending_messages={})

    class Runner(GatewayBusySessionMixin):
        config = SimpleNamespace(group_sessions_per_user=False, thread_sessions_per_user=False)

        def _session_state(self, key):
            return SimpleNamespace(turn=turn, conversation=conversation)

        def _peek_session_state(self, key):
            return SimpleNamespace(turn=turn, conversation=conversation)

        def _pinned_channel_inputs(self, key, prompt, source, internal=False):
            return None, source

        def _delivery_adapter_for(self, source):
            return adapter

    runner = Runner()
    session_context.set_session_vars(
        session_key=KEY, platform="whatsapp",
        **session_context.turn_sender_vars(SimpleNamespace(source=opener.source), opener))
    runner._fold_into_running_turn(agent, KEY, steer)
    if path == "compression reset":
        runner._defer_past_exhaustion_reset({"pending_steer": steer.text}, adapter, opener.source, KEY,
                                            MessageEvent(text="next", source=opener.source))
    elif path == "follow-up depth cap":
        runner._requeue_at_depth_cap(KEY, opener.source, None, steer.text)
    else:
        runner._merge_leftover_steer({"pending_steer": steer.text}, adapter, opener.source, KEY, None, "stop")
    entry = adapter._pending_messages[KEY]
    assert entry.text == steer.text
    session_context.bind_followup_turn_sender(entry, entry.source, False)
    return entry, session_context.turn_sender_hook_kwargs()


@pytest.mark.parametrize("path", PATHS)
def test_a_members_leftover_text_never_runs_as_the_owner(path):
    entry, sender = _leftover(path, _source(MEMBER, "Mel", "member"))
    assert entry._mixed_senders is True
    assert sender == {"sender_role": "member", "sender_id": ""}
    stored = sender_metadata(entry, entry.source).get("sender", {})
    assert stored.get("trusted") is not True


@pytest.mark.parametrize("path", PATHS)
def test_the_owners_own_leftover_text_keeps_the_owner(path):
    """The other direction: nothing is taken from the owner when the leftover text is their own."""
    entry, sender = _leftover(path, _source(OWNER, "Olga", "owner"))
    assert entry._mixed_senders is False
    assert sender == {"sender_role": "owner", "sender_id": OWNER}


@pytest.mark.parametrize("path", PATHS)
def test_a_one_to_one_chat_keeps_its_sender(path):
    """Outside a trusted group there is no role; the person's own leftover text keeps their id."""
    entry, sender = _leftover(path, _source(OWNER, "Olga", "", chat_type="dm"), opener_role="")
    assert entry._mixed_senders is False
    assert sender == {"sender_role": "", "sender_id": OWNER}


def test_leftover_text_with_no_turn_bound_is_not_the_openers():
    """Fail closed: no bound turn means nothing says the opener wrote the text."""
    session_context.reset_session_vars()

    class Runner(GatewayBusySessionMixin):
        def _pinned_channel_inputs(self, key, prompt, source, internal=False):
            return None, source

    entry = Runner()._leftover_text_event(KEY, _source(OWNER, "Olga", "owner"), "stop")
    assert entry._mixed_senders is True
