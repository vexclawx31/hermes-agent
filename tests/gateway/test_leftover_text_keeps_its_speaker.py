"""Text an ended turn left over starts the next turn as whoever wrote it, never as the turn's opener.

In a shared session (a trusted WhatsApp group, a shared Slack thread) a member's message can be folded into the
owner's running turn. When that turn ends without using the text, three paths put it back in the queue as a new
entry built from the turn's opener: the context ran out with another message queued, the follow-up depth cap
was hit, or interrupt text was already waiting. That entry came back with the OWNER's role and id, so the
member's words ran as the owner's (and anything that trusts the turn's sender, such as a memory plugin's owner
check, followed). The entry is now marked as carrying mixed senders whenever the turn's sender is no longer the
opener, and a turn with mixed or unattributed text reaches the memory provider with no author id.
Reproduction: project 2026-12-core-memory-upgrades, phase1/speaker_mixup_today.py (made-up people)."""

from types import SimpleNamespace

import pytest

from agent import recall_scope
from agent.turn_context import _memory_turn_start_and_prefetch
from gateway import session_context
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.run_busy import GatewayBusySessionMixin
from gateway.run_turn_runner import TurnRunner
from gateway.sender_attribution import sender_metadata
from gateway.session import SessionSource
from gateway.turn_context import TurnContext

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


def _folded(steer_from, *, opener_role="owner"):
    """The owner opens a turn and *steer_from* writes a message that is folded into it.
    Returns (runner, adapter, the opener's event, the folded message)."""
    opener = MessageEvent(text="long task", source=_source(OWNER, "Olga", opener_role))
    steer = MessageEvent(text="delete the calendar", source=steer_from)
    agent, conversation = object(), SimpleNamespace(queued_events=[])
    turn = SimpleNamespace(agent=agent, ctx=None, event=opener, running_event=lambda: opener)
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
    return runner, adapter, opener, steer


def _leftover(path, steer_from, *, opener_role="owner"):
    """The folded message is left over when the turn ends on *path*.
    Returns (the queue entry the path built, the sender the next turn runs with)."""
    runner, adapter, opener, steer = _folded(steer_from, opener_role=opener_role)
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


def _memory_author(monkeypatch, attribution, event, source):
    """The author a memory provider's ``on_turn_start`` gets for the follow-up turn of *event* (None for
    an event-less follow-up) from *source*: the gateway's own author flags, its ``turn_author``
    construction (TurnRunner) and the agent's hand-over to the memory manager."""
    monkeypatch.setattr(recall_scope, "attribution_enabled", lambda config=None: attribution)
    monkeypatch.setattr(recall_scope, "author_id_redactor", lambda config=None: (lambda p, u: str(u or "")))
    flags = GatewayRunner._plugin_author_turn_kwargs(event, source)
    seen = {}

    class _Memory:
        def on_turn_start(self, turn, query, *, author_id=None, author_name=None, author_is_bot=False, **_kw):
            seen.update(id=author_id, name=author_name)

        def prefetch_all(self, query, session_id=None):
            return ""

    class _Agent:
        _memory_manager, _user_turn_count, session_id = _Memory(), 1, "s"

        def run_conversation(self, message, *, turn_author=None, **_kw):
            seen["turn_author"] = turn_author
            _memory_turn_start_and_prefetch(self, message, turn_author, None)
            return {}

    ctx = TurnContext(source=source, message="delete the calendar", session_key=KEY, session_id="s",
                      persist_user_display_metadata=sender_metadata(event, source) if event is not None else None,
                      unknown_author=flags.get("unknown_author", False))
    TurnRunner(SimpleNamespace(_consume_pending_native_image_paths=lambda key: []), ctx) \
        ._run_conversation_with_approval(_Agent(), [], None, None, None)
    return seen


# ── the tool-hook sender ─────────────────────────────────────────────────────────────────────────────────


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
        def _session_state(self, key):
            return SimpleNamespace(turn=SimpleNamespace(running_event=lambda: None))

        def _pinned_channel_inputs(self, key, prompt, source, internal=False):
            return None, source

    entry = Runner()._carry_over_event(KEY, _source(OWNER, "Olga", "owner"), "stop")
    assert entry._mixed_senders is True


# ── the memory provider's speaker ────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("attribution", [False, True])
@pytest.mark.parametrize("path", PATHS)
def test_memory_gets_no_owner_id_for_a_members_leftover_text(monkeypatch, path, attribution):
    entry, _sender = _leftover(path, _source(MEMBER, "Mel", "member"))
    seen = _memory_author(monkeypatch, attribution, entry, entry.source)
    assert seen["id"] is None and seen["name"] == "unknown author"
    assert seen["turn_author"]["verified"] is False


@pytest.mark.parametrize("attribution", [False, True])
@pytest.mark.parametrize("path", PATHS)
def test_memory_gets_no_owner_id_when_the_same_id_folds_with_another_role(monkeypatch, path, attribution):
    """A fold that agrees on the id but not on the role is not the opener's either."""
    entry, sender = _leftover(path, _source(OWNER, "Olga", "member"))
    assert sender == {"sender_role": "member", "sender_id": ""}
    assert _memory_author(monkeypatch, attribution, entry, entry.source)["id"] is None


@pytest.mark.parametrize("attribution", [False, True])
@pytest.mark.parametrize("path", PATHS)
def test_memory_keeps_the_owner_for_their_own_leftover_text(monkeypatch, path, attribution):
    entry, _sender = _leftover(path, _source(OWNER, "Olga", "owner"))
    seen = _memory_author(monkeypatch, attribution, entry, entry.source)
    assert (seen["id"], seen["name"]) == (OWNER, "Olga")


@pytest.mark.parametrize("attribution", [False, True])
@pytest.mark.parametrize("path", PATHS)
def test_memory_keeps_the_person_in_a_one_to_one_chat(monkeypatch, path, attribution):
    entry, _sender = _leftover(path, _source(OWNER, "Olga", "", chat_type="dm"), opener_role="")
    assert _memory_author(monkeypatch, attribution, entry, entry.source)["id"] == OWNER


@pytest.mark.parametrize("attribution", [False, True])
def test_memory_gets_no_owner_id_for_an_eventless_follow_up_with_a_members_steer(monkeypatch, attribution):
    """Below the depth cap the leftover steer runs with no event of its own."""
    _runner, _adapter, opener, _steer = _folded(_source(MEMBER, "Mel", "member"))
    session_context.bind_followup_turn_sender(None, opener.source, False)
    seen = _memory_author(monkeypatch, attribution, None, opener.source)
    assert seen["id"] is None and seen["name"] == "unknown author"


@pytest.mark.parametrize("attribution", [False, True])
def test_memory_gets_no_owner_id_for_unattributed_interrupt_text(monkeypatch, attribution):
    """Interrupt text has no known writer, even when only the owner's own steer was folded."""
    _runner, _adapter, opener, _steer = _folded(_source(OWNER, "Olga", "owner"))
    session_context.bind_followup_turn_sender(None, opener.source, True)
    assert session_context.turn_sender_hook_kwargs() == {"sender_role": "member", "sender_id": ""}
    assert _memory_author(monkeypatch, attribution, None, opener.source)["id"] is None


@pytest.mark.parametrize("attribution", [False, True])
@pytest.mark.parametrize("role, chat_type", [("owner", "group"), ("", "dm")])
def test_memory_keeps_the_person_for_their_own_eventless_steer(monkeypatch, attribution, role, chat_type):
    _runner, _adapter, opener, _steer = _folded(_source(OWNER, "Olga", role, chat_type=chat_type),
                                                opener_role=role)
    session_context.bind_followup_turn_sender(None, opener.source, False)
    seen = _memory_author(monkeypatch, attribution, None, opener.source)
    assert (seen["id"], seen["name"]) == (OWNER, "Olga")


def _at_the_depth_limit(monkeypatch, attribution, *, interrupted, pending):
    """The real follow-up function at the recursion cap, in the owner's own turn (nobody else folded in):
    it requeues event-less *pending* and returns before the turn's sender is ever downgraded.
    Returns (the queue entry, the sender its turn runs with, what memory sees)."""
    owner = _source(OWNER, "Olga", "owner")
    opener = MessageEvent(text="long task", source=owner)
    adapter = SimpleNamespace(_pending_messages={})
    conversation = SimpleNamespace(queued_events=[])

    class Runner(GatewayRunner):
        def _session_state(self, key):
            return SimpleNamespace(turn=SimpleNamespace(running_event=lambda: opener), conversation=conversation)

        def _pinned_channel_inputs(self, key, prompt, source, internal=False):
            return None, source

        def _delivery_adapter_for(self, source):
            return adapter

    runner = object.__new__(Runner)
    result = {"final_response": "done", "messages": [], "interrupted": interrupted}
    turn_ctx = SimpleNamespace(
        source=owner, session_id="s", session_key=KEY, run_generation=None,
        _interrupt_depth=runner._MAX_INTERRUPT_DEPTH, history=[], _status_thread_metadata=None,
        result_holder=[result])

    async def play():
        session_context.set_session_vars(
            session_key=KEY, platform="whatsapp",
            **session_context.turn_sender_vars(SimpleNamespace(source=owner), opener))
        await runner._run_agent_queued_followup(turn_ctx, adapter, pending, None, result, result, None)
        entry = adapter._pending_messages[KEY]
        session_context.bind_followup_turn_sender(entry, entry.source, False)
        return entry, session_context.turn_sender_hook_kwargs()

    import asyncio
    entry, sender = asyncio.run(play())
    assert entry.text == pending
    return entry, sender, _memory_author(monkeypatch, attribution, entry, entry.source)


@pytest.mark.parametrize("attribution", [False, True])
def test_interrupt_text_requeued_at_the_depth_limit_is_not_the_owners(monkeypatch, attribution):
    """Review (Vex, PR #82): repeated interruptions reach the follow-up limit, which requeues the interrupt
    text before the interrupted turn's sender is downgraded. Nobody verified who wrote it."""
    entry, sender, seen = _at_the_depth_limit(monkeypatch, attribution, interrupted=True, pending="stop that")
    assert entry._mixed_senders is True
    assert sender == {"sender_role": "member", "sender_id": ""}
    assert sender_metadata(entry, entry.source).get("sender", {}).get("trusted") is not True
    assert seen["id"] is None and seen["name"] == "unknown author"


@pytest.mark.parametrize("attribution", [False, True])
def test_the_owners_own_steer_requeued_at_the_depth_limit_stays_theirs(monkeypatch, attribution):
    """Not interrupted: the event-less text is the owner's own leftover steer."""
    entry, sender, seen = _at_the_depth_limit(monkeypatch, attribution, interrupted=False, pending="also the garage")
    assert entry._mixed_senders is False
    assert sender == {"sender_role": "owner", "sender_id": OWNER}
    assert (seen["id"], seen["name"]) == (OWNER, "Olga")


def test_a_first_turn_keeps_its_author_flags():
    """Without a follow-up source nothing but the event decides: an ordinary human event has no flags."""
    plain = MessageEvent(text="x", source=_source(OWNER, "Olga", "owner"))
    assert GatewayRunner._plugin_author_turn_kwargs(plain) == {}
    assert GatewayRunner._plugin_author_turn_kwargs(None) == {}
    plain._mixed_senders = True
    assert GatewayRunner._plugin_author_turn_kwargs(plain) == {"unknown_author": True}
