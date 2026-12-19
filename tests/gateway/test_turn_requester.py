"""Who a turn's request belongs to, for tool hooks, for memory and for what the turn creates (found after r42,
2026-12-19).

Ways the chat user of the message that OPENED a turn was taken for the one asking:

- a turn the gateway made itself (a wake after a background job, a notice, a restart resume, a heartbeat, a goal
  continuation) ran with that user as its trusted sender, handed their id to the memory provider's
  ``on_turn_start``, and credited them with the jobs it made;
- a scheduled job created after another person's message was folded into the turn was credited to the opener
  (``origin.user_id``), and a plugin that trusts a job by its creator followed;
- jobs credited to nobody all looked like one person to ``cron.job_trust``;
- the leftover-text check compared ids only: now a non-empty id AND the same role.

Made-up people throughout."""

from types import SimpleNamespace

import pytest

from agent import recall_scope
from agent.plugin_author import PluginAuthor
from agent.turn_context import _memory_turn_start_and_prefetch
from cron import job_trust
from gateway import session_context
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.run_busy import GatewayBusySessionMixin
from gateway.run_turn_runner import TurnRunner
from gateway.sender_attribution import sender_metadata
from gateway.session import SessionContext, SessionSource
from gateway.turn_context import TurnContext
from cron import job_args as cronjob_job_args

OWNER, MEMBER, GROUP, KEY = "owner@made.up", "member@made.up", "123456@g.us", "made-up-session"


@pytest.fixture(autouse=True)
def _fresh_session_vars(monkeypatch):
    monkeypatch.setattr(session_context, "_session_context_engaged", session_context._session_context_engaged)
    session_context.reset_session_vars()
    yield
    session_context.reset_session_vars()


def _source(user_id=OWNER, name="Olga", role="owner", chat_type="group"):
    source = SessionSource(platform=Platform.WHATSAPP, chat_id=GROUP, chat_type=chat_type, user_id=user_id,
                           user_name=name)
    if role:
        source.shared_group, source.sender_role = True, role
    return source


def _wake(source=None):
    return MessageEvent(text="[background job finished]", source=source or _source(), internal=True)


def _goal_prompt(source=None):
    """A goal continuation or loop prompt, built by the gateway's own producer: NOT internal."""
    event = GatewayRunner._synthetic_prompt_event(source or _source(), "[continue the goal]")
    assert event.internal is False
    return event


def _heartbeat(source=None):
    """A heartbeat prompt as gateway/run_goals.py builds it: not internal, marked by its producer."""
    event = GatewayRunner._synthetic_prompt_event(source or _source(), "[heartbeat]")
    event._heartbeat_execution_started = False
    return event


def _accepted_heartbeat(source=None):
    event = MessageEvent(text="[heartbeat]", source=source or _source(), internal=True)
    event._heartbeat_session_id = "s"
    return event


GATEWAY_MADE = {"wake": _wake, "goal prompt": _goal_prompt, "heartbeat": _heartbeat,
                "accepted heartbeat": _accepted_heartbeat}


def _bind(event):
    """Bind *event*'s turn the way the gateway does (GatewayRunner._set_session_env)."""
    context = SessionContext(source=event.source, connected_platforms=[], home_channels={})
    context._ingress_event = context.turn_event = event  # build_session_context sets turn_event
    context.session_key = KEY
    runner = object.__new__(GatewayRunner)
    return runner._set_session_env(context)


def _memory_author(monkeypatch, attribution, event, source=None):
    """What a memory provider's ``on_turn_start`` gets for the turn of *event* (None: an event-less follow-up
    from *source*): the gateway's author flags, its ``turn_author`` construction (TurnRunner) and the agent's
    hand-over to the memory manager."""
    monkeypatch.setattr(recall_scope, "attribution_enabled", lambda config=None: attribution)
    monkeypatch.setattr(recall_scope, "author_id_redactor", lambda config=None: (lambda p, u: str(u or "")))
    source = source if source is not None else event.source
    flags = GatewayRunner._plugin_author_turn_kwargs(event, source if event is None else None)
    seen = {}

    class _Memory:
        def on_turn_start(self, turn, query, *, author_id=None, author_name=None, author_is_bot=False, **_kw):
            seen.update(id=author_id, name=author_name, is_bot=author_is_bot)

        def prefetch_all(self, query, session_id=None):
            return ""

    class _Agent:
        _memory_manager, _user_turn_count, session_id = _Memory(), 1, "s"

        def run_conversation(self, message, *, turn_author=None, **_kw):
            _memory_turn_start_and_prefetch(self, message, turn_author, "")
            return {}

    ctx = TurnContext(source=source, message=(event.text if event is not None else "") or "x", session_key=KEY,
                      session_id="s",
                      persist_user_display_metadata=(sender_metadata(event, source) or None) if event else None,
                      unknown_author=flags.get("unknown_author", False),
                      plugin_author=flags.get("plugin_author"))
    TurnRunner(SimpleNamespace(_consume_pending_native_image_paths=lambda key: []), ctx) \
        ._run_conversation_with_approval(_Agent(), [], None, None, None)
    return seen


def _credit():
    origin = cronjob_job_args._origin_from_env() or {}
    return origin.get("user_id"), cronjob_job_args._changer_from_context()["user_id"]


# ── a gateway-made turn has no human sender: tool hooks, stored sender, memory, job credit ──────────────


@pytest.mark.parametrize("kind", sorted(GATEWAY_MADE))
def test_a_gateway_made_turn_runs_with_no_persons_authority(kind):
    event = GATEWAY_MADE[kind]()
    assert session_context.event_has_no_human_sender(event) is True
    _bind(event)
    assert session_context.turn_sender_hook_kwargs() == {"sender_role": "member", "sender_id": ""}
    assert session_context.turn_sender_changed(event.source) is True
    assert sender_metadata(event, event.source) == {}
    assert session_context.turn_requester_id() == ""
    assert _credit() == (None, "")
    # the route is untouched: what it makes still belongs to this chat
    assert cronjob_job_args._origin_from_env()["chat_id"] == GROUP


@pytest.mark.parametrize("kind", sorted(GATEWAY_MADE))
def test_a_gateway_made_turn_in_a_one_to_one_chat_has_no_role_and_no_id(kind):
    event = GATEWAY_MADE[kind](_source(role="", chat_type="dm"))
    _bind(event)
    assert session_context.turn_sender_hook_kwargs() == {"sender_role": "", "sender_id": ""}
    # A wake there still continues the person's own work (test_an_untouched_wake_in_a_persons_own_chat…).
    assert _credit() == ((OWNER, OWNER) if event.internal else (None, ""))


@pytest.mark.parametrize("attribution", [False, True])
@pytest.mark.parametrize("kind", sorted(GATEWAY_MADE))
@pytest.mark.parametrize("chat_type, role", [("group", "owner"), ("dm", "")])
def test_memory_gets_no_user_id_for_a_gateway_made_turn(monkeypatch, attribution, kind, chat_type, role):
    event = GATEWAY_MADE[kind](_source(role=role, chat_type=chat_type))
    seen = _memory_author(monkeypatch, attribution, event)
    assert seen["id"] is None and seen["name"] == "unknown author"


@pytest.mark.parametrize("attribution", [False, True])
@pytest.mark.parametrize("kind", sorted(GATEWAY_MADE))
def test_leftover_text_of_a_gateway_made_turn_does_not_get_the_owner_back(monkeypatch, attribution, kind):
    """An event-less continuation (a leftover steer, or its requeued entry) of a turn nobody typed."""
    event = GATEWAY_MADE[kind]()
    _bind(event)
    session_context.bind_followup_turn_sender(None, event.source, False)
    assert session_context.turn_sender_hook_kwargs() == {"sender_role": "member", "sender_id": ""}
    assert _memory_author(monkeypatch, attribution, None, event.source)["id"] is None
    assert _credit() == (None, "")

    class Runner(GatewayBusySessionMixin):
        def _session_state(self, key):
            return SimpleNamespace(turn=SimpleNamespace(running_event=lambda: event))

        def _pinned_channel_inputs(self, key, prompt, source, internal=False):
            return None, source

    entry = Runner()._carry_over_event(KEY, event.source, "and one more thing")
    assert entry._mixed_senders is True
    assert _memory_author(monkeypatch, attribution, entry)["id"] is None


@pytest.mark.parametrize("attribution", [False, True])
@pytest.mark.parametrize("kind", sorted(GATEWAY_MADE))
def test_a_message_a_person_types_after_a_gateway_made_turn_is_theirs_again(monkeypatch, attribution, kind):
    _bind(GATEWAY_MADE[kind]())
    typed = MessageEvent(text="remind me at 7", source=_source(), message_id="m2")
    session_context.bind_followup_turn_sender(typed, typed.source, False)
    assert session_context.turn_sender_hook_kwargs() == {"sender_role": "owner", "sender_id": OWNER}
    assert _credit() == (OWNER, OWNER)
    seen = _memory_author(monkeypatch, attribution, typed)
    assert (seen["id"], seen["name"]) == (OWNER, "Olga")


@pytest.mark.parametrize("attribution", [False, True])
@pytest.mark.parametrize("chat_type, role", [("group", "owner"), ("group", "member"), ("dm", "")])
def test_memory_keeps_the_person_for_a_message_they_typed(monkeypatch, attribution, chat_type, role):
    typed = MessageEvent(text="what is on tomorrow?", source=_source(role=role, chat_type=chat_type),
                         message_id="m1")
    assert session_context.event_has_no_human_sender(typed) is False
    seen = _memory_author(monkeypatch, attribution, typed)
    assert (seen["id"], seen["name"]) == (OWNER, "Olga")


def test_a_plugin_authored_turn_keeps_its_plugin_author(monkeypatch):
    """Non-human provenance that was established stays as it is: the plugin's named agent, as a bot."""
    author = PluginAuthor("made-up-plugin", "agent-made-up", "Robo")
    event = MessageEvent(text="result", source=_source(), internal=True)
    event._plugin_author = author
    assert GatewayRunner._plugin_author_turn_kwargs(event) == {"plugin_author": author}
    seen = _memory_author(monkeypatch, True, event)
    assert seen["id"] != OWNER and seen["is_bot"] is True
    _bind(event)
    assert session_context.turn_sender_hook_kwargs() == {"sender_role": "", "sender_id": ""}


# ── what a turn creates is credited to its current requester ─────────────────────────────────────────────


def test_a_job_the_owner_asks_for_is_credited_to_the_owner():
    _bind(MessageEvent(text="remind me at 7", source=_source(), message_id="m1"))
    assert session_context.turn_requester_id() == OWNER
    assert _credit() == (OWNER, OWNER)


def test_a_job_made_after_a_members_message_was_folded_in_is_credited_to_nobody():
    _bind(MessageEvent(text="long task", source=_source(), message_id="m1"))
    member = MessageEvent(text="and post his notes every day", source=_source(MEMBER, "Mel", "member"))
    session_context.fold_turn_sender(KEY, session_context.turn_sender_vars(member, member))
    assert session_context.turn_requester_id() == ""
    assert _credit() == (None, "")
    assert cronjob_job_args._origin_from_env()["chat_id"] == GROUP


def test_a_job_made_after_interrupt_text_joined_is_credited_to_nobody():
    _bind(MessageEvent(text="long task", source=_source(), message_id="m1"))
    session_context.bind_followup_turn_sender(None, _source(), True)
    assert _credit() == (None, "")


def test_a_members_own_queued_message_credits_the_member_not_the_opener():
    _bind(MessageEvent(text="long task", source=_source(), message_id="m1"))
    queued = MessageEvent(text="remind us on Friday", source=_source(MEMBER, "Mel", "member"), message_id="m2")
    session_context.bind_followup_turn_sender(queued, queued.source, False)
    assert _credit() == (MEMBER, MEMBER)


def test_outside_a_gateway_turn_the_sessions_user_stands():
    """No turn bound here (CLI, a process-env session): unchanged."""
    assert session_context.turn_requester_id() is None
    assert cronjob_job_args._requester_id("u-from-session") == "u-from-session"


# ── jobs credited to nobody are not one person's jobs ────────────────────────────────────────────────────

ALICE = {"platform": "whatsapp", "chat_id": "a@lid", "user_id": "alice@made.up"}
NOBODY = {"platform": "whatsapp", "chat_id": GROUP, "user_id": None}
NOBODY_CHANGED = {"platform": "whatsapp", "user_id": ""}


@pytest.mark.parametrize("reader, source, allowed", [
    # two jobs that nobody is credited with never read each other
    ({"id": "r", "origin": NOBODY}, {"id": "s", "origin": NOBODY}, False),
    ({"id": "r", "origin": NOBODY}, {"id": "s", "origin": ALICE}, False),
    ({"id": "r", "origin": ALICE}, {"id": "s", "origin": NOBODY}, False),
    # a known person's job that an unknown turn changed, on either side
    ({"id": "r", "origin": ALICE, "last_changed_by": NOBODY_CHANGED}, {"id": "s", "origin": ALICE}, False),
    ({"id": "r", "origin": ALICE}, {"id": "s", "origin": ALICE, "last_changed_by": NOBODY_CHANGED}, False),
    ({"id": "r", "origin": NOBODY, "last_changed_by": NOBODY_CHANGED},
     {"id": "s", "origin": NOBODY, "last_changed_by": NOBODY_CHANGED}, False),
    # unchanged: its own earlier output, one person's jobs, the operator's job, a scheduled run's or the
    # HTTP API's change
    ({"id": "s", "origin": NOBODY}, {"id": "s", "origin": NOBODY}, True),
    ({"id": "r", "origin": ALICE}, {"id": "s", "origin": ALICE}, True),
    ({"id": "r", "origin": None}, {"id": "s", "origin": NOBODY}, True),
    ({"id": "r", "origin": ALICE, "last_changed_by": {"platform": "local", "user_id": ""}},
     {"id": "s", "origin": ALICE}, True),
    ({"id": "r", "origin": ALICE, "last_changed_by": {"platform": "cron", "user_id": ""}},
     {"id": "s", "origin": ALICE, "last_changed_by": {"platform": "cron", "user_id": ""}}, False),
])
def test_a_job_credited_to_nobody_shares_output_with_no_other_job(reader, source, allowed):
    assert job_trust.may_read_output(reader, source) is allowed


def test_an_unknown_turn_cannot_point_a_job_at_another_jobs_output():
    unknown = {"platform": "whatsapp", "user_id": ""}
    assert job_trust.actor_may_reference(unknown, {"id": "s", "origin": NOBODY}) is False
    assert job_trust.actor_may_reference(unknown, {"id": "s", "origin": ALICE}) is False
    alice = {"platform": "whatsapp", "user_id": ALICE["user_id"]}
    assert job_trust.actor_may_reference(alice, {"id": "s", "origin": NOBODY}) is False
    assert job_trust.actor_may_reference(alice, {"id": "s", "origin": ALICE}) is True
    assert job_trust.actor_may_reference({"platform": "local", "user_id": ""}, {"id": "s", "origin": NOBODY}) is True


# ── the leftover-text check: a non-empty id and the same role ────────────────────────────────────────────


def test_the_turns_person_needs_the_same_non_empty_id_and_the_same_role():
    _bind(MessageEvent(text="long task", source=_source(), message_id="m1"))
    assert session_context.turn_sender_changed(_source()) is False
    assert session_context.turn_sender_changed(_source(role="member")) is True     # same id, another role
    assert session_context.turn_sender_changed(_source(MEMBER, "Mel", "owner")) is True
    assert session_context.turn_sender_changed(_source(user_id="")) is True
    session_context.downgrade_turn_sender()
    assert session_context.turn_sender_changed(_source()) is True


def test_a_turn_whose_opener_has_no_id_is_nobodys():
    """The theoretical gap of the id-only compare: "" == "" used to keep the opener."""
    nobody = _source(user_id="", role="")
    _bind(MessageEvent(text="long task", source=nobody, message_id="m1"))
    assert session_context.turn_sender_changed(nobody) is True
    assert GatewayRunner._plugin_author_turn_kwargs(None, nobody) == {"unknown_author": True}


def test_no_turn_bound_is_nobodys():
    assert session_context.turn_sender_changed(_source()) is True


@pytest.mark.parametrize("kind, kept", [("wake", True), ("goal prompt", False), ("heartbeat", False)])
def test_an_untouched_wake_in_a_persons_own_chat_continues_their_work(kind, kept):
    """1.0: their jobs stay theirs after a background result. A group, and any text that joins, is nobody's (above)."""
    source = _source(role="", chat_type="dm")
    _bind(GATEWAY_MADE[kind](source))
    assert _credit() == ((OWNER, OWNER) if kept else (None, ""))
