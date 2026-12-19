"""Who a turn's request belongs to, for memory and for what the turn creates (found after r42, 2026-12-19).

Three ways the chat user of the message that OPENED a turn was taken for the one asking:

- a turn the gateway made itself (a wake after a background job, a notice, a heartbeat) handed that user's id
  to the memory provider's ``on_turn_start``, so a privacy plugin could treat nobody's turn as that person's
  own request;
- a scheduled job created after another person's message was folded into the turn, or by a gateway-made
  turn, was credited to the opener (``origin.user_id``), and a plugin that trusts a job by its creator followed;
- the leftover-text check compared ids only: now a non-empty id AND the same role.

Made-up people throughout."""

from types import SimpleNamespace

import pytest

from agent import recall_scope
from agent.plugin_author import PluginAuthor
from agent.turn_context import _memory_turn_start_and_prefetch
from gateway import session_context
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.run_turn_runner import TurnRunner
from gateway.sender_attribution import sender_metadata
from gateway.session import SessionContext, SessionSource
from gateway.turn_context import TurnContext
from tools import cronjob_job_args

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


def _bind(event):
    """Bind *event*'s turn the way the gateway does (GatewayRunner._set_session_env)."""
    context = SessionContext(source=event.source, connected_platforms=[], home_channels={})
    context._ingress_event = event
    context.session_key = KEY
    runner = object.__new__(GatewayRunner)
    return runner._set_session_env(context)


def _memory_author(monkeypatch, attribution, event):
    """What a memory provider's ``on_turn_start`` gets for *event*'s turn: the gateway's author flags, its
    ``turn_author`` construction (TurnRunner) and the agent's hand-over to the memory manager."""
    monkeypatch.setattr(recall_scope, "attribution_enabled", lambda config=None: attribution)
    monkeypatch.setattr(recall_scope, "author_id_redactor", lambda config=None: (lambda p, u: str(u or "")))
    flags = GatewayRunner._plugin_author_turn_kwargs(event)
    seen = {}

    class _Memory:
        def on_turn_start(self, turn, query, *, author_id=None, author_name=None, author_is_bot=False):
            seen.update(id=author_id, name=author_name, is_bot=author_is_bot)

        def prefetch_all(self, query, session_id=None):
            return ""

    class _Agent:
        _memory_manager, _user_turn_count, session_id = _Memory(), 1, "s"

        def run_conversation(self, message, *, turn_author=None, **_kw):
            _memory_turn_start_and_prefetch(self, message, turn_author)
            return {}

    ctx = TurnContext(source=event.source, message=event.text or "x", session_key=KEY, session_id="s",
                      persist_user_display_metadata=sender_metadata(event, event.source) or None,
                      unknown_author=flags.get("unknown_author", False),
                      plugin_author=flags.get("plugin_author"))
    TurnRunner(SimpleNamespace(_consume_pending_native_image_paths=lambda key: []), ctx) \
        ._run_conversation_with_approval(_Agent(), [], None, None, None)
    return seen


# ── memory: a gateway-made turn is nobody's request ──────────────────────────────────────────────────────


@pytest.mark.parametrize("attribution", [False, True])
@pytest.mark.parametrize("chat_type, role", [("group", "owner"), ("dm", "")])
def test_memory_gets_no_user_id_for_a_gateway_made_turn(monkeypatch, attribution, chat_type, role):
    wake = MessageEvent(text="[background job finished]", source=_source(role=role, chat_type=chat_type),
                        internal=True)
    seen = _memory_author(monkeypatch, attribution, wake)
    assert seen["id"] is None and seen["name"] == "unknown author"


@pytest.mark.parametrize("attribution", [False, True])
@pytest.mark.parametrize("chat_type, role", [("group", "owner"), ("group", "member"), ("dm", "")])
def test_memory_keeps_the_person_for_a_message_they_typed(monkeypatch, attribution, chat_type, role):
    typed = MessageEvent(text="what is on tomorrow?", source=_source(role=role, chat_type=chat_type),
                         message_id="m1")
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


# ── what a turn creates is credited to its current requester ─────────────────────────────────────────────


def _credit():
    origin = cronjob_job_args._origin_from_env() or {}
    return origin.get("user_id"), cronjob_job_args._changer_from_context()["user_id"]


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
    # the route is untouched: the job still belongs to this chat
    assert cronjob_job_args._origin_from_env()["chat_id"] == GROUP


def test_a_job_made_by_a_gateway_made_turn_is_credited_to_nobody():
    _bind(MessageEvent(text="[background job finished]", source=_source(), internal=True))
    # the tool-hook sender is as before; only the credit changes
    assert session_context.turn_sender_hook_kwargs() == {"sender_role": "owner", "sender_id": OWNER}
    assert session_context.turn_requester_id() == ""
    assert _credit() == (None, "")


def test_a_job_made_after_interrupt_text_joined_is_credited_to_nobody():
    _bind(MessageEvent(text="long task", source=_source(), message_id="m1"))
    session_context.bind_followup_turn_sender(None, _source(), True)
    assert _credit() == (None, "")


def test_a_members_own_queued_message_credits_the_member_not_the_opener():
    _bind(MessageEvent(text="long task", source=_source(), message_id="m1"))
    queued = MessageEvent(text="remind us on Friday", source=_source(MEMBER, "Mel", "member"), message_id="m2")
    session_context.bind_followup_turn_sender(queued, queued.source, False)
    assert _credit() == (MEMBER, MEMBER)


def test_a_typed_follow_up_after_a_gateway_made_turn_is_a_request_again():
    _bind(MessageEvent(text="[background job finished]", source=_source(), internal=True))
    typed = MessageEvent(text="remind me at 7", source=_source(), message_id="m2")
    session_context.bind_followup_turn_sender(typed, typed.source, False)
    assert _credit() == (OWNER, OWNER)


def test_outside_a_gateway_turn_the_sessions_user_stands(monkeypatch):
    """No turn bound here (CLI, a process-env session): unchanged."""
    assert session_context.turn_requester_id() is None
    assert cronjob_job_args._requester_id("u-from-session") == "u-from-session"


# ── the leftover-text check: a non-empty id and the same role ────────────────────────────────────────────


def test_turn_sender_is_needs_the_same_non_empty_id_and_the_same_role():
    _bind(MessageEvent(text="long task", source=_source(), message_id="m1"))
    assert session_context.turn_sender_is(_source()) is True
    assert session_context.turn_sender_is(_source(role="member")) is False     # same id, another role
    assert session_context.turn_sender_is(_source(MEMBER, "Mel", "owner")) is False
    assert session_context.turn_sender_is(_source(user_id="")) is False
    session_context.downgrade_turn_sender()
    assert session_context.turn_sender_is(_source()) is False


def test_a_turn_whose_opener_has_no_id_is_nobodys():
    """The theoretical gap of the id-only compare: "" == "" used to keep the opener."""
    nobody = _source(user_id="", role="")
    _bind(MessageEvent(text="long task", source=nobody, message_id="m1"))
    assert session_context.turn_sender_is(nobody) is False
    assert GatewayRunner._plugin_author_turn_kwargs(None, nobody) == {"unknown_author": True}


def test_no_turn_bound_is_nobodys():
    assert session_context.turn_sender_is(_source()) is False
