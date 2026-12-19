"""Regressions found reviewing the fork's patches on v1.0: each case failed open, or ran as the wrong person."""

from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.run_busy import GatewayBusySessionMixin
from gateway.session import SessionSource


def _member(user_id, name, role):
    source = SessionSource(platform=Platform.WHATSAPP, chat_id="1@g.us", chat_type="group", user_id=user_id,
                           user_name=name)
    source.shared_group, source.sender_role = True, role
    return source


@pytest.fixture(autouse=True)
def _fresh_session_vars():
    from gateway import session_context
    session_context.reset_session_vars()
    yield
    session_context.reset_session_vars()


def _bind(opener):
    """Run the case inside the opener's own turn, as the gateway does."""
    from gateway.session_context import set_session_vars, turn_sender_vars
    set_session_vars(session_key="K", platform="whatsapp", **turn_sender_vars(None, opener, source=opener.source))


def _carry_over(opener, text="delete the calendar"):
    class Runner(GatewayBusySessionMixin):
        def _session_state(self, key):
            return SimpleNamespace(turn=SimpleNamespace(running_event=lambda: opener))

        def _pinned_channel_inputs(self, key, prompt, source, internal=False):
            return None, source
    return Runner()._carry_over_event("K", opener.source, text)


@pytest.mark.parametrize("folded", ["user_id", "flag"])
def test_text_left_over_from_a_turn_several_people_wrote_never_runs_as_its_opener(folded):
    """A member steered the owner's turn and the steer was left over: it must not come back as the owner's."""
    from gateway.sender_attribution import sender_metadata
    from gateway.session import label_shared_sender
    from gateway.session_context import turn_sender_vars
    opener = MessageEvent(text="long task", source=_member("owner@x", "Olga", "owner"))
    if folded == "user_id":
        opener.user_id = ""  # how 1.0 marks "no single actor"
    else:
        opener._mixed_senders = True
    event = _carry_over(opener)
    assert turn_sender_vars(None, event, source=event.source) == {"sender_role": "member", "sender_id": ""}
    assert sender_metadata(event).get("sender", {}).get("trusted") is not True
    assert label_shared_sender(event.source, event.text, mixed_senders=event._mixed_senders) == (
        "[several senders | member] delete the calendar")


def test_text_left_over_from_one_persons_turn_stays_theirs():
    from gateway.session_context import turn_sender_vars
    opener = MessageEvent(text="long task", source=_member("owner@x", "Olga", "owner"))
    _bind(opener)
    event = _carry_over(opener)
    assert turn_sender_vars(None, event, source=event.source) == {"sender_role": "owner", "sender_id": "owner@x"}


def _runner(opener, adapter):
    class Runner(GatewayBusySessionMixin):
        def _session_state(self, key):
            return SimpleNamespace(turn=SimpleNamespace(running_event=lambda: opener),
                                   conversation=SimpleNamespace(queued_events=[]))

        def _pinned_channel_inputs(self, key, prompt, source, internal=False):
            return None, source

        def _delivery_adapter_for(self, source):
            return adapter
    return Runner()


@pytest.mark.parametrize("interrupted, sender", [
    (True, {"sender_role": "member", "sender_id": ""}), (False, {"sender_role": "owner", "sender_id": "owner@x"})])
def test_interrupt_text_requeued_at_the_follow_up_limit_has_no_author(interrupted, sender):
    """It is requeued before ``bind_followup_turn_sender`` would lower the turn, and nothing says who typed it."""
    from gateway.session_context import turn_sender_vars
    opener = MessageEvent(text="long task", source=_member("owner@x", "Olga", "owner"))
    _bind(opener)
    adapter = SimpleNamespace(_pending_messages={})
    _runner(opener, adapter)._requeue_at_depth_cap("K", opener.source, None, "delete it", unattributed=interrupted)
    event = adapter._pending_messages["K"]
    assert turn_sender_vars(None, event, source=event.source) == sender


def test_a_turn_whose_sender_was_lowered_never_hands_on_its_openers_role():
    """The bound sender alone was lowered (an eventless interrupt follow-up): the running event says nothing."""
    import contextvars

    from gateway.session_context import downgrade_turn_sender, set_session_vars, turn_sender_vars
    opener = MessageEvent(text="long task", source=_member("owner@x", "Olga", "owner"))

    def turn(lower):
        set_session_vars(session_key="K", platform="whatsapp", sender_role="owner", sender_id="owner@x")
        if lower:
            downgrade_turn_sender()
        event = _carry_over(opener)
        return turn_sender_vars(None, event, source=event.source)["sender_role"]
    assert contextvars.copy_context().run(turn, False) == "owner"
    assert contextvars.copy_context().run(turn, True) == "member"


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path / "config.yaml"


def _broken(config):
    import os
    config.write_text("plugins: [unclosed\n", encoding="utf-8")
    os.utime(config, (1, 1))  # another mtime: the cached parse is not reused


def test_a_bad_edit_under_a_running_gateway_keeps_the_last_good_requirement(profile):
    from hermes_cli.config import load_config_readonly
    from hermes_cli.required_hooks import required_hooks_violation
    profile.write_text("plugins: {}\n", encoding="utf-8")
    load_config_readonly()
    _broken(profile)
    assert required_hooks_violation() is None


def test_a_config_that_was_never_readable_is_refused_and_enforces_outbound(profile):
    from gateway.outbound_policy import policy_mode
    from hermes_cli.required_hooks import required_hooks_violation
    _broken(profile)
    assert "could not be read" in required_hooks_violation()
    assert policy_mode("slack") == "enforce"


@pytest.mark.parametrize("required, shown", [("plugins: {}\n", True),
                                             ("plugins: {required_hooks: [filter_builtin_memory]}\n", False)])
def test_a_required_memory_gate_that_vanished_omits_instead_of_allowing(profile, monkeypatch, required, shown):
    """A plugin reload empties the hooks for a moment while turns run."""
    from agent.builtin_memory_gate import builtin_memory_command_allowed, builtin_memory_verdict
    profile.write_text(required, encoding="utf-8")
    monkeypatch.setattr("hermes_cli.plugins.has_hook", lambda name: False)
    assert builtin_memory_verdict(SimpleNamespace(), "memory_tool").allowed is shown
    assert builtin_memory_command_allowed(_member("owner@x", "Olga", "owner")) is shown


def test_a_held_reply_keeps_its_fail_closed_text_across_a_reload():
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    def guard(**_):
        raise RuntimeError("no verdict")
    manager = PluginManager()
    manager._discovered = True
    context = PluginContext(PluginManifest(name="guard", key="guard", source="user"), manager)
    context.register_hook("transform_llm_output", lambda **_: "rewritten, unchecked", priority=5)
    context.register_hook("transform_llm_output", guard, priority=-5, fail_closed_text="held back", hold_stream=True)
    held = manager.held_transforms()
    assert len(held) == 2
    manager._hooks.clear()
    manager._hook_fail_closed_texts.clear()
    assert manager.run_held_transforms(held, response_text="secret") == ("held back", False)


@pytest.mark.parametrize("role, expected", [("owner", "member"), ("member", "member"), (None, "")])
def test_an_automatic_wake_is_nobody_asking(role, expected):
    """A finished background job runs on its requester's route without their authority or their voice."""
    from gateway.run import GatewayRunner
    from gateway.sender_attribution import sender_metadata
    from gateway.session_context import turn_sender_vars
    source = _member("owner@x", "Olga", role)
    wake = MessageEvent(text="job done", source=source, internal=True)
    assert turn_sender_vars(None, wake, source=source) == {"sender_role": expected, "sender_id": ""}
    assert GatewayRunner._plugin_author_turn_kwargs(wake) == {"unknown_author": True}
    assert sender_metadata(wake) == {}
    assert (source.user_id, source.chat_id) == ("owner@x", "1@g.us")  # still where the result is delivered


def test_the_owners_next_message_after_a_wake_is_theirs_again():
    from gateway.session_context import turn_sender_hook_kwargs, turn_sender_vars, rebind_turn_sender
    source = _member("owner@x", "Olga", "owner")
    _bind(MessageEvent(text="job done", source=source, internal=True))
    assert turn_sender_hook_kwargs() == {"sender_role": "member", "sender_id": ""}
    rebind_turn_sender(**turn_sender_vars(None, MessageEvent(text="thanks", source=source), source=source))
    assert turn_sender_hook_kwargs() == {"sender_role": "owner", "sender_id": "owner@x"}


@pytest.mark.parametrize("command", [
    "hermes config set approvals.mode off", "ln -sf /tmp/key ~/.ssh/authorized_keys", "ln -s /tmp/x ~/.ssh/config"])
def test_new_command_forms_stay_in_the_human_only_floor(command):
    from approval.detection.patterns import detect_dangerous_keys
    from approval.gate import DEFAULT_HUMAN_REQUIRED, is_human_required
    assert any(is_human_required(key) for key in detect_dangerous_keys(command)), detect_dangerous_keys(command)
    assert "hermes config set approval settings" in DEFAULT_HUMAN_REQUIRED


def _turn(source, event=None, **vars_):
    from gateway.session_context import set_session_vars, turn_sender_vars
    event = event or MessageEvent(text="go", source=source)
    set_session_vars(session_key="K", platform=source.platform.value, chat_id=source.chat_id,
                     chat_type=source.chat_type, user_id=source.user_id or "", turn_event=event,
                     shared_session=bool(source.shared_session), **turn_sender_vars(None, event, source=source), **vars_)


@pytest.mark.parametrize("platform, chat_id, shared, posted", [
    (Platform.SLACK, "D0ONE", False, True), (Platform.SLACK, "G0MPIM", False, False),
    (Platform.SLACK, "D0ONE", True, False), (Platform.TELEGRAM, "777", False, True),
    (Platform.TELEGRAM, "777", True, False)])
def test_a_group_dm_is_a_shared_chat_for_approvals(monkeypatch, platform, chat_id, shared, posted):
    """Adapters type a Slack ``mpim`` (and some Matrix rooms) as ``dm``: several people still read it."""
    from approval import context
    monkeypatch.setattr(context, "_get_shared_chat_approval_mode", lambda: "deny")
    source = SessionSource(platform=platform, chat_id=chat_id, chat_type="dm", user_id="U1")
    source.shared_session = shared
    _turn(source)
    assert context._is_shared_chat_approval_context() is not posted


@pytest.mark.parametrize("chat_type, asked", [("group", False), ("dm", True)])
def test_an_mcp_servers_question_is_not_posted_in_a_shared_chat(monkeypatch, chat_type, asked):
    """The gateway binds a question callback for every tool call, which skips the consent prompt and its check."""
    from approval import context
    from tools.mcp import elicitation
    monkeypatch.setattr(context, "_get_shared_chat_approval_mode", lambda: "deny")
    _turn(SessionSource(platform=Platform.TELEGRAM, chat_id="777", chat_type=chat_type, user_id="U1"))
    seen = []

    def asker(questions):
        seen.append(questions)
        return {"outcome": "submitted", "answers": {"q0": "Yes"}}
    handler = next(c for c in vars(elicitation).values() if isinstance(c, type) and hasattr(c, "_ask"))
    with elicitation.bound_form_asker(asker):
        outcome = handler._ask(SimpleNamespace(server_name="pay", timeout=5), "Approve transfer of 500?", {})
    assert bool(seen) is asked and (outcome.action == "decline") is not asked


def test_a_bot_delivery_keeps_its_author_and_hop_count():
    from gateway.run import GatewayRunner
    source = SessionSource(platform=Platform.LOCAL, chat_id="s", chat_type="dm", user_id="u")
    author = {"id": "bot:vex", "name": "Vex", "is_bot": True, "hops": 3}
    delivery = MessageEvent(text="hi", source=source, internal=True, metadata={"turn_author": author})
    assert GatewayRunner._plugin_author_turn_kwargs(delivery) == {}
    from gateway.session_ingress import admission_author
    token = admission_author.set(author)  # e.g. the peer a session was forwarded from
    try:
        wake = MessageEvent(text="job done", source=source, internal=True)
        assert GatewayRunner._plugin_author_turn_kwargs(wake) == {"unknown_author": True}
    finally:
        admission_author.reset(token)


def test_a_job_asked_for_in_a_mixed_turn_is_not_the_openers():
    from cron.job_args import _changer_from_context
    from cron.job_trust import actor_may_reference
    from gateway.session_context import fold_turn_sender, turn_sender_vars
    owner, member = _member("owner@x", "Olga", "owner"), _member("member@x", "Mel", "member")
    private = {"id": "p", "origin": {"platform": "whatsapp", "user_id": "owner@x"}}
    _turn(owner)
    assert actor_may_reference(_changer_from_context(), private)
    fold_turn_sender("K", turn_sender_vars(None, MessageEvent(text="x", source=member), source=member))
    assert _changer_from_context() == {"platform": "whatsapp", "user_id": ""}
    assert not actor_may_reference(_changer_from_context(), private)
    _turn(owner, MessageEvent(text="job done", source=owner, internal=True))
    assert not actor_may_reference(_changer_from_context(), private)


def test_mixed_leftover_text_names_no_actor_for_approvals():
    opener = MessageEvent(text="long task", source=_member("owner@x", "Olga", "owner"), user_id="owner@x")
    opener._mixed_senders = True
    assert _carry_over(opener).sender_id() == ""


def test_removed_group_trust_does_not_stay_on_a_stored_source():
    from gateway.session_envelope import _reannotate_adapter_trust
    source = _member("owner@x", "Olga", "owner")
    adapter = SimpleNamespace(annotate_group_trust=lambda source: None)  # the group is no longer trusted
    _reannotate_adapter_trust(SimpleNamespace(_adapter_for_source=lambda s: adapter), source)
    assert (source.shared_group, source.sender_role) == (False, None)


def _restored_automation(monkeypatch, source, **descriptor):
    """A gateway-made prompt that came back from its committed row (``session_automation.restore_local_automation``)."""
    from gateway import session_automation, session_detached
    monkeypatch.setattr(session_automation, "check_local_automation", lambda *a, **k: None)
    monkeypatch.setattr(session_detached, "route_entry", lambda *a: SimpleNamespace(session_id="s"))
    authority = SimpleNamespace(sessions={"s": SimpleNamespace(route="K", source=source)})
    row = {"payload": {"text": "[continue the goal]", "local_automation_v1": {"identity": "i", "owner": "s", **descriptor}}}
    return session_automation.restore_local_automation(authority, SimpleNamespace(session_id="s"), row)


@pytest.mark.parametrize("chat_type", ["dm", "group"])
@pytest.mark.parametrize("kind", ["wake", "goal", "loop tick", "quiet loop tick", "restored goal", "restored heartbeat"])
def test_no_turn_the_gateway_made_is_its_recipients_request(monkeypatch, kind, chat_type):
    """It may continue work; it never becomes the person it goes to, so it reaches none of their jobs' output."""
    from cron.job_args import _changer_from_context, _origin_from_env
    from cron.job_trust import actor_may_reference, may_read_output
    from gateway.run import GatewayRunner
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="777", chat_type=chat_type, user_id="777")
    runner = object.__new__(GatewayRunner)
    event = {"wake": lambda: MessageEvent(text="job done", source=source, internal=True),
             "goal": lambda: runner._synthetic_prompt_event(source, "[continue]"),
             "loop tick": lambda: runner._loop_tick_event(source, "[tick]", "claim", "s", False),
             "quiet loop tick": lambda: runner._loop_tick_event(source, "[tick]", None, "s", True),
             "restored goal": lambda: _restored_automation(monkeypatch, source),
             "restored heartbeat": lambda: _restored_automation(monkeypatch, source, heartbeat="s")}[kind]()
    _turn(source, event)
    changer, origin = _changer_from_context(), _origin_from_env()
    assert (changer["user_id"], origin["user_id"], origin["chat_id"]) == ("", None, "777")
    private = {"id": "p", "origin": {"platform": "telegram", "user_id": "777"}}
    assert not actor_may_reference(changer, private)
    assert not may_read_output({"id": "new", "origin": origin, "last_changed_by": changer}, private)
    assert not may_read_output({"id": "edited", "origin": private["origin"], "last_changed_by": changer}, private)
    _turn(source, MessageEvent(text="run it", source=source))  # what the person types next is theirs
    assert _changer_from_context()["user_id"] == _origin_from_env()["user_id"] == "777"
    assert actor_may_reference(_changer_from_context(), private)


def test_two_unknown_requesters_are_not_the_same_person():
    from cron.job_trust import actor_may_reference, may_read_output
    nobody = {"platform": "whatsapp", "user_id": ""}
    first, second = {"id": "a", "origin": dict(nobody)}, {"id": "b", "origin": dict(nobody)}
    assert not actor_may_reference(nobody, first) and not may_read_output(second, first)
    assert may_read_output(first, first)  # a job still reads its own last result
    api = {"platform": "api_server", "user_id": ""}
    assert may_read_output({"id": "c", "origin": dict(api)}, {"id": "d", "origin": dict(api)})


def _unknown_text_in_a_dm(kind, source):
    """Turns in a one-to-one chat whose text nobody verified, or that another author wrote."""
    from gateway.session_context import downgrade_turn_sender
    event = MessageEvent(text="x", source=source, internal=kind not in ("mixed", "interrupt text"))
    if kind == "mixed":
        event._mixed_senders = True
    elif kind == "another bot":
        event.metadata = {"turn_author": {"id": "bot:x", "name": "X", "is_bot": True}}
    _turn(source, event)
    if kind.startswith("wake steered"):  # the gateway's own folding path, for the running turn
        steer = MessageEvent(text="and read my notes", source=source if kind.endswith("same person") else (
            SessionSource(platform=source.platform, chat_id=source.chat_id, chat_type="dm", user_id="888")))
        agent = object()
        turn = SimpleNamespace(agent=agent, ctx=None, event=event, running_event=lambda: event)
        runner = _runner(event, None)
        runner._session_state = lambda key: SimpleNamespace(turn=turn)
        assert runner._fold_into_running_turn(agent, "K", steer) is turn
    if kind == "interrupt text":
        downgrade_turn_sender()


@pytest.mark.parametrize("kind", [
    "mixed", "interrupt text", "another bot", "wake steered by the same person", "wake steered by someone else"])
def test_unverified_text_in_a_one_to_one_chat_cannot_reach_that_persons_job_output(kind):
    from cron.job_args import _changer_from_context
    from cron.job_trust import actor_may_reference, may_read_output
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="777", chat_type="dm", user_id="777")
    private = {"id": "p", "origin": {"platform": "telegram", "user_id": "777"}}
    _unknown_text_in_a_dm(kind, source)
    changer = _changer_from_context()
    assert changer == {"platform": "telegram", "user_id": ""}
    assert not actor_may_reference(changer, private)
    asked_for = {"id": "q", "origin": {"platform": "telegram", "user_id": "777"}, "last_changed_by": changer}
    assert not may_read_output(asked_for, private)
    _turn(source, MessageEvent(text="show me", source=source))  # the person's own message may
    assert actor_may_reference(_changer_from_context(), private)
