"""``approvals.answer_from``: under ``channel`` only a messaging chat's own channel may approve its requests, and nothing
another client says takes questions away from such a chat. ``any`` (the default) stays as it was. The setting is read from
the real config.yaml, per request."""

import threading

import hermes_yaml as yaml
import pytest

from approval import answer_from, context as approval_context, gate, gateway_wait, shared_chat
from approval.gate import is_approved, resolve_gateway_approval, resolve_gateway_approval_card
from gateway.session_context import clear_session_vars, set_session_vars
from gateway.session_detached import detached_key
from hermes_constants import get_hermes_home
from tests.waiting import wait_until
from tools.builtin.files.guards import _request_protected_instruction_approval

SLACK = "agent:main:slack:dm:D0MADEUP"
LOCAL = "agent:main:local:dm:made-up"
KEY = "recursive delete"
SETTINGS = {"default": {}, "any": {"answer_from": "any"}, "channel": {"answer_from": "channel"}}


def configure(**approvals):
    (get_hermes_home() / "config.yaml").write_text(
        yaml.safe_dump({"approvals": {"mode": "manual", "timeout": 20, **approvals}}), encoding="utf-8")


def saved_allowlist():
    return yaml.safe_load((get_hermes_home() / "config.yaml").read_text(encoding="utf-8")).get("command_allowlist") or []


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    from gateway import session_context
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    for name in ("HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", "HERMES_INTERACTIVE", "HERMES_SESSION_PLATFORM"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setattr(session_context, "_session_context_engaged", session_context._session_context_engaged)
    gate._gateway_queues.clear()
    yield
    gate._gateway_queues.clear()
    for key in (SLACK, LOCAL):
        gate.clear_session(key)


class Asked:
    """One dangerous command waiting for its answer on an agent thread, inside a turn bound as the gateway binds it."""

    def __init__(self, session_key, platform, command="rm -rf build", chat_type="dm", chat_id="D0MADEUP"):
        self.shown, self.result = [], None

        def turn():
            token = approval_context.set_current_session_key(session_key)
            tokens = set_session_vars(platform=platform, chat_id=chat_id, chat_type=chat_type, user_id="U1",
                                      session_key=session_key)
            try:
                self.result = gate.check_all_command_guards(command, "local")
            finally:
                clear_session_vars(tokens)
                approval_context.reset_current_session_key(token)
        gate.register_gateway_notify(session_key, self.shown.append)
        self.key, self.thread = session_key, threading.Thread(target=turn, daemon=True)
        self.thread.start()
        wait_until(lambda: self.shown or not self.thread.is_alive())

    @property
    def request_id(self):
        return self.shown[0]["request_id"]

    def approved(self):
        self.thread.join(20)
        gate.unregister_gateway_notify(self.key)
        return self.result["approved"]


@pytest.mark.parametrize("setting", ["default", "any"])
@pytest.mark.parametrize("choice", ["once", "session", "always"])
def test_any_takes_every_clients_answer_as_before(setting, choice):
    configure(**SETTINGS[setting])
    asked = Asked(SLACK, "slack")
    assert "answer_in" not in asked.shown[0] and asked.shown[0]["allow_permanent"] is True
    assert resolve_gateway_approval(SLACK, choice, request_id=asked.request_id) == 1
    assert asked.approved() is True
    assert is_approved(SLACK, KEY) is (choice != "once")
    assert bool(saved_allowlist()) is (choice == "always")


@pytest.mark.parametrize("choice", ["once", "session", "always", "approve", "yes"])
@pytest.mark.parametrize("select", [{}, {"resolve_all": True}, "id"])
def test_an_approval_that_does_not_say_it_came_from_the_channel_settles_nothing(choice, select):
    """The default of the resolver itself: a caller added later that says nothing is refused too."""
    configure(answer_from="channel")
    asked = Asked(SLACK, "slack")
    selection = {"request_id": asked.request_id} if select == "id" else select
    assert resolve_gateway_approval(SLACK, choice, **selection) == 0
    assert gate.has_blocking_approval(SLACK)
    assert [p["request_id"] for p in gate.list_gateway_approvals(SLACK)] == [asked.request_id]  # still shown
    assert resolve_gateway_approval(SLACK, "deny", **selection) == 1  # a refusal counts from everywhere
    assert asked.approved() is False
    assert not is_approved(SLACK, KEY) and saved_allowlist() == []


@pytest.mark.parametrize("choice", ["once", "session", "always"])
@pytest.mark.parametrize("how", ["button", "typed"])
def test_the_channel_itself_gives_every_answer(choice, how):
    configure(answer_from="channel")
    asked = Asked(SLACK, "slack")
    assert asked.shown[0]["answer_in"] == "slack"
    if how == "button":
        gate.restrict_gateway_approval_card_to_deny(SLACK, asked.request_id, restricted=False)
        assert resolve_gateway_approval_card(SLACK, choice, asked.request_id) == 1
    else:
        assert gate.approve_gateway_text_requests(SLACK, choice, [asked.request_id], from_channel=True) == 1
    assert asked.approved() is True
    assert is_approved(SLACK, KEY) is (choice != "once")
    assert bool(saved_allowlist()) is (choice == "always")


def test_always_from_a_chat_without_a_channel_is_once_and_reaches_no_other_chat():
    configure(answer_from="channel")
    asked = Asked(LOCAL, "local")
    assert asked.shown[0]["allow_permanent"] is False and "answer_in" not in asked.shown[0]
    assert resolve_gateway_approval(LOCAL, "always") == 1
    assert asked.approved() is True
    assert saved_allowlist() == [] and not is_approved(LOCAL, KEY) and not is_approved(SLACK, KEY)


def test_session_from_a_chat_without_a_channel_stays_in_that_chat():
    configure(answer_from="channel")
    asked = Asked(LOCAL, "local")
    assert resolve_gateway_approval(LOCAL, "session") == 1
    assert asked.approved() is True
    assert is_approved(LOCAL, KEY) and not is_approved(SLACK, KEY)


def test_a_permanent_grant_given_before_stays_valid():
    configure()
    asked = Asked(SLACK, "slack")
    resolve_gateway_approval(SLACK, "always")
    assert asked.approved() is True
    before = saved_allowlist()
    config = yaml.safe_load((get_hermes_home() / "config.yaml").read_text(encoding="utf-8"))
    config["approvals"]["answer_from"] = "channel"
    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    assert before and is_approved(SLACK, KEY) and is_approved("agent:main:telegram:dm:7", KEY)


@pytest.mark.parametrize(("key", "platform"), [
    ("agent:main:local:dm:x", "slack"), ("bare-session-id", "telegram"), ("agent:work:whatsapp:dm:1", "local"),
    ("agent:main:canvas:dm:1", ""), ("agent:main:slack:dm:D1", "api_server")])
def test_either_sign_of_a_messaging_chat_protects_it(key, platform):
    """Its session key or the turn's platform: one that is missing or says otherwise doesn't open the request."""
    configure(answer_from="channel")
    asked = Asked(key, platform)
    assert asked.shown[0]["answer_in"]
    assert resolve_gateway_approval(key, "once") == 0
    assert resolve_gateway_approval(key, "deny") == 1
    assert asked.approved() is False


def test_a_conversation_its_chat_moved_past_has_no_channel():
    """After ``/new`` in the chat it goes on in the apps: answered there, but "always" is worth "once"."""
    configure(answer_from="channel")
    key = detached_key(SLACK, "20260101_old")
    asked = Asked(key, "local")
    assert "answer_in" not in asked.shown[0] and not answer_from.yolo_refusal(key)
    assert resolve_gateway_approval(key, "always") == 1
    assert asked.approved() is True and not saved_allowlist() and not is_approved(SLACK, KEY)


@pytest.mark.parametrize(("setting", "written"), [("any", True), ("channel", False)])
def test_the_local_panel_does_not_open_a_protected_instruction_file(monkeypatch, setting, written):
    configure(answer_from=setting)
    monkeypatch.delenv("HERMES_EXEC_ASK")
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback", lambda: lambda *_a, **_kw: "once")
    token = approval_context.set_current_session_key(SLACK)
    tokens = set_session_vars(platform="slack", chat_id="D0MADEUP", chat_type="dm", user_id="U1", session_key=SLACK)
    try:
        refusal = _request_protected_instruction_approval(["AGENTS.md"])
    finally:
        clear_session_vars(tokens)
        approval_context.reset_current_session_key(token)
    assert (refusal is None) is written


@pytest.mark.parametrize("value", ["chanel", "", True, ["any"], 0])
def test_a_value_nobody_knows_protects(value):
    configure(answer_from=value)
    assert answer_from.protected_chat(SLACK) == "slack"


def test_the_setting_is_read_per_request_and_a_waiting_request_keeps_its_rule():
    configure(answer_from="channel")
    first = Asked(SLACK, "slack")
    configure(answer_from="any")
    assert resolve_gateway_approval(SLACK, "once", request_id=first.request_id) == 0
    assert resolve_gateway_approval(SLACK, "deny", request_id=first.request_id) == 1
    assert first.approved() is False
    second = Asked(SLACK, "slack")
    assert resolve_gateway_approval(SLACK, "once", request_id=second.request_id) == 1
    assert second.approved() is True


def test_two_requests_share_an_answer_only_under_the_same_rule():
    def entry(platform):
        made = gateway_wait._ApprovalEntry({"command": "rm -rf build"})
        made.take_origin(f"agent:main:{platform}:dm:1")
        return made.authority
    configure()
    free = entry("slack")
    configure(answer_from="channel")
    locked, local = entry("slack"), entry("local")
    assert gateway_wait._same_answerers(locked, entry("slack"))
    for one, other in ((free, locked), (locked, free), (local, locked), (free, local)):
        assert not gateway_wait._same_answerers(one, other)


@pytest.mark.parametrize("always", ["always", " ALWAYS"])
def test_a_selected_transport_is_not_the_channel(monkeypatch, always):
    def present(**_kwargs):
        return {"selected": True, "choice": always}
    monkeypatch.setattr(gate, "_present_with_selected_transport", present)
    configure(answer_from="channel")
    asked = Asked(SLACK, "slack")
    assert asked.shown  # the chat was asked, not the transport
    resolve_gateway_approval(SLACK, "deny")
    assert asked.approved() is False
    assert Asked(LOCAL, "local").approved() is True and saved_allowlist() == []
    configure()
    assert Asked(SLACK, "slack").approved() is True and saved_allowlist()


def test_a_private_request_is_approved_only_by_a_message_the_channel_delivered(monkeypatch):
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from gateway.session import SessionSource
    configure(answer_from="channel", shared_chat_mode="deny", shared_chat_redirect="private")
    person = shared_chat.PrivateRequest("telegram", "77", "77", frozenset({("id", "77")}))
    monkeypatch.setattr(shared_chat, "route", lambda: shared_chat.Route("private", person))
    own = "agent:main:telegram:dm:77"
    monkeypatch.setattr(shared_chat, "_session_key_for", lambda _source: own)
    group = "agent:main:telegram:group:-5"
    asked = Asked(group, "telegram", chat_type="group", chat_id="-5")
    gate.restrict_gateway_approval_card_to_deny(group, asked.request_id, restricted=False)
    code = shared_chat.code_of(asked.request_id)

    def says(from_channel):
        event = MessageEvent(text=f"/approve {code}", _from_channel=from_channel, source=SessionSource(
            platform=Platform.TELEGRAM, chat_id="77", chat_type="dm", user_id="77"))
        return shared_chat.answer(event, [code], approve=True)
    for unproven in (None, False):
        assert "Answer in" in says(unproven) and len(gate._gateway_queues[group]) == 1
    assert "Approved" in says(True)
    assert asked.approved() is True


@pytest.mark.parametrize(("current", "requested", "allowed"), [
    ("manual", "smart", False), ("manual", "off", False), ("smart", "off", False),
    ("off", "smart", True), ("off", "manual", True), ("smart", "manual", True), ("manual", "manual", True)])
def test_the_agents_approval_mode_is_loosened_only_from_a_channel(current, requested, allowed):
    from hermes_cli.approval_mode import run_approval_mode_command
    configure(mode=current, answer_from="channel")
    assert run_approval_mode_command(requested).ok is allowed
    assert approval_context._get_approval_mode() == (requested if allowed else current)
    configure(mode=current, answer_from="channel")
    assert run_approval_mode_command(requested, from_channel=True).ok is True
    configure(mode=current)
    assert run_approval_mode_command(requested).ok is True
