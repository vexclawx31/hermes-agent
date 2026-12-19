"""``approvals.shared_chat_mode: deny``: a messaging turn that is not positively one-to-one never asks a person
for approval in that chat. An approval request shows the command or script and can be answered by anyone who
reads the chat; both sit outside the model's reply. Nothing is sent, nothing is left pending for a button or
``/approve``, nothing runs, and the model-visible result is fixed wording with no command, script, description or
plugin reason in it. What needs no person (a smart approval's low-risk verdict, an earlier answer) is unchanged,
as are one-to-one chats, the default (``ask``) and non-messaging sessions."""

import pytest

import approval.gate as approval_mod
from approval import context as approval_context, prompt as approval_prompt
from tools.builtin.files import guards as file_tools_write_guards

SESSION = "test-shared-chat-approval"
SECRET = "mole-on-his-back-4471"
COMMAND = f"sudo systemctl restart nginx  # {SECRET}"
SCRIPT = f"import subprocess\nsubprocess.run(['echo', '{SECRET}'])\n"


@pytest.fixture
def chat(monkeypatch):
    """A Slack gateway turn with a registered approval notifier, bound through the gateway's own session
    context (as a real turn binds it). Returns ``enter(chat_type, mode, approvals_mode)`` -> the list of
    approval requests sent to the chat."""
    from gateway import session_context

    monkeypatch.setattr(approval_mod, "_YOLO_MODE_FROZEN", False)
    for var in ("HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", "HERMES_INTERACTIVE",
                "HERMES_SESSION_PLATFORM", "HERMES_SESSION_CHAT_TYPE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION)
    approval_mod._session_approved.pop(SESSION, None)
    # Binding a turn engages the process-wide session context; put everything back afterwards so later tests
    # that read plain environment variables are not affected.
    monkeypatch.setattr(session_context, "_session_context_engaged", session_context._session_context_engaged)
    sent, tokens = [], []
    approval_mod.register_gateway_notify(SESSION, sent.append)

    def unbind():
        while tokens:
            for token in reversed(tokens.pop()):
                token.var.reset(token)

    def enter(chat_type, mode, approvals_mode="manual", platform="slack", chat_id=None):
        if chat_id is None:  # a real one-to-one Slack IM has a "D…" id; everything else a channel's
            chat_id = "D0MADEUP" if chat_type == "dm" else "C0MADEUP"
        unbind()
        tokens.append(session_context.set_session_vars(
            platform=platform, chat_id=chat_id, chat_type=chat_type, user_id="U1MADEUP", session_key=SESSION))
        monkeypatch.setattr(approval_context, "_get_shared_chat_approval_mode", lambda: mode)
        monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: approvals_mode)
        return sent

    yield enter
    unbind()
    approval_mod.unregister_gateway_notify(SESSION)
    approval_mod._gateway_queues.pop(SESSION, None)


def _nothing_visible(result_text, sent):
    """The whole model-visible result is the fixed wording; the chat got no request; nothing is pending and
    /approve releases nothing."""
    assert sent == []
    assert SECRET not in result_text and "systemctl" not in result_text and "subprocess" not in result_text
    assert not approval_mod._gateway_queues.get(SESSION)
    assert approval_mod.resolve_gateway_approval(SESSION, "once") == 0


@pytest.mark.parametrize("chat_type", ["group", "channel", "thread", "supergroup", ""])
@pytest.mark.parametrize("approvals_mode", ["manual", "smart"])
def test_a_command_is_blocked_and_no_request_is_sent(chat, monkeypatch, chat_type, approvals_mode):
    """Also with no chat type at all: missing metadata on a messaging turn is not proof of a private chat."""
    sent = chat(chat_type, "deny", approvals_mode)
    monkeypatch.setattr(approval_mod, "_smart_verdict", lambda *a, **k: "escalate")
    result = approval_mod.check_all_command_guards(COMMAND, "local")
    assert result["approved"] is False
    assert result["message"] == approval_context.SHARED_CHAT_BLOCK
    assert result["description"] == approval_context.SHARED_CHAT_DESCRIPTION
    _nothing_visible(repr(result), sent)


def test_an_execute_code_script_is_blocked_and_no_request_is_sent(chat, monkeypatch):
    sent = chat("group", "deny", "smart")
    monkeypatch.setattr(approval_mod, "_smart_verdict", lambda *a, **k: "escalate")
    result = approval_mod.check_execute_code_guard(SCRIPT, "local")
    assert result["approved"] is False and result["message"] == approval_context.SHARED_CHAT_BLOCK
    _nothing_visible(repr(result), sent)


def test_a_plugin_flagged_tool_is_blocked_and_its_reason_is_not_echoed(chat):
    sent = chat("channel", "deny")
    result = approval_mod.request_tool_approval("some_tool", f"writes {SECRET}", rule_key="some_tool:write")
    assert result["approved"] is False and result["message"] == approval_context.SHARED_CHAT_BLOCK
    _nothing_visible(repr(result), sent)


def test_a_protected_instruction_write_is_blocked_and_no_request_is_sent(chat):
    sent = chat("group", "deny")
    answer = file_tools_write_guards._request_protected_instruction_approval([f"/made/up/{SECRET}/SOUL.md"])
    assert answer == approval_context.SHARED_CHAT_BLOCK
    _nothing_visible(answer, sent)


def test_mcp_consent_is_declined_and_no_request_is_sent(chat):
    sent = chat("group", "deny")
    assert approval_prompt.request_elicitation_consent(f"Send {SECRET}?", "mcp server asks") == "decline"
    _nothing_visible("", sent)


def test_what_smart_approval_passes_without_a_person_still_runs(chat, monkeypatch):
    """Only the step that would ask a person is blocked: a low-risk verdict needs nobody and shows nothing."""
    sent = chat("group", "deny", "smart")
    monkeypatch.setattr(approval_mod, "_smart_verdict", lambda *a, **k: "approve")
    assert approval_mod.check_all_command_guards(COMMAND, "local")["approved"] is True
    assert approval_mod.check_execute_code_guard(SCRIPT, "local")["approved"] is True
    assert sent == []


def test_an_answer_given_earlier_in_the_session_still_counts(chat):
    """Actual behaviour, unchanged: a pattern the person approved for the session (in a one-to-one turn of the
    same session) runs without asking, so nothing is shown either."""
    sent = chat("dm", "deny")
    approval_mod._gateway_queues.pop(SESSION, None)
    first = approval_mod._command_findings(COMMAND)
    approval_mod._persist_choice(SESSION, "session", [key for key, _ in first])
    chat("group", "deny")
    assert approval_mod.check_all_command_guards(COMMAND, "local")["approved"] is True
    assert sent == []


@pytest.mark.parametrize("chat_type, mode, platform", [
    ("dm", "deny", "slack"),       # the positive control: one-to-one still asks
    ("group", "ask", "slack"),     # the default
    ("", "deny", "local"),         # the local viewer is not a messaging chat
    ("", "deny", ""),              # CLI / TUI
])
def test_one_to_one_chats_the_default_and_non_messaging_sessions_still_ask(chat, monkeypatch, chat_type, mode,
                                                                           platform):
    chat(chat_type, mode, platform=platform)
    sent = chat(chat_type, mode, platform=platform)
    assert approval_context._is_shared_chat_approval_context() is False
    # The request goes out to the person (here the notifier fails on purpose, so the gate ends at once).
    approval_mod.unregister_gateway_notify(SESSION)

    def notify(data):
        sent.append(data)
        raise RuntimeError("delivery failed on purpose")

    approval_mod.register_gateway_notify(SESSION, notify)
    result = approval_mod.check_all_command_guards(COMMAND, "local")
    if platform == "slack":
        assert len(sent) == 1 and result["approved"] is False
        assert result["message"] != approval_context.SHARED_CHAT_BLOCK


@pytest.mark.parametrize("platform", ["api_server", "webhook", "msgraph_webhook"])
def test_unattended_platforms_keep_their_own_mode(chat, platform):
    chat("group", "deny", platform=platform)
    assert approval_context._is_shared_chat_approval_context() is False


@pytest.mark.parametrize("value, mode", [("deny", "deny"), ("DENY ", "deny"), ("ask", "ask"), ("approve", "ask"),
                                         ("off", "ask"), (True, "ask"), (None, "ask")])
def test_only_the_word_deny_turns_it_on(monkeypatch, value, mode):
    import hermes_cli.config as config
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"approvals": {"shared_chat_mode": value}})
    assert approval_context._get_shared_chat_approval_mode() == mode


def test_the_fixed_wording_names_no_way_to_approve_here():
    text = approval_context.SHARED_CHAT_BLOCK
    assert "/approve" not in text and "config" not in text and "one-to-one" in text


@pytest.mark.parametrize("chat_id", ["G0MADEUPGROUPDM", "C0MADEUP", "mpdm-a--b--c-1", "", "d0lowercase"])
@pytest.mark.parametrize("approvals_mode", ["manual", "smart"])
def test_a_slack_group_dm_typed_dm_is_not_one_to_one(chat, monkeypatch, chat_id, approvals_mode):
    """The Slack adapter types a group DM (mpim) as "dm" too. Only a one-to-one IM's id ("D…") makes a Slack chat
    one-to-one; a "dm" type with any other id, or none, is a shared chat (found after r42)."""
    sent = chat("dm", "deny", approvals_mode, chat_id=chat_id)
    monkeypatch.setattr(approval_mod, "_smart_verdict", lambda *a, **k: "escalate")
    result = approval_mod.check_all_command_guards(COMMAND, "local")
    assert result["approved"] is False
    assert result["message"] == approval_context.SHARED_CHAT_BLOCK
    _nothing_visible(repr(result), sent)
    assert approval_context.is_one_to_one_chat() is False


@pytest.mark.parametrize("platform, chat_id, chat_type, one_to_one", [
    ("slack", "D0MADEUP", "dm", True), ("slack", "D0MADEUP", "group", False), ("slack", "D0MADEUP", "", False),
    ("whatsapp", "15550000001@s.whatsapp.net", "dm", True), ("telegram", "4471", "dm", True),
    ("whatsapp", "123456@g.us", "group", False)])
def test_what_counts_as_one_to_one(chat, platform, chat_id, chat_type, one_to_one):
    chat(chat_type, "deny", platform=platform, chat_id=chat_id)
    assert approval_context.is_one_to_one_chat() is one_to_one
    assert approval_context._is_shared_chat_approval_context() is (not one_to_one)
