"""``approvals.shared_chat_mode: deny``: a turn from a chat that is not one-to-one never posts an approval
request there. The request shows the command or script and can be answered by anyone who reads the chat; both
sit outside the model's reply, so nothing the model is told about discretion covers them. The flagged action is
blocked at once and the block text carries neither the command nor a way to approve it. The default (``ask``)
and one-to-one chats behave as before."""

import pytest

import tools.approval as approval_mod
from tools import approval_context, approval_prompt

SESSION = "test-shared-chat-approval"
SECRET = "mole-on-his-back-4471"
COMMAND = f"sudo systemctl restart nginx  # {SECRET}"
SCRIPT = f"import subprocess\nsubprocess.run(['echo', '{SECRET}'])\n"


@pytest.fixture
def chat(monkeypatch):
    """A gateway chat session where a human could answer: any request that is sent fails the test."""
    monkeypatch.setattr(approval_mod, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    for var in ("HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "slack")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION)
    approval_mod._session_approved.pop(SESSION, None)
    sent = []
    approval_mod.register_gateway_notify(SESSION, sent.append)

    def enter(chat_type, mode):
        monkeypatch.setenv("HERMES_SESSION_CHAT_TYPE", chat_type)
        monkeypatch.setattr(approval_context, "_get_shared_chat_approval_mode", lambda: mode)
        return sent

    yield enter
    approval_mod.unregister_gateway_notify(SESSION)


def _no_human(monkeypatch):
    monkeypatch.setattr(approval_mod, "_human_decision",
                        lambda *a, **k: pytest.fail("a shared chat reached the human approval gate"))


@pytest.mark.parametrize("chat_type", ["group", "channel", "thread", "supergroup"])
def test_a_command_in_a_shared_chat_is_blocked_and_nothing_is_sent_there(chat, monkeypatch, chat_type):
    sent = chat(chat_type, "deny")
    _no_human(monkeypatch)
    result = approval_mod.check_all_command_guards(COMMAND, "local")
    assert result["approved"] is False
    assert sent == []  # no card, no text prompt: nothing to read and nothing to tap or /approve
    assert SECRET not in result["message"] and "systemctl" not in result["message"]
    assert "one-to-one" in result["message"] and "Do NOT show" in result["message"]
    assert "approve in config" not in result["message"]  # never told how to switch the gate off


def test_an_execute_code_script_in_a_shared_chat_is_blocked_and_nothing_is_sent_there(chat, monkeypatch):
    sent = chat("group", "deny")
    _no_human(monkeypatch)
    result = approval_mod.check_execute_code_guard(SCRIPT, "local")
    assert result["approved"] is False
    assert sent == []
    assert SECRET not in result["message"] and "one-to-one" in result["message"]


def test_a_plugin_flagged_tool_in_a_shared_chat_is_blocked_and_nothing_is_sent_there(chat, monkeypatch):
    sent = chat("channel", "deny")
    _no_human(monkeypatch)
    result = approval_mod.request_tool_approval("some_tool", f"writes {SECRET}", rule_key="some_tool:write")
    assert result["approved"] is False
    assert sent == []
    assert "one-to-one" in result["message"]


def test_mcp_consent_in_a_shared_chat_is_declined_and_nothing_is_sent_there(chat):
    sent = chat("group", "deny")
    assert approval_prompt.request_elicitation_consent(f"Send {SECRET}?", "mcp server asks") == "decline"
    assert sent == []


def test_the_presence_trio_is_cleared_only_in_a_shared_chat_in_deny_mode(chat):
    chat("group", "deny")
    assert approval_mod._presence()[1:] == (False, False, False)
    chat("dm", "deny")
    assert approval_mod._presence()[2:] == (True, True)
    chat("group", "ask")
    assert approval_mod._presence()[2:] == (True, True)


@pytest.mark.parametrize("chat_type, mode", [("dm", "deny"), ("group", "ask"), ("", "deny")])
def test_one_to_one_chats_and_the_default_still_ask(chat, monkeypatch, chat_type, mode):
    """Unchanged: the request reaches the human gate (here: answered with a deny, so nothing runs)."""
    chat(chat_type, mode)
    asked = []

    def decide(*args, **kwargs):
        asked.append(1)
        return {"approved": False, "message": "denied by the person asked"}

    monkeypatch.setattr(approval_mod, "_human_decision", decide)
    result = approval_mod.check_all_command_guards(COMMAND, "local")
    assert asked == [1] and result["approved"] is False


def test_the_shared_chat_context_can_never_approve(chat):
    chat("group", "deny")
    contexts = approval_mod._unattended_contexts()
    assert [c.name for c in contexts] == ["shared_chat"] and contexts[0].mode() == "deny"
    chat("group", "ask")
    assert approval_mod._unattended_contexts() == []


@pytest.mark.parametrize("value, mode", [("deny", "deny"), ("DENY ", "deny"), ("ask", "ask"), ("approve", "ask"),
                                         ("off", "ask"), (True, "ask"), (None, "ask")])
def test_only_the_word_deny_turns_it_on(monkeypatch, value, mode):
    import hermes_cli.config as config
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"approvals": {"shared_chat_mode": value}})
    assert approval_context._get_shared_chat_approval_mode() == mode


def test_cron_keeps_its_own_mode_when_it_delivers_to_a_group(chat, monkeypatch):
    chat("group", "deny")
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "deny")
    assert [c.name for c in approval_mod._unattended_contexts()] == ["cron"]
