"""``approvals.shared_chat_mode: deny``: no notice of Hermes' own names a step's tool, command, path or error in a chat others read.

On 2026-12-20 the footer about a failed file change posted path, tool name and error into a group, after the approval request
for that very step had gone to a private chat. Every producer is asked twice: in a shared chat nothing of the step may
appear, and in a one-to-one chat (or without ``deny``) it still must, or the check would prove nothing."""
import asyncio
import contextvars
import json
import threading
import time
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from approval import shared_chat
from gateway import session_context
from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource

PATH, TOOL = "/made/up/payroll/salary.txt", "write_file"
COMMAND, ERROR = f"rm -rf {PATH}", f"PermissionError: [Errno 13] Permission denied: '{PATH}'"
DETAILS = ("payroll", "salary", TOOL, "terminal", "rm -rf", "Errno", "Permission", "write file", "Write file")

SHARED = [("whatsapp", "group"), ("telegram", "group"), ("telegram", "channel"), ("slack", "group"), ("whatsapp", "")]
CHATS = [(*chat, "deny", True) for chat in SHARED] + [("whatsapp", "dm", "deny", False), ("whatsapp", "group", "ask", False)]


@pytest.fixture(params=CHATS, ids=lambda c: f"{c[0]}-{c[1] or 'unknown'}-{c[2]}")
def chat(request, monkeypatch):
    """``run(producer)`` calls it as the bound turn of that chat and checks all it returned."""
    from hermes_constants import get_hermes_home
    platform, kind, mode, hidden = request.param
    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump({"approvals": {"shared_chat_mode": mode}}), encoding="utf-8")
    monkeypatch.setattr(session_context, "_session_context_engaged", session_context._session_context_engaged)
    source = SessionSource(platform=Platform(platform), chat_id="C1", chat_type=kind, user_id="u1", user_name="x")

    def run(producer, instead=None, silent=False):
        out = []

        def body():
            session_context.set_session_vars(platform=platform, chat_id="C1", chat_type=kind, user_id="u1", session_key="k")
            out.append(producer(source))
        thread = threading.Thread(target=contextvars.Context().run, args=(body,), daemon=True)
        thread.start()
        thread.join(20)
        assert out, "the producer failed"
        text = json.dumps(out[0], ensure_ascii=False, default=str)
        named = [word for word in DETAILS if word in text]
        if hidden:
            assert not named and (instead is None or instead in text) and (not silent or not out[0])
        else:
            assert named and (instead is None or instead not in text)
    return run


def _agent(**activity):
    summary = {"current_tool": TOOL, "last_activity_desc": f"executing tool: {TOOL}", "seconds_since_activity": 1900,
               "api_call_count": 3, "max_iterations": 90, **activity}
    return SimpleNamespace(get_activity_summary=lambda: summary)


class _Adapter:
    def __init__(self):
        self.sent = []

    async def send(self, chat_id, text, metadata=None, **_):
        self.sent.append(text)
        return SimpleNamespace(success=True, message_id="1")

    edit_message = None

    def set_status_text(self, _chat, text):
        self.sent.append(text)


@pytest.mark.parametrize("why", [ERROR, f"timed out after 420.0s ({PATH})"])
def test_the_footer_about_a_failed_file_change(chat, why):
    import logging

    from agent.turn_explainers import TurnExplainersMixin
    from agent.turn_finalizer import _append_file_mutation_footer

    class Agent(TurnExplainersMixin):
        _turn_failed_file_mutations = {PATH: {"tool": TOOL, "error_preview": why}}

        def _file_mutation_verifier_enabled(self):
            return True
    chat(lambda _s: _append_file_mutation_footer(Agent(), "Done.", logging.getLogger()), shared_chat.FILE_CHANGE_FAILED)


def test_the_answer_after_a_guardrail_stop(chat):
    from run_agent import AIAgent
    chat(lambda _s: AIAgent._toolguard_controlled_halt_response(None, SimpleNamespace(tool_name=TOOL, count=8)),
         shared_chat.STOPPED_RETRYING)


@pytest.mark.parametrize("tool", [TOOL, "terminal"])
@pytest.mark.parametrize("mode", ["new", "all", "verbose"])
def test_the_progress_line(chat, tool, mode):
    from gateway.run_turn_progress import GatewayTurnProgressMixin

    def produce(source):
        turn, queued = object.__new__(type("T", (GatewayTurnProgressMixin,), {})), []
        turn._runner = SimpleNamespace(_delivery_adapter_for=lambda _s: None)
        turn._ctx = SimpleNamespace(source=source, progress_mode=mode, last_was_terminal_block=[False],
                                    progress_queue=SimpleNamespace(put=queued.append))
        line = turn._progress_build_message(tool, COMMAND, {"command": COMMAND, "path": PATH})
        return [text for text in (line, *queued) if text]
    chat(produce, silent=True)


def test_the_live_status_and_the_task_cards(chat):
    from gateway.run_turn_progress import GatewayTurnProgressMixin

    def produce(source):
        turn, adapter, cards = object.__new__(type("T", (GatewayTurnProgressMixin,), {})), _Adapter(), []
        turn._ctx = SimpleNamespace(source=source, _live_status_adapter=adapter, _live_status_mode="full",
                                    _run_still_current=lambda: True, progress_queue=SimpleNamespace(put=cards.append))
        turn._agent_interrupted = turn._skip_discord_voice_consult_text_progress = lambda: False
        turn._progress_live_status("tool.started", "terminal", {"command": COMMAND})
        turn.native_tool_start_callback("c1", "terminal", {"command": COMMAND})
        return adapter.sent + cards
    chat(produce, silent=True)


def test_the_notice_about_a_failed_helper(chat):
    from gateway.run_turn_progress import GatewayTurnProgressMixin

    def produce(source):
        turn, lines = object.__new__(type("T", (GatewayTurnProgressMixin,), {})), []
        turn._ctx = SimpleNamespace(source=source, _run_still_current=lambda: True, user_config={})
        turn._schedule = lambda line, *_a, **_k: lines.append(line)
        turn._runner = SimpleNamespace(_deliver_platform_notice=lambda _s, line: line)
        turn._progress_subagent_notice(None, {"status": "error", "goal": COMMAND, "summary": ERROR, "duration_seconds": 5})
        return lines
    chat(produce, shared_chat.HELPER_FAILED)


def test_the_still_working_message(chat, monkeypatch):
    from gateway.display_config import resolve_display_setting
    monkeypatch.setenv("HERMES_AGENT_NOTIFY_INTERVAL", "0.02")

    def produce(source):
        adapter, beats = _Adapter(), iter([True, True, False])
        runner = SimpleNamespace(_delivery_adapter_for=lambda _s: adapter, _agent_activity_summary=GatewayRunner._agent_activity_summary,
                                 _should_emit_long_running_notification=lambda *_a: next(beats, False))
        display = SimpleNamespace(_display_surface_mode=lambda *_a, **_k: "raw", resolve_display_setting=resolve_display_setting,
                                  user_config={}, platform_key="whatsapp", _generic_status_phrase=lambda _k: "generic")
        context = SimpleNamespace(source=source, session_key="k", agent_holder=[_agent()], _status_thread_metadata=None,
                                  _cleanup_progress=False)
        asyncio.run(GatewayRunner._run_agent_notify_long_running(runner, display, context, [None]))
        assert adapter.sent
        return adapter.sent
    chat(produce)


def test_the_reply_to_a_message_sent_during_a_turn(chat, monkeypatch):
    monkeypatch.setattr("gateway.display_config.resolve_display_setting", lambda *_a, **_k: True)

    def produce(source):
        runner = SimpleNamespace(_agent_has_active_subagents=lambda _a: False, _BUSY_DEMOTED_TAIL="")
        return GatewayRunner._compose_busy_ack_message(
            runner, SimpleNamespace(source=source), time.time(), SimpleNamespace(turn=SimpleNamespace(started_ts=time.time() - 120)),
            _agent(), is_steer_mode=False, is_queue_mode=True, is_redirect_mode=False, demoted_for_subagents=False,
            demoted_for_compression=False)
    chat(produce)


@pytest.mark.parametrize("current", [TOOL, None])
def test_the_answer_after_a_long_silence(chat, current):
    def produce(source):
        turn = SimpleNamespace(source=source, session_key="k", result_holder=[None], tools_holder=[None],
                               agent_holder=[_agent(current_tool=current)])
        runner = SimpleNamespace(_agent_activity_summary=GatewayRunner._agent_activity_summary)
        import gateway.run as run
        interrupt, run.request_hard_interrupt = run.request_hard_interrupt, lambda *_a, **_k: None
        try:
            return GatewayRunner._run_agent_timeout_result(runner, SimpleNamespace(agent_timeout=1800), turn)["final_response"]
        finally:
            run.request_hard_interrupt = interrupt
    chat(produce)


@pytest.mark.parametrize("code, instead", [(0, shared_chat.BACKGROUND_DONE), (1, shared_chat.BACKGROUND_FAILED)])
@pytest.mark.parametrize("mode", ["concise", "all"])
def test_the_notice_about_a_background_process(chat, code, instead, mode):
    from gateway.run_notifications import _neutral_final
    process = SimpleNamespace(command=COMMAND, exit_code=code, output_buffer=f"rm: {PATH}\n", started_at=time.time() - 3, task_id="")

    def produce(source):
        adapter = _Adapter()
        runner = SimpleNamespace(_build_process_event_source=lambda _w: source, _resolve_injection_adapter=lambda *_a: adapter,
                                 _redacted_output_tail=GatewayRunner._redacted_output_tail)
        text = GatewayRunner._format_process_final_message(runner, "p1", process, mode)
        asyncio.run(GatewayRunner._send_watcher_message(runner, source.platform.value, "C1", None, text, {},
                                                        neutral=_neutral_final(code)))
        return adapter.sent
    chat(produce, instead)


def test_the_notice_about_a_background_review(chat):
    from gateway.run_turn_runner import TurnRunner

    def produce(source):
        turn, sent = object.__new__(TurnRunner), []
        turn._ctx = SimpleNamespace(source=source, _status_thread_metadata=None)
        turn._approval_owner, turn._status_live = None, lambda: True
        turn._send_status_text = lambda text, *_a: sent.append(text)
        send, release = turn._make_bg_review_callbacks()
        send("Patched references/salary.md in skill 'payroll'")
        release()
        return sent
    chat(produce, silent=True)


def _mock_agent(**fields):
    agent = MagicMock(max_iterations=90, log_prefix="", quiet_mode=True, verbose_logging=False, session_id="s", valid_tool_names={"read"},
                      _incremental_persistence_failed=False, stream_delta_callback=None)
    for name, value in fields.items():
        setattr(agent, name, value)
    return agent


@pytest.mark.parametrize("earlier_errors", [0, 99])
def test_the_answer_when_the_turn_itself_fails(chat, earlier_errors):
    from agent.turn_loop_errors import handle_outer_loop_error

    def produce(_source):
        try:
            raise OSError(2, "No such file", PATH)
        except OSError as error:
            return handle_outer_loop_error(
                _mock_agent(), e=error, _outer_error_count=earlier_errors, api_call_count=89, messages=[], conversation_history=[],
                _turn_exit_reason="", failed=False, final_response="").final_response
    chat(produce, shared_chat.TURN_FAILED)


def test_the_answer_after_made_up_tool_names(chat):
    from agent.turn_tool_validation import validate_tool_calls

    def produce(_source):
        call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name="delete_payroll", arguments="{}"))
        agent = _mock_agent(_invalid_tool_retries=2, _repair_tool_call=lambda _name: None)
        verdict = validate_tool_calls(agent, SimpleNamespace(tool_calls=[call], provider_data=None), "tool_calls", messages=[],
                                      conversation_history=[], api_call_count=3, effective_task_id="t")
        return verdict.result["final_response"]
    chat(produce, "Model generated an invalid tool call")


def test_the_status_of_a_guardrail_stop(chat, monkeypatch):
    from agent import turn_tool_round
    monkeypatch.setattr("agent.turn_tool_validation.validate_tool_calls", lambda *_a, **_k: SimpleNamespace(
        action="proceed", result=None, mixed_invalid_batch=False))

    def produce(_source):
        said = []
        agent = _mock_agent(_tool_guardrail_halt_decision=SimpleNamespace(tool_name=TOOL, code="same_tool_failure_halt", count=8),
                            _emit_diagnostic_status=said.append, _toolguard_controlled_halt_response=lambda _d: "I stopped.")
        source = Path(turn_tool_round.__file__).read_text()
        block = source[source.index("    if agent._tool_guardrail_halt_decision is not None:"):source.index("    # Reset per-turn retry counters so one truncation")]
        scope = {"agent": agent, "messages": [], "append_message": lambda *_a: None, "suppress": suppress, "_verdict": lambda _a: None}
        exec("def stop():\n" + block + "\n", scope)  # the block as it stands, without a whole tool round around it
        scope["stop"]()
        return said
    chat(produce, silent=True)


def test_the_answer_of_a_bg_task_that_failed(chat):
    from tests.gateway.test_background_command import _make_runner

    def produce(source):
        runner, adapter = _make_runner(), AsyncMock()
        adapter.toolsets_for_source = MagicMock(return_value=None)
        adapter.extract_media, adapter.extract_images = (lambda text: ([], text)), (lambda text: ([], text))
        runner.adapters[source.platform] = adapter
        agent = MagicMock()
        agent.run_conversation.return_value = {"final_response": "", "error": ERROR, "messages": []}
        with patch("gateway.run._resolve_runtime_agent_kwargs", return_value={"api_key": "k"}), \
                patch("gateway.run._load_gateway_config", return_value={}), patch("run_agent.AIAgent", return_value=agent):
            asyncio.run(runner._run_background_task("tidy up", source, "bg1"))
        return [call.kwargs["content"] for call in adapter.send.call_args_list]
    chat(produce, shared_chat.TURN_FAILED)


@pytest.mark.parametrize("command", ["_handle_agents_command", "_handle_diff_command", "_handle_rollback_command",
                                     "_handle_memory_command", "_handle_skills_command"])
@pytest.mark.parametrize("source, hidden", [(SHARED[0], True), (SHARED[1], True), (("whatsapp", "dm"), False)])
def test_commands_that_list_steps_answer_only_in_private(monkeypatch, command, source, hidden):
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text("approvals: {shared_chat_mode: deny}\n", encoding="utf-8")
    place = SessionSource(platform=Platform(source[0]), chat_id="C1", chat_type=source[1], user_id="u1", user_name="x")

    class Went(Exception):
        pass

    class Runner:
        def __getattr__(self, _name):
            raise Went
    monkeypatch.setattr("approval.write_approval.write_approval_enabled", lambda _what: 1 / 0)
    event = SimpleNamespace(source=place, get_command_args=lambda: "pending")
    coroutine = getattr(GatewayRunner, command)(Runner(), event)
    if hidden:
        assert asyncio.run(coroutine) == shared_chat.ASK_IN_PRIVATE
    else:
        with pytest.raises((Went, ZeroDivisionError)):  # goes on to the real list
            asyncio.run(coroutine)


@pytest.mark.parametrize("platform, kind, chat_id, shared, hidden", [
    ("slack", "dm", "D1", False, False), ("slack", "dm", "G1", False, True), ("slack", "dm", "C1", False, True), ("slack", "dm", "", False, True),
    ("telegram", "dm", "1001", False, False), ("telegram", "dm", "1001", True, True), ("telegram", "DM", "1001", False, False),
    ("telegram", "private", "1001", False, True), ("whatsapp", None, "1", False, True), ("local", "group", "x", False, False)])
def test_both_checks_agree_on_every_kind_of_chat(monkeypatch, platform, kind, chat_id, shared, hidden):
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text("approvals: {shared_chat_mode: deny}\n", encoding="utf-8")
    monkeypatch.setattr(session_context, "_session_context_engaged", session_context._session_context_engaged)
    source = SessionSource(platform=Platform(platform), chat_id=chat_id, chat_type=kind, user_id="u1", shared_session=shared)

    def bound():
        session_context.set_session_vars(platform=platform, chat_id=chat_id, chat_type=kind or "", user_id="u1", session_key="k",
                                         shared_session=shared)
        return shared_chat.step_details_hidden()
    assert (shared_chat.hides_step_details(source), contextvars.Context().run(bound)) == (hidden, hidden)


@pytest.mark.parametrize("how", ["raises", "fallback"])
def test_settings_that_cannot_be_read_bring_no_details_back(monkeypatch, how):
    from hermes_cli.config_read_errors import FailedConfigRead

    def read():
        if how == "raises":
            raise OSError("no")
        return FailedConfigRead({"approvals": {"shared_chat_mode": "ask"}}, error=OSError("no"), fallback="defaults")
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", read)
    group = SessionSource(platform=Platform.WHATSAPP, chat_id="1@g.us", chat_type="group", user_id="u1")
    assert shared_chat.hides_step_details(group) is True
    assert shared_chat.hides_step_details(SessionSource(platform=Platform.WHATSAPP, chat_id="1", chat_type="dm", user_id="u1")) is False


def test_a_chat_that_cannot_be_read_counts_as_shared(monkeypatch):
    from approval import context
    monkeypatch.setattr(context, "_get_session_platform", lambda: 1 / 0)
    assert shared_chat.step_details_hidden() is True


@pytest.mark.parametrize("text", [shared_chat.NEUTRAL_LINE, shared_chat.FILE_CHANGE_FAILED, shared_chat.BACKGROUND_DONE,
                                  shared_chat.BACKGROUND_FAILED, shared_chat.BACKGROUND_RUNNING, shared_chat.BACKGROUND_NEWS,
                                  shared_chat.HELPER_FAILED,
                                  shared_chat.STOPPED_RETRYING, shared_chat.TURN_FAILED, shared_chat.ASK_IN_PRIVATE])
def test_the_neutral_words_name_nothing(text):
    assert not any(word in text for word in (*DETAILS, "/", "`", "{"))
