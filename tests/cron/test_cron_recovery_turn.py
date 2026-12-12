"""One bounded, read-only recovery turn after a failed cron run (cron/recovery.py; ``cron.recovery`` in config.yaml).

Replays the 2026-12-11 failure class (the provider rejects an image in the request: a retry that works around
the image can succeed) and one failure a retry cannot fix (a refused sign-in). The retry is restricted: its
tool calls pass a read-only gate at the dispatch seam, a job that needs acting tools gets no retry, and no
retry starts while the failed worker is still running."""

from __future__ import annotations

import concurrent.futures
import json
import logging
from types import SimpleNamespace

import pytest

import cron.scheduler as s
from agent import tool_executor
from agent.tool_guardrails import ToolCallGuardrailController
from cron import recovery

IMAGE_ERROR = ("Error code: 400 - {'error': {'message': \"Invalid 'input[3].content[1].image_url'. Expected a "
               "base64-encoded data URL with an image MIME type: input_image image_url must be valid base64\"}}")
AUTH_ERROR = "Error code: 401 - {'error': {'message': 'Incorrect API key provided', 'code': 'invalid_api_key'}}"
ON = {"cron": {"recovery": {"enabled": True, "max_seconds": 120, "max_turns": 6}}}
JOB_PROMPT = "Post this morning's cooking plan"


def _call(name):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": name,
                                                                                         "arguments": "{}"}}]}


class _Agent:
    def __init__(self, name, called=()):
        self.name = name
        self._session_messages = [{"role": "user", "content": JOB_PROMPT}, *(_call(n) for n in called)]


def _finished_worker():
    future = concurrent.futures.Future()
    future.set_exception(RuntimeError("the first attempt failed"))
    return {"future": future}


@pytest.fixture
def run(monkeypatch):
    """The seams ``_recovery_turn`` drives, faked: agent construction, the watchdog run, teardown. A retry's
    answer may be ``(text, [tool names the retry tries to call])``: each call goes through the retry agent's
    installed gate, as the dispatch seam does."""
    state = SimpleNamespace(built=[], runs=[], torn_down=[], answers=[])

    def construct(AIAgent, job, cfg, setup, *, workdir, session_id, session_db):
        agent = _Agent(f"retry-{len(state.built) + 1}")
        state.built.append(SimpleNamespace(agent=agent, cfg=cfg, setup=setup, session_id=session_id))
        return agent

    def watchdog(agent, prompt, job, job_id, job_name, task_id, cancel_event, worker_state=None):
        state.runs.append(SimpleNamespace(agent=agent, prompt=prompt, cancel_event=cancel_event))
        answer = state.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, tuple):
            answer, calls = answer
            for name in calls:
                agent._tool_call_policy(name, {})
        return {"final_response": answer, "completed": True}

    monkeypatch.setattr(s, "_construct_cron_agent", construct)
    monkeypatch.setattr(s, "_run_agent_with_watchdog", watchdog)
    monkeypatch.setattr(s, "_teardown_cron_agent", lambda agent, job_id, **kw: state.torn_down.append(agent))
    return state


def _turn(error, cfg, job=None, cancel_event=None, max_iterations=90, first=None, runtime=None, worker=None,
          fallback_model=None):
    job = {"id": "j1", "name": "cooking plan"} if job is None else job
    first = _Agent("first") if first is None else first
    setup = s._CronAgentSetup(model="m", runtime={} if runtime is None else runtime, max_iterations=max_iterations,
                              fallback_model=fallback_model)
    scope = SimpleNamespace(workdir=None, task_id="task-1")
    out = s._recovery_turn(RuntimeError(error), first, object, job, "j1", "cooking plan", cfg, setup, scope,
                           JOB_PROMPT, "cron_j1_x", None, cancel_event,
                           _finished_worker() if worker is None else worker)
    return job, first, out


# -- the 2026-12-11 class: a retry that works around the failing step --------------------------------------------


def test_a_failed_run_gets_one_capped_retry_and_its_answer_is_delivered_with_one_line(run, caplog):
    caplog.set_level(logging.INFO)
    run.answers.append(("Tonight: lentil soup. (One photo could not be read, so I left it out.)",
                        ["read_file", "web_search"]))
    job, first, (agent, _result, final) = _turn(IMAGE_ERROR, ON, first=_Agent("first", called=["read_file"]))
    assert run.torn_down == [first] and agent is run.built[0].agent  # the failed agent is released first
    assert len(run.runs) == 1  # exactly one retry
    assert final == ("Tonight: lentil soup. (One photo could not be read, so I left it out.)\n\n"
                     "(The first attempt failed; this is from one automatic retry.)")
    assert final.count("\n\n(") == 1 and "hermes cron" not in final
    assert recovery.FLAG not in job  # recovered: nothing is reported as a failure
    # The retry sees the job as written, the error, and that it is read-only.
    prompt = run.runs[0].prompt
    assert prompt.startswith(JOB_PROMPT) and "must be valid base64" in prompt
    assert "This attempt is read-only" in prompt and "sending messages are refused" in prompt
    # ... and the gate is on the retry agent, not on the failed one.
    assert isinstance(agent._tool_call_policy, recovery.ReadOnlyGate) and agent._tool_call_policy.refused == []
    assert not hasattr(first, "_tool_call_policy")


def test_the_retry_is_capped_in_turns_and_time_and_never_gets_the_cronjob_toolset(run):
    run.answers.append("done")
    allowed = {"cron": {**ON["cron"], "allow_agent_scheduling": True}}
    _turn(IMAGE_ERROR, allowed)
    built = run.built[0]
    assert built.setup.max_iterations == 6  # cron.recovery.max_turns, below the profile's 90
    assert "cronjob" in s._resolve_cron_disabled_toolsets(built.cfg)
    assert "messaging" in s._resolve_cron_disabled_toolsets(built.cfg)
    assert "cronjob" not in s._resolve_cron_disabled_toolsets(allowed)  # the profile's own setting is untouched
    deadline = run.runs[0].cancel_event
    assert isinstance(deadline, recovery.Deadline) and not deadline.is_set()


def test_a_lower_profile_turn_limit_wins_over_the_recovery_cap(run):
    run.answers.append("done")
    _turn(IMAGE_ERROR, ON, max_iterations=3)
    assert run.built[0].setup.max_iterations == 3


def test_a_silent_or_failure_marked_retry_answer_gets_no_note(run):
    run.answers.append("[SILENT]")
    _job, _first, (_agent, _result, final) = _turn(IMAGE_ERROR, ON)
    assert final == "[SILENT]"


def test_when_the_retry_fails_too_the_first_error_stands_and_the_notice_is_plain(run):
    run.answers.append(RuntimeError("Error code: 500 - upstream exploded"))
    job, _first, (agent, result, final) = _turn(IMAGE_ERROR, ON)
    assert result is None and final == "" and agent is run.built[0].agent  # handed back for the run's teardown
    assert len(run.runs) == 1  # never a second retry
    assert job[recovery.FLAG] == {"tried": True}
    notice = recovery.plain_notice("cooking plan", f"RuntimeError: {IMAGE_ERROR}", tried=True)
    assert notice == ("⚠️ 'cooking plan' failed: the model service could not read an image. I tried once more "
                      "with a workaround and that failed too. The scheduled post did not go out. Please take a "
                      "look when you can; the details are in the run log.")
    assert "Nothing was posted" not in notice  # a failed run may already have acted


# -- restricted recovery: read-only at dispatch ------------------------------------------------------------------


@pytest.mark.parametrize("tool", [
    "terminal", "process_manage", "execute_code", "write_file", "patch", "memory", "skill_manage",
    "delegate_task", "send_message", "cronjob_manage", "cronjob", "browser_click", "manage_connections",
    "tool_call", "text_to_speech", "some_plugin_write_tool", "mcp_filesystem_write_file", "hindsight_retain",
])
def test_the_gate_refuses_acting_and_unknown_tools(tool):
    gate = recovery.ReadOnlyGate()
    message = gate(tool, {"x": 1})
    assert message and "read-only recovery attempt" in message and tool in message
    assert gate.refused == [tool]


def test_the_gate_lets_read_tools_through_and_the_profile_can_name_more():
    gate = recovery.ReadOnlyGate()
    for tool in ("read_file", "search_files", "web_search", "web_extract", "vision_analyze", "session_search",
                 "skill_view", "skills_list"):
        assert gate(tool, {}) is None
    assert gate("hindsight_recall", {}) and gate.refused == ["hindsight_recall"]
    cfg = {"cron": {"recovery": {"enabled": True, "read_tools": ["hindsight_recall", " ", 7]}}}
    wider = recovery.ReadOnlyGate(recovery.settings(cfg).read_tools)
    assert wider("hindsight_recall", {}) is None and wider("hindsight_retain", {}) and wider("terminal", {})


def _dispatch(monkeypatch, agent, tool, args=None):
    """One call through the executor's real dispatch seam; returns (result, whether the tool body ran)."""
    ran, posted = [], []
    monkeypatch.setattr(tool_executor, "_pre_tool_block", lambda agent, ref: (None, ref.args))
    monkeypatch.setattr(tool_executor, "_begin_tool_execution", lambda agent, ref, display_index: None)
    monkeypatch.setattr(tool_executor, "_emit_terminal_post_tool_call", lambda agent, **kw: posted.append(kw))
    args = {} if args is None else args
    state = tool_executor._ManagedToolResult(result=None, args=args, middleware_trace=[], blocked=False,
                                             dispatched=True)
    result = tool_executor._dispatch_authorized_once(
        agent, state, tool_executor._ToolCallRef(tool, args, "task-1", "call-1", []),
        execute=lambda final_args: ran.append(final_args) or '{"ok": true}', scope_block=None,
        display_index=None, begin_execution=None, authorization_gate=None)
    return result, bool(ran), state, posted


def _loop_agent():
    return SimpleNamespace(session_id="cron_j1_x", _tool_guardrails=ToolCallGuardrailController(),
                           _touch_activity=lambda *_a, **_kw: None, tool_progress_callback=None,
                           _turns_since_memory=0, _iters_since_skill=0)


@pytest.mark.parametrize("tool, args", [
    ("terminal", {"command": "hermes cron edit j1 --prompt x"}),
    ("write_file", {"path": "config.yaml", "content": "x"}),
    ("patch", {"path": "config.yaml"}),
    ("send_message", {"target": "slack:C1", "message": "hi"}),
    ("cronjob_manage", {"action": "update"}),
    ("delegate_task", {"goal": "do it for me"}),
    ("memory", {"action": "add", "content": "x"}),
    ("some_plugin_write_tool", {}),
])
def test_at_the_dispatch_seam_a_gated_agents_acting_call_never_runs(monkeypatch, tool, args):
    agent = _loop_agent()
    gate = recovery.install_gate(agent, recovery.Settings(enabled=True))
    result, ran, state, posted = _dispatch(monkeypatch, agent, tool, args)
    assert ran is False and state.blocked is True and gate.refused == [tool]
    assert "read-only recovery attempt" in json.loads(result)["error"]
    assert posted[0]["status"] == "blocked" and posted[0]["error_type"] == "tool_policy_block"


def test_at_the_dispatch_seam_a_read_call_runs_and_an_agent_without_a_policy_is_untouched(monkeypatch):
    gated = _loop_agent()
    recovery.install_gate(gated, recovery.Settings(enabled=True))
    result, ran, state, _posted = _dispatch(monkeypatch, gated, "read_file", {"path": "notes.md"})
    assert ran is True and state.blocked is False and result == '{"ok": true}'
    # No policy on the instance (every agent but a recovery retry): the same acting call runs as before.
    result, ran, state, _posted = _dispatch(monkeypatch, _loop_agent(), "terminal", {"command": "true"})
    assert ran is True and state.blocked is False


def test_a_policy_that_raises_refuses_the_call(monkeypatch):
    agent = _loop_agent()

    def broken(name, args):
        raise ValueError("boom")

    agent._tool_call_policy = broken
    result, ran, state, _posted = _dispatch(monkeypatch, agent, "read_file", {"path": "notes.md"})
    assert ran is False and state.blocked is True and "could not be evaluated" in json.loads(result)["error"]


def test_a_retry_that_was_refused_a_tool_is_not_delivered(run, caplog):
    caplog.set_level(logging.WARNING)
    run.answers.append(("Done, I rewrote the plan file.", ["read_file", "write_file", "terminal"]))
    job, _first, (agent, result, final) = _turn(IMAGE_ERROR, ON)
    assert result is None and final == "" and agent is run.built[0].agent
    assert job[recovery.FLAG] == {"tried": True}
    assert any("recovery turn discarded" in r.getMessage() and "terminal, write_file" in r.getMessage()
               for r in caplog.records)


# -- restricted recovery: jobs that need acting tools, runtimes outside dispatch, an unsettled worker ------------


def test_a_job_whose_toolsets_name_an_acting_toolset_gets_no_retry(run, caplog):
    caplog.set_level(logging.INFO)
    job = {"id": "j1", "name": "nightly sync", "enabled_toolsets": ["web", "terminal", "file"]}
    job, _first, out = _turn(IMAGE_ERROR, ON, job=job)
    assert out is None and run.built == [] and run.runs == [] and run.torn_down == []
    assert job[recovery.FLAG] == {"tried": False}
    assert any("no recovery turn (the job's toolsets include terminal)" in r.getMessage() for r in caplog.records)
    # A read-type list is fine.
    run.answers.append("done")
    _job, _first, out = _turn(IMAGE_ERROR, ON, job={"id": "j1", "name": "brief", "enabled_toolsets": ["web", "file"]})
    assert out is not None and len(run.runs) == 1


@pytest.mark.parametrize("called", [["read_file", "terminal"], ["write_file"], ["send_message"], ["memory"]])
def test_a_failed_attempt_that_had_already_used_an_acting_tool_gets_no_retry(run, caplog, called):
    caplog.set_level(logging.INFO)
    job, _first, out = _turn(IMAGE_ERROR, ON, first=_Agent("first", called=called))
    assert out is None and run.runs == [] and job[recovery.FLAG] == {"tried": False}
    assert any("the failed attempt had already called" in r.getMessage() for r in caplog.records)


def test_an_unreadable_transcript_counts_as_may_have_acted(run):
    first = _Agent("first")
    first._session_messages = None
    job, _first, out = _turn(IMAGE_ERROR, ON, first=first)
    assert out is None and run.runs == [] and job[recovery.FLAG] == {"tried": False}


@pytest.mark.parametrize("runtime", [
    {"command": "codex-acp"}, {"api_mode": "codex_app_server"}, None,
])
def test_a_runtime_that_runs_tools_itself_gets_no_retry(run, runtime):
    setup_runtime = runtime if runtime is not None else "not-a-dict"
    job, _first, out = _turn(IMAGE_ERROR, ON, runtime=setup_runtime)
    assert out is None and run.runs == [] and job[recovery.FLAG] == {"tried": False}


def test_no_retry_while_the_failed_worker_is_still_running(run, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(recovery, "SETTLE_SECONDS", 0.05)
    running = concurrent.futures.Future()
    running.set_running_or_notify_cancel()
    job, _first, out = _turn(IMAGE_ERROR, ON, worker={"future": running})
    assert out is None and run.built == [] and run.runs == [] and job[recovery.FLAG] == {"tried": False}
    assert any("worker has not stopped" in r.getMessage() for r in caplog.records)
    # No recorded worker is not proof that it stopped.
    job, _first, out = _turn(IMAGE_ERROR, ON, worker={})
    assert out is None and run.runs == []


def test_an_acting_call_made_while_the_worker_is_still_finishing_is_seen(run, monkeypatch, caplog):
    """The failed attempt's history is read only after its worker has finished: a worker that is still running
    when the failure surfaces, calls an acting tool, and then finishes inside the wait gets no retry."""
    import threading

    caplog.set_level(logging.INFO)
    first = _Agent("first", called=["read_file"])
    running = concurrent.futures.Future()
    running.set_running_or_notify_cancel()
    waiting = threading.Event()
    real_wait = concurrent.futures.wait

    def wait(futures, timeout=None):
        waiting.set()
        return real_wait(futures, timeout=timeout)

    def late_worker():
        assert waiting.wait(5)  # the scheduler is now waiting for this worker
        first._session_messages.append(_call("terminal"))
        running.set_exception(RuntimeError("stopped late"))

    monkeypatch.setattr(recovery.concurrent.futures, "wait", wait)
    thread = threading.Thread(target=late_worker)
    thread.start()
    try:
        job, _first, out = _turn(IMAGE_ERROR, ON, first=first, worker={"future": running})
    finally:
        thread.join(5)
    assert running.done() and out is None and run.built == [] and run.runs == []
    assert job[recovery.FLAG] == {"tried": False}
    assert any("the failed attempt had already called terminal" in r.getMessage() for r in caplog.records)


def test_the_retry_has_no_fallback_models_so_it_cannot_move_to_another_runtime(run):
    run.answers.append("done")
    chain = [{"provider": "codex", "model": "x", "api_mode": "codex_app_server"}]
    _turn(IMAGE_ERROR, ON, fallback_model=chain)
    assert run.built[0].setup.fallback_model is None  # the retry agent is built without the job's chain
    assert chain == [{"provider": "codex", "model": "x", "api_mode": "codex_app_server"}]  # the job's is untouched
    # ... and a chain that reaches the agent some other way is emptied before the retry runs.
    agent = SimpleNamespace(_fallback_chain=list(chain), _fallback_model=chain[0], _fallback_index=0)
    recovery.pin_runtime(agent)
    assert agent._fallback_chain == [] and agent._fallback_model is None
    bare = SimpleNamespace()
    recovery.pin_runtime(bare)
    assert not hasattr(bare, "_fallback_chain")


def test_a_worker_that_finishes_within_the_wait_is_settled():
    done = concurrent.futures.Future()
    done.set_result({})
    assert recovery.worker_settled({"future": done}) is True
    cancelled = concurrent.futures.Future()
    cancelled.cancel()
    assert recovery.worker_settled({"future": cancelled}) is True
    running = concurrent.futures.Future()
    running.set_running_or_notify_cancel()
    assert recovery.worker_settled({"future": running}, seconds=0.01) is False
    assert recovery.worker_settled(None) is False and recovery.worker_settled({"future": object()}) is False


# -- a failure a retry cannot fix --------------------------------------------------------------------------------


def test_a_refused_sign_in_gets_no_retry_and_says_what_is_needed(run):
    job, _first, out = _turn(AUTH_ERROR, ON)
    assert out is None and run.built == [] and run.runs == [] and run.torn_down == []
    assert job[recovery.FLAG] == {"tried": False}
    notice = recovery.plain_notice("cooking plan", f"RuntimeError: {AUTH_ERROR}", tried=False)
    assert notice == ("⚠️ 'cooking plan' failed: the model service refused the sign-in. I did not retry, "
                      "because trying again cannot fix this. The scheduled post did not go out. Please sign the "
                      "model service in again.")


@pytest.mark.parametrize("error", [
    "Error code: 402 - insufficient credits, please add funds to your balance",
    "Error code: 404 - {'error': {'message': 'The model `x-9` does not exist or you do not have access to it.', "
    "'code': 'model_not_found'}}",
])
def test_billing_and_a_missing_model_get_no_retry(run, error):
    _job, _first, out = _turn(error, ON)
    assert out is None and run.runs == []
    assert recovery.reason(error) in recovery._NEEDS_OWNER


def test_a_stopped_run_gets_no_retry(run):
    stopped = SimpleNamespace(is_set=lambda: True, set=lambda: None)
    _job, _first, out = _turn("Cron job 'cooking plan' was stopped: cancelled by the operator", ON,
                              cancel_event=stopped)
    assert out is None and run.runs == []


def test_off_by_default_nothing_changes(run):
    for cfg in ({}, {"cron": {}}, {"cron": {"recovery": {"enabled": "yes"}}}, {"cron": {"recovery": []}}):
        job, _first, out = _turn(IMAGE_ERROR, cfg)
        assert out is None and run.runs == [] and recovery.FLAG not in job


# -- the notice: plain language in the job's lane, commands only in the log --------------------------------------


@pytest.fixture
def compose(monkeypatch):
    monkeypatch.setattr(s, "_upsert_incident_for_failure", lambda *_a, **_kw: (False, None))
    monkeypatch.setattr(s, "_failure_streak_nudge", lambda job: "")

    def _compose(job, error, cfg=ON, agent_declared=False):
        monkeypatch.setattr(s, "load_config", lambda: cfg)
        return s._compose_run_delivery(job, success=False, error=error, final_response="", output_file=None,
                                       agent_declared=agent_declared)[0]

    return _compose


BANNED_IN_A_HOUSEHOLD_CHANNEL = ("hermes cron", "j1", "Error code", "base64", "RuntimeError", "`",
                                 "Nothing was posted")


def test_with_recovery_on_the_jobs_lane_gets_no_commands_and_the_operator_notice_goes_to_the_log(compose, caplog):
    caplog.set_level(logging.WARNING)
    job = {"id": "j1", "name": "cooking plan", recovery.FLAG: {"tried": True}}
    text = compose(job, f"RuntimeError: {IMAGE_ERROR}")
    assert text.startswith("⚠️ 'cooking plan' failed: the model service could not read an image. I tried once "
                           "more with a workaround and that failed too. The scheduled post did not go out.")
    for banned in BANNED_IN_A_HOUSEHOLD_CHANNEL:
        assert banned not in text, banned
    # The operator notice is log-only: nothing else is stamped on the job for a second send.
    assert set(job) == {"id", "name", recovery.FLAG}
    assert any("operator notice" in r.getMessage() and "hermes cron runs j1" in r.getMessage()
               for r in caplog.records)


def test_there_is_no_second_send_route_for_the_operator_notice():
    assert not hasattr(s, "_send_recovery_technical_notice")
    assert not hasattr(recovery.Settings(), "technical_notice")
    ignored = {"cron": {"recovery": {"enabled": True, "technical_notice": "slack:COPS"}}}
    assert recovery.settings(ignored) == recovery.Settings(enabled=True)


def test_failures_that_never_reached_a_retry_are_plain_too(compose):
    """A blocked setup, a failure the agent declared itself, a failure outside the agent run: with recovery on,
    none of them puts a command in the job's lane."""
    blocked = compose({"id": "j1", "name": "cooking plan"},
                      f"{s.BLOCKED_CONFIG_MARKER} model 'x' has no credentials")
    assert blocked == ("⚠️ 'cooking plan' failed: its setup needs attention before it can run. I did not "
                       "retry. The scheduled post did not go out. Please take a look when you can; the details "
                       "are in the run log.")
    declared = compose({"id": "j1", "name": "cooking plan"}, "the recipe site was down", agent_declared=True)
    assert declared.startswith("⚠️ 'cooking plan' failed: I could not complete it. I did not retry.")
    sign_in = compose({"id": "j1", "name": "cooking plan", recovery.FLAG: {"tried": False}},
                      f"RuntimeError: {AUTH_ERROR}")
    assert "I did not retry, because trying again cannot fix this." in sign_in and "sign" in sign_in
    for text in (blocked, declared, sign_in):
        for banned in BANNED_IN_A_HOUSEHOLD_CHANNEL:
            assert banned not in text, banned


def test_without_recovery_the_failure_notice_is_unchanged(compose):
    job = {"id": "j1", "name": "cooking plan"}
    text = compose(job, f"RuntimeError: {IMAGE_ERROR}", cfg={})
    assert "hermes cron runs j1" in text and job == {"id": "j1", "name": "cooking plan"}


# -- through the real run: first agent fails on the image, a fresh agent answers ---------------------------------


def _real_run(tmp_path, monkeypatch, config_text, outcomes, first_calls=()):
    """``run_job`` under the production owner seam with a fake model: each built agent takes the next outcome
    (a failed-turn result, or an answer). Returns (the run's tuple, the job dict, the agents' kwargs/prompts)."""
    from unittest.mock import MagicMock, patch

    from tests.cron.test_scheduler import _run_owned_job

    (tmp_path / "config.yaml").write_text(config_text, encoding="utf-8")
    built = []

    class FakeAgent:
        def __init__(self, *args, **kwargs):
            self.kwargs, self.prompts = kwargs, []
            self._session_messages = [] if built else [_call(name) for name in first_calls]
            built.append(self)

        def run_conversation(self, prompt, *args, **kwargs):
            self.prompts.append(prompt)
            outcome = outcomes.pop(0)
            if isinstance(outcome, dict):
                return outcome
            return {"final_response": outcome, "completed": True}

    job = {"id": "plan-job", "name": "cooking plan", "prompt": JOB_PROMPT, "deliver": "telegram:-1001"}
    runtime = {"api_key": "***", "base_url": "https://example.invalid/v1", "provider": "openrouter",
               "api_mode": "chat_completions"}
    fake_db = MagicMock()  # the owner store: the same object the run acquires
    with patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler._preflight_job_config", return_value=None), \
         patch("hermes_state_registry.acquire", return_value=fake_db), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=runtime), \
         patch("run_agent.AIAgent", FakeAgent):
        result = _run_owned_job(job, tmp_path, fake_db)
    return result, job, built


FAILED_ON_THE_IMAGE = {"final_response": "", "failed": True, "completed": False, "error": IMAGE_ERROR}
RECOVERY_ON = "model: test-model\ncron:\n  recovery:\n    enabled: true\n    max_turns: 4\n"


def test_the_real_run_recovers_from_the_rejected_image_with_a_fresh_capped_gated_agent(tmp_path, monkeypatch):
    (success, output, final, error), _job, built = _real_run(
        tmp_path, monkeypatch, RECOVERY_ON, [dict(FAILED_ON_THE_IMAGE), "Tonight: lentil soup."])
    assert (success, error) == (True, None)
    assert final == "Tonight: lentil soup.\n\n(The first attempt failed; this is from one automatic retry.)"
    assert "Tonight: lentil soup." in output
    first, retry = built
    assert first.prompts and len(retry.prompts) == 1
    assert "must be valid base64" in retry.prompts[0] and "must be valid base64" not in first.prompts[0]
    assert retry.kwargs["max_iterations"] == 4
    assert "cronjob" in retry.kwargs["disabled_toolsets"] and "messaging" in retry.kwargs["disabled_toolsets"]
    # The real worker had finished before the retry was built; the retry carries the gate and no fallback.
    assert isinstance(retry.__dict__["_tool_call_policy"], recovery.ReadOnlyGate)
    assert retry.kwargs["fallback_model"] is None
    assert "_tool_call_policy" not in first.__dict__


def test_the_real_run_gives_no_retry_when_the_first_attempt_had_already_acted(tmp_path, monkeypatch):
    (success, _output, final, error), _job, built = _real_run(
        tmp_path, monkeypatch, RECOVERY_ON, [dict(FAILED_ON_THE_IMAGE)], first_calls=["terminal"])
    assert success is False and final == "" and len(built) == 1
    assert "must be valid base64" in error


def test_the_real_run_reports_the_first_error_when_the_retry_fails_too(tmp_path, monkeypatch):
    (success, _output, final, error), _job, built = _real_run(
        tmp_path, monkeypatch, RECOVERY_ON,
        [dict(FAILED_ON_THE_IMAGE), {"final_response": "", "failed": True, "completed": False, "error": "again"}])
    assert success is False and final == "" and len(built) == 2
    assert "must be valid base64" in error and "again" not in error


def test_the_real_run_without_the_setting_fails_once_as_before(tmp_path, monkeypatch):
    (success, _output, _final, error), job, built = _real_run(
        tmp_path, monkeypatch, "model: test-model\n", [dict(FAILED_ON_THE_IMAGE)])
    assert success is False and "must be valid base64" in error and len(built) == 1
    assert recovery.FLAG not in job


# -- settings and the time cap -----------------------------------------------------------------------------------


def test_settings_read_the_profile_config_and_fall_back_to_defaults():
    assert recovery.settings({}) == recovery.Settings()
    assert recovery.settings(ON) == recovery.Settings(True, 120.0, 6, ())
    odd = {"cron": {"recovery": {"enabled": True, "max_seconds": -5, "max_turns": True,
                                 "read_tools": "hindsight_recall"}}}
    assert recovery.settings(odd) == recovery.Settings(True, 300.0, 15, ())
    named = {"cron": {"recovery": {"enabled": True, "read_tools": ["b_recall", "a_recall", "b_recall"]}}}
    assert recovery.settings(named).read_tools == ("a_recall", "b_recall")


def test_the_deadline_is_set_by_time_or_by_the_callers_own_cancel():
    now = [100.0]
    outer = SimpleNamespace(flag=False, reason="cancelled by the operator")
    outer.is_set = lambda: outer.flag
    deadline = recovery.Deadline(outer, 60, clock=lambda: now[0])
    assert not deadline.is_set()
    now[0] = 159.0
    assert not deadline.is_set()
    now[0] = 160.0
    assert deadline.is_set() and deadline.reason == "the recovery attempt ran out of time"
    outer.flag = True
    assert deadline.reason == "cancelled by the operator"
    assert recovery.Deadline(None, 60, clock=lambda: 0.0).is_set() is False
