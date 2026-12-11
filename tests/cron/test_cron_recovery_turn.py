"""One bounded recovery turn after a failed cron run (cron/recovery.py; ``cron.recovery`` in config.yaml).

Replays the 2026-12-11 failure class (the provider rejects an image in the request: a retry that works around
the image can succeed) and one failure a retry cannot fix (a refused sign-in)."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import cron.scheduler as s
from cron import recovery

IMAGE_ERROR = ("Error code: 400 - {'error': {'message': \"Invalid 'input[3].content[1].image_url'. Expected a "
               "base64-encoded data URL with an image MIME type: input_image image_url must be valid base64\"}}")
AUTH_ERROR = "Error code: 401 - {'error': {'message': 'Incorrect API key provided', 'code': 'invalid_api_key'}}"
ON = {"cron": {"recovery": {"enabled": True, "max_seconds": 120, "max_turns": 6}}}
JOB_PROMPT = "Post this morning's cooking plan"


class _Agent:
    def __init__(self, name):
        self.name = name


@pytest.fixture
def run(monkeypatch):
    """The seams ``_recovery_turn`` drives, faked: agent construction, the watchdog run, teardown."""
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
        return {"final_response": answer, "completed": True}

    monkeypatch.setattr(s, "_construct_cron_agent", construct)
    monkeypatch.setattr(s, "_run_agent_with_watchdog", watchdog)
    monkeypatch.setattr(s, "_teardown_cron_agent", lambda agent, job_id, **kw: state.torn_down.append(agent))
    return state


def _turn(error, cfg, job=None, cancel_event=None, max_iterations=90):
    job = {"id": "j1", "name": "cooking plan"} if job is None else job
    first = _Agent("first")
    setup = s._CronAgentSetup(model="m", runtime={}, max_iterations=max_iterations)
    scope = SimpleNamespace(workdir=None, task_id="task-1")
    out = s._recovery_turn(RuntimeError(error), first, object, job, "j1", "cooking plan", cfg, setup, scope,
                           JOB_PROMPT, "cron_j1_x", None, cancel_event, {})
    return job, first, out


# -- the 2026-12-11 class: a retry that works around the failing step --------------------------------------------


def test_a_failed_run_gets_one_capped_retry_and_its_answer_is_delivered_with_one_line(run, caplog):
    caplog.set_level(logging.INFO)
    run.answers.append("Tonight: lentil soup. (One photo could not be read, so I left it out.)")
    job, first, (agent, result, final) = _turn(IMAGE_ERROR, ON)
    assert run.torn_down == [first] and agent is run.built[0].agent  # the failed agent is released first
    assert len(run.runs) == 1  # exactly one retry
    assert final == ("Tonight: lentil soup. (One photo could not be read, so I left it out.)\n\n"
                     "(The first attempt failed; this is from one automatic retry.)")
    assert final.count("\n\n(") == 1 and "hermes cron" not in final
    assert recovery.FLAG not in job  # recovered: nothing is reported as a failure
    # The retry sees the job as written, the error, and its limits.
    prompt = run.runs[0].prompt
    assert prompt.startswith(JOB_PROMPT) and "must be valid base64" in prompt
    assert "do not create, edit, pause or remove scheduled jobs" in prompt and "do not send messages" in prompt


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
    job, first, (agent, result, final) = _turn(IMAGE_ERROR, ON)
    assert result is None and final == "" and agent is run.built[0].agent  # handed back for the run's teardown
    assert len(run.runs) == 1  # never a second retry
    assert job[recovery.FLAG] == {"tried": True, "technical_notice": "log"}
    notice = recovery.plain_notice("cooking plan", f"RuntimeError: {IMAGE_ERROR}", tried=True)
    assert notice == ("⚠️ 'cooking plan' did not run: the model service could not read an image. I tried once "
                      "more with a workaround and that failed too. Nothing was posted. Please take a look when "
                      "you can; the details are in the run log.")


# -- a failure a retry cannot fix --------------------------------------------------------------------------------


def test_a_refused_sign_in_gets_no_retry_and_says_what_is_needed(run):
    job, _first, out = _turn(AUTH_ERROR, ON)
    assert out is None and run.built == [] and run.runs == [] and run.torn_down == []
    assert job[recovery.FLAG] == {"tried": False, "technical_notice": "log"}
    notice = recovery.plain_notice("cooking plan", f"RuntimeError: {AUTH_ERROR}", tried=False)
    assert notice == ("⚠️ 'cooking plan' did not run: the model service refused the sign-in. I did not retry, "
                      "because trying again cannot fix this. Nothing was posted. Please sign the model service "
                      "in again.")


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


# -- the notice: plain language in the job's lane, commands only for the operator --------------------------------


@pytest.fixture
def compose(monkeypatch):
    monkeypatch.setattr(s, "_upsert_incident_for_failure", lambda *_a, **_kw: (False, None))
    monkeypatch.setattr(s, "_failure_streak_nudge", lambda job: "")

    def _compose(job, error, cfg=ON, agent_declared=False):
        monkeypatch.setattr(s, "load_config", lambda: cfg)
        return s._compose_run_delivery(job, success=False, error=error, final_response="", output_file=None,
                                       agent_declared=agent_declared)[0]

    return _compose


BANNED_IN_A_HOUSEHOLD_CHANNEL = ("hermes cron", "j1", "Error code", "base64", "RuntimeError", "`")


def test_with_recovery_on_the_jobs_lane_gets_no_commands_and_the_operator_notice_goes_to_the_log(compose, caplog):
    caplog.set_level(logging.WARNING)
    job = {"id": "j1", "name": "cooking plan", recovery.FLAG: {"tried": True, "technical_notice": "log"}}
    text = compose(job, f"RuntimeError: {IMAGE_ERROR}")
    assert text.startswith("⚠️ 'cooking plan' did not run: the model service could not read an image. I tried "
                           "once more with a workaround and that failed too.")
    for banned in BANNED_IN_A_HOUSEHOLD_CHANNEL:
        assert banned not in text, banned
    assert "hermes cron runs j1" in job["_recovery_technical_notice"]
    assert any("operator notice" in r.getMessage() and "hermes cron runs j1" in r.getMessage()
               for r in caplog.records)


def test_failures_that_never_reached_a_retry_are_plain_too(compose):
    """A blocked setup, a failure the agent declared itself, a failure outside the agent run: with recovery on,
    none of them puts a command in the job's lane."""
    blocked = compose({"id": "j1", "name": "cooking plan"},
                      f"{s.BLOCKED_CONFIG_MARKER} model 'x' has no credentials")
    assert blocked == ("⚠️ 'cooking plan' did not run: its setup needs attention before it can run. I did not "
                       "retry. Nothing was posted. Please take a look when you can; the details are in the run "
                       "log.")
    declared = compose({"id": "j1", "name": "cooking plan"}, "the recipe site was down", agent_declared=True)
    assert declared.startswith("⚠️ 'cooking plan' did not run: I could not complete it. I did not retry.")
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


class _Fence:
    def __init__(self, lost=False):
        self._lost = lost

    def lost(self):
        return self._lost

    @contextmanager
    def side_effect_fence(self):
        yield not self._lost


def test_the_operator_notice_goes_to_its_configured_target_and_the_flags_never_outlive_the_fire(monkeypatch):
    sent = []
    monkeypatch.setattr(s, "_deliver_result",
                        lambda job, text, **kw: sent.append((job["deliver"], job.get("failure_deliver"), text,
                                                             "execution_id" in job, kw["for_failure"])))
    job = {"id": "j1", "deliver": "slack:CFAMILY", "execution_id": "e1", "_recovery_technical_notice": "TECH",
           recovery.FLAG: {"tried": True, "technical_notice": "slack:COPS"}}
    s._send_recovery_technical_notice(job, _Fence(), adapters={}, loop=None)
    assert sent == [("slack:COPS", "slack:COPS", "TECH", False, True)]
    assert job == {"id": "j1", "deliver": "slack:CFAMILY", "execution_id": "e1"}


@pytest.mark.parametrize("flag, fence", [
    ({"tried": True, "technical_notice": "log"}, _Fence()),
    ({"tried": True, "technical_notice": "slack:COPS"}, _Fence(lost=True)),
    (None, _Fence()),
])
def test_the_operator_notice_is_not_sent_to_the_log_target_after_a_lost_claim_or_without_a_flag(monkeypatch, flag,
                                                                                                fence):
    sent = []
    monkeypatch.setattr(s, "_deliver_result", lambda *a, **kw: sent.append(a))
    job = {"id": "j1", "_recovery_technical_notice": "TECH"}
    if flag is not None:
        job[recovery.FLAG] = flag
    s._send_recovery_technical_notice(job, fence, adapters={}, loop=None)
    assert sent == [] and job == {"id": "j1"}


# -- through the real run: first agent fails on the image, a fresh agent answers ---------------------------------


def _real_run(tmp_path, monkeypatch, config_text, outcomes):
    """``run_job`` under the production owner seam with a fake model: each built agent takes the next outcome
    (a failed-turn result, or an answer). Returns (the run's tuple, the job dict, the agents' kwargs/prompts)."""
    from unittest.mock import MagicMock, patch

    from tests.cron.test_scheduler import _run_owned_job

    (tmp_path / "config.yaml").write_text(config_text, encoding="utf-8")
    built = []

    class FakeAgent:
        def __init__(self, *args, **kwargs):
            self.kwargs, self.prompts = kwargs, []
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


def test_the_real_run_recovers_from_the_rejected_image_with_a_fresh_capped_agent(tmp_path, monkeypatch):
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
    assert recovery.settings(ON) == recovery.Settings(True, 120.0, 6, "log")
    odd = {"cron": {"recovery": {"enabled": True, "max_seconds": -5, "max_turns": True,
                                 "technical_notice": " slack:COPS "}}}
    assert recovery.settings(odd) == recovery.Settings(True, 300.0, 15, "slack:COPS")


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
