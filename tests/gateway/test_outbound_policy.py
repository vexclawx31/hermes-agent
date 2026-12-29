"""gateway/outbound_policy.py: the per-profile outbound gate for core sends (send_message_tool, cron delivery)."""

import asyncio
import json
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from approval.context import reset_current_session_key, set_current_session_key
from cron.jobs import create_job, get_job, update_job
from cron.made_in import keeps_chat_limits
from cron.scheduler import run_job
from cron.scheduler_run_scope import _CronRunScope
from gateway.config import Platform
from gateway import outbound_policy as op
from gateway.outbound.send import send_message_tool
from gateway.platform_registry import PlatformEntry, platform_registry
from gateway.session_context import clear_session_vars, set_session_vars
from hermes_cli.console_engine import ConsoleCommandError, _cron_pause, _cron_resume, _cron_run
from hermes_cli.cron import cron_command
from hermes_constants import get_hermes_home
from tools.code_execution_env import _build_child_env
from tools.code_execution_tool import execute_code
from tools.code_kernel import shutdown_all_kernels
from tools.cronjob_tools import cronjob

SLACK_CHANNEL = "C0123456789"
SLACK_USER = "U0123456789"
SLACK_DM = "D0123456789"


def _cfg(mode):
    return {} if mode is None else {"outbound_policy": {"slack": mode}}


def _hook(verdicts, calls=None):
    def invoke(name, **kwargs):
        assert name == op.HOOK
        if calls is not None:
            calls.append(kwargs)
        if isinstance(verdicts, Exception):
            raise verdicts
        return verdicts(kwargs) if callable(verdicts) else list(verdicts)
    return invoke


# ---- mode parsing

@pytest.mark.parametrize("config, expected", [
    ({}, None), ({"outbound_policy": {}}, None), ({"outbound_policy": {"telegram": "enforce"}}, None),
    (_cfg("audit"), "audit"), (_cfg("enforce"), "enforce"),
    ({"outbound_policy": {"slack": "maybe"}}, "enforce"), ({"outbound_policy": "on"}, "enforce"),
])
def test_policy_mode(config, expected):
    assert op.policy_mode("slack", config) == expected


# ---- verdicts

def test_unset_never_asks_the_hook():
    calls = []
    with patch("hermes_cli.plugins.invoke_hook", side_effect=_hook([], calls)):
        assert op.authorize_outbound("slack", action="send", chat_id=SLACK_CHANNEL, path="core", config={}) is None
    assert calls == []


def test_enforce_allows_only_an_explicit_allow():
    with patch("hermes_cli.plugins.invoke_hook", side_effect=_hook([{"allow": True}])):
        assert op.authorize_outbound("slack", action="send", chat_id=SLACK_CHANNEL, path="core", config=_cfg("enforce")) is None
    with patch("hermes_cli.plugins.invoke_hook", side_effect=_hook([{"allow": False, "reason": "not a member"}])):
        out = op.authorize_outbound("slack", action="send", chat_id=SLACK_CHANNEL, path="core", config=_cfg("enforce"))
    assert out == "Refusing to send to slack: not a member"


@pytest.mark.parametrize("verdicts", [[], [None], ["yes"], [{"reason": "no allow key"}], RuntimeError("boom")])
def test_enforce_fails_closed_without_a_verdict(verdicts):
    with patch("hermes_cli.plugins.invoke_hook", side_effect=_hook(verdicts)):
        out = op.authorize_outbound("slack", action="send", chat_id=SLACK_CHANNEL, path="core", config=_cfg("enforce"))
    assert out and out.startswith("Refusing to send to slack")


def test_hung_policy_plugin_is_abandoned_and_refused(monkeypatch):
    import threading
    import time
    from hermes_cli.plugins import PluginManager

    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.15)
    hold = threading.Event()

    def hung(**_kwargs):
        hold.wait(timeout=10.0)
        return {"allow": True}

    manager = PluginManager()
    manager._hooks[op.HOOK] = [hung]
    started = time.monotonic()
    with patch("hermes_cli.plugins.invoke_hook", side_effect=manager.invoke_hook):
        out = op.authorize_outbound("slack", action="send", chat_id=SLACK_CHANNEL, path="core", config=_cfg("enforce"))
    hold.set()
    assert time.monotonic() - started < 5.0
    assert out and "no outbound policy answered" in out


def test_audit_logs_but_never_blocks(caplog):
    with patch("hermes_cli.plugins.invoke_hook", side_effect=_hook([{"allow": False, "reason": "dm"}])):
        with caplog.at_level("WARNING"):
            assert op.authorize_outbound("slack", action="send", chat_id=SLACK_DM, text="secret text",
                                         path="core", config=_cfg("audit")) is None
    assert "WOULD REFUSE (audit)" in caplog.text
    assert "secret text" not in caplog.text


def test_hook_receives_bound_fields():
    calls = []
    with patch("hermes_cli.plugins.invoke_hook", side_effect=_hook([{"allow": True}], calls)):
        op.authorize_outbound("slack", action="send", chat_id=SLACK_CHANNEL, thread_id="1700000000.000100", text="t",
                              path="cron", cron_job_id="job1", cron_target="explicit:slack:C0123456789",
                              config=_cfg("enforce"))
    call_id = calls[0].pop("call_id")
    assert isinstance(call_id, str) and len(call_id) == 32
    assert calls[0] == {"platform": "slack", "action": "send", "chat_id": SLACK_CHANNEL,
                        "thread_id": "1700000000.000100", "text": "t", "path": "cron", "stage": "resolved",
                        "cron_job_id": "job1", "cron_target": "explicit:slack:C0123456789"}


@pytest.mark.parametrize("name", ["Slack", "SLACK", " slack "])
def test_platform_name_case_never_skips_the_policy(name):
    calls = []
    with patch("hermes_cli.plugins.invoke_hook", side_effect=_hook([{"allow": False, "reason": "no"}], calls)):
        out = op.authorize_outbound(name, action="send", chat_id=SLACK_CHANNEL, path="cron", config=_cfg("enforce"))
    assert out == "Refusing to send to slack: no"
    assert calls[0]["platform"] == "slack"
    assert op.policy_mode(name, _cfg("enforce")) == "enforce"


@pytest.mark.parametrize("verdicts", [
    [{"allow": True}, {"allow": False, "reason": "second plugin refuses"}],
    [{"allow": False, "reason": "second plugin refuses"}, {"allow": True}],
])
def test_any_refusal_wins_over_an_allow(verdicts):
    with patch("hermes_cli.plugins.invoke_hook", side_effect=_hook(verdicts)):
        out = op.authorize_outbound("slack", action="send", chat_id=SLACK_CHANNEL, path="core", config=_cfg("enforce"))
    assert out == "Refusing to send to slack: second plugin refuses"


def test_concurrent_checks_each_get_a_verdict(monkeypatch):
    """Two sends at once are two calls: the second must not be skipped as a duplicate of the first."""
    import threading
    from hermes_cli.plugins import PluginManager

    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 5.0)
    entered, release = threading.Barrier(2, timeout=5.0), threading.Event()

    def slow_allow(**_kwargs):
        entered.wait()
        release.wait(timeout=5.0)
        return {"allow": True}

    manager = PluginManager()
    manager._hooks[op.HOOK] = [slow_allow]
    results = []

    def check():
        results.append(op.authorize_outbound("slack", action="send", chat_id=SLACK_CHANNEL, path="cron",
                                             cron_job_id="j", config=_cfg("enforce")))

    with patch("hermes_cli.plugins.invoke_hook", side_effect=manager.invoke_hook):
        threads = [threading.Thread(target=check) for _ in range(2)]
        for thread in threads:
            thread.start()
        release.set()
        for thread in threads:
            thread.join(timeout=10.0)
    assert results == [None, None]


# ---- send_message_tool: user targets are refused BEFORE user->DM resolution

def _send(target, mode, verdict_fn):
    sent, resolved, calls = [], [], []
    slack_cfg = SimpleNamespace(enabled=True, token="xoxb-t", extra={})
    config = SimpleNamespace(platforms={Platform.SLACK: slack_cfg},
                             get_home_channel=lambda _p: SimpleNamespace(chat_id=SLACK_CHANNEL))

    async def _record(platform, pconfig, chat_id, message, **kwargs):
        sent.append(chat_id)
        return {"success": True, "message_id": "m1"}

    async def _resolve(_token, target_ref):
        resolved.append(target_ref)
        return (SLACK_DM, None)

    with patch("gateway.config.load_gateway_config", return_value=config), \
            patch("tools.context.is_interrupted", return_value=False), \
            patch("gateway.outbound.send.run_async", side_effect=lambda c: asyncio.run(c)), \
            patch("gateway.outbound.send._send_to_platform", side_effect=_record), \
            patch("gateway.outbound.send._resolve_slack_user_target", side_effect=_resolve), \
            patch("gateway.mirror.mirror_to_session", return_value=False), \
            patch("hermes_cli.config.load_config_readonly", return_value=_cfg(mode)), \
            patch("hermes_cli.plugins.invoke_hook", side_effect=_hook(verdict_fn, calls)):
        result = json.loads(send_message_tool({"action": "send", "target": target, "message": "hello"}))
    return result, sent, resolved, calls


def _slack_rule(kwargs):
    chat = kwargs["chat_id"] or ""
    if not chat.startswith("C"):
        return [{"allow": False, "reason": "DMs and user targets are not allowed"}]
    return [{"allow": True}]


def test_user_target_refused_before_resolution():
    result, sent, resolved, calls = _send(f"slack:{SLACK_USER}", "enforce", _slack_rule)
    assert "DMs and user targets" in result["error"]
    assert sent == [] and resolved == []  # conversations.open never ran
    assert [c["stage"] for c in calls] == ["target"]


def test_channel_send_checked_at_both_stages():
    result, sent, resolved, calls = _send(f"slack:{SLACK_CHANNEL}", "enforce", _slack_rule)
    assert result == {"success": True, "message_id": "m1"}
    assert sent == [SLACK_CHANNEL] and resolved == []  # a channel id opens no conversation
    assert [c["stage"] for c in calls] == ["target", "resolved"]
    assert all(c["path"] == "core" for c in calls)


def test_unset_policy_keeps_todays_behaviour():
    result, sent, resolved, calls = _send(f"slack:{SLACK_USER}", None, _slack_rule)
    assert result == {"success": True, "message_id": "m1"}
    assert sent == [SLACK_DM] and calls == []
    assert resolved == [f"user:{SLACK_USER}"]  # today's user->DM resolution still runs


def test_enforce_without_plugin_refuses():
    result, sent, _resolved, _calls = _send(f"slack:{SLACK_CHANNEL}", "enforce", lambda _k: [])
    assert "no outbound policy answered" in result["error"]
    assert sent == []


# ---- one platform, several spellings

@pytest.mark.parametrize("asked, configured", [
    ("slack-platform", "slack"), ("Slack-Platform ", "slack"), ("slack", "slack-platform"), ("SLACK", "Slack")])
def test_every_spelling_of_a_platform_meets_its_policy(asked, configured):
    calls, config = [], {"outbound_policy": {configured: "enforce"}}
    with patch("hermes_cli.plugins.invoke_hook", side_effect=_hook([{"allow": False, "reason": "not a member"}], calls)):
        answer = op.authorize_outbound(asked, action="send", chat_id=SLACK_CHANNEL, path="cron", cron_job_id="j", config=config)
    assert answer == "Refusing to send to slack: not a member"
    assert [call["platform"] for call in calls] == ["slack"]


def test_two_spellings_in_the_settings_keep_the_stricter_one():
    for section in ({"slack": "audit", "slack-platform": "enforce"}, {"slack-platform": "enforce", "slack": "audit"}):
        assert op.policy_mode("slack", {"outbound_policy": section}) == "enforce"


def test_an_unknown_platform_is_refused_only_while_something_is_enforced():
    def ask(section):
        with patch("hermes_cli.plugins.invoke_hook", side_effect=_hook([{"allow": True}])):
            return op.authorize_outbound("nonsense", action="send", chat_id="1", path="cron", config={"outbound_policy": section})
    assert "unknown platform" in ask({"slack": "enforce"})
    assert "unknown platform" in ask({"slack": "tpyo"})
    assert ask({"slack": "audit"}) is None and ask({}) is None and ask(None) is None


def test_a_known_platform_without_a_policy_is_still_not_asked():
    calls = []
    with patch("hermes_cli.plugins.invoke_hook", side_effect=_hook([], calls)):
        assert op.authorize_outbound("telegram", action="send", chat_id="1", path="core", config=_cfg("enforce")) is None
    assert calls == []


def test_a_plugin_platform_whose_own_name_ends_in_platform_keeps_it():
    names = ("duo", "duo-platform")
    for name in names:
        platform_registry.register(PlatformEntry(name=name, label=name, adapter_factory=lambda _c: None, check_fn=lambda: True, source="plugin"))
    try:
        for mode, reached in (("audit", ["duo-platform"]), ("enforce", ["duo-platform"])):
            calls, config = [], {"outbound_policy": {"duo-platform": mode}}
            with patch("hermes_cli.plugins.invoke_hook", side_effect=_hook([{"allow": True}], calls)):
                for name in names:
                    assert op.authorize_outbound(name, action="send", chat_id="1", path="cron", config=config) is None
            assert [call["platform"] for call in calls] == reached
    finally:
        for name in names:
            platform_registry.unregister(name)


def test_audit_never_blocks_an_unknown_platform():
    with patch("hermes_cli.plugins.invoke_hook", side_effect=_hook([{"allow": False, "reason": "no"}])):
        assert op.authorize_outbound("nonsense", action="send", chat_id="1", path="cron", config={"outbound_policy": {"nonsense": "audit"}}) is None


@pytest.mark.parametrize("name", ["telegram", "Telegram-Platform", "telegram -platform-platform", "canvas-platform", "duo-platform"])
def test_the_one_form_stays_the_same(name):
    assert op.canonical_platform(op.canonical_platform(name)) == op.canonical_platform(name)


# ---- read_only_from: chats whose commands may not send

def _sent_from(chat, config, targets=("slack:" + SLACK_CHANNEL,)):
    """The answers to a send that a command of *chat* makes, and whether it got as far as handling the send."""
    handled = []
    tokens = set_session_vars(platform=chat, chat_id="home", chat_type="dm", user_id="jo") if chat else []
    try:
        with patch("hermes_cli.config.load_config_readonly", return_value=config), \
                patch("gateway.outbound.send._handle_send", side_effect=lambda args: handled.append(args["target"]) or "{}"):
            answers = [json.loads(send_message_tool({"target": target, "message": "t"})) for target in targets]
    finally:
        clear_session_vars(tokens)
    return answers, handled


def test_a_read_only_chat_sends_nowhere():
    targets = ("slack:" + SLACK_CHANNEL, "whatsapp:123@g.us", "telegram:1001", "telegram")
    answers, handled = _sent_from("canvas", {"outbound_policy": {"read_only_from": ["Canvas"]}}, targets)
    assert handled == []
    assert all("run from canvas can't send messages" in answer["error"] for answer in answers)


@pytest.mark.parametrize("chat, config", [
    ("canvas", {}), ("canvas", {"outbound_policy": None}), ("canvas", {"outbound_policy": {"slack": "enforce"}}),
    ("canvas", {"outbound_policy": {"read_only_from": []}}), ("slack", {"outbound_policy": {"read_only_from": ["canvas"]}}),
    ("", {"outbound_policy": {"read_only_from": ["canvas"]}}), ("", {"outbound_policy": {"read_only_from": "broken"}})])
def test_every_other_chat_and_a_plain_shell_still_send(chat, config):
    assert _sent_from(chat, config)[1] == ["slack:" + SLACK_CHANNEL]


@pytest.mark.parametrize("name", ["slack-platform", " Slack "])
def test_a_read_only_chat_may_be_listed_in_any_spelling(name):
    assert _sent_from("slack", {"outbound_policy": {"read_only_from": [name]}})[1] == []


def test_a_plugin_chat_is_listed_by_its_manifest_name_too():
    assert _sent_from("canvas", {"outbound_policy": {"read_only_from": ["canvas-platform"]}})[1] == []


@pytest.mark.parametrize("value", ["canvas", ["canvas", 7], [""], {"canvas": True}, True])
def test_a_malformed_list_refuses_in_every_chat(value):
    assert _sent_from("slack", {"outbound_policy": {"read_only_from": value}})[1] == []


@pytest.mark.parametrize("section", [["canvas"], "canvas", True, 0, []])
def test_a_section_that_is_no_mapping_refuses_in_every_chat(section):
    assert _sent_from("slack", {"outbound_policy": section})[1] == []


def test_an_unreadable_config_refuses_in_every_chat():
    tokens = set_session_vars(platform="slack", chat_id="home")
    try:
        with patch("hermes_cli.config.load_config_readonly", side_effect=OSError("unreadable")):
            assert "Nothing was sent" in op.read_only_chat_refusal()
    finally:
        clear_session_vars(tokens)


def test_read_only_from_is_no_platform_mode():
    config = {"outbound_policy": {"read_only_from": ["canvas"]}}
    assert op.policy_mode("slack", config) is None and op.policy_mode("canvas", config) is None


@pytest.mark.parametrize("verdict, sends", [({"allow": True}, True), ({"allow": False, "reason": "not on the list"}, False), (None, False)])
def test_where_from_leaves_where_to_alone(verdict, sends):
    """``read_only_from`` beside ``telegram: enforce``: an allowlist plugin gets the same question and decides the same."""
    seen = []
    for extra in ({}, {"read_only_from": ["canvas"]}):
        calls, config = [], {"outbound_policy": {"telegram": "enforce", **extra}}
        tokens = set_session_vars(platform="telegram", chat_id="1001", chat_type="dm", user_id="jo")
        try:
            with patch("hermes_cli.plugins.invoke_hook", side_effect=_hook([verdict], calls)):
                assert op.read_only_chat_refusal(config) is None
                answer = op.authorize_outbound("telegram", action="send", chat_id="1001", text="t", path="core", config=config)
        finally:
            clear_session_vars(tokens)
        assert (answer is None) is sends
        seen.append((answer, [{name: value for name, value in call.items() if name != "call_id"} for call in calls]))
    assert seen[0] == seen[1] and len(seen[0][1]) == 1


def _cron_from(chat, **args):
    """The exit code of a `hermes cron` command that *chat* runs, and whether the subcommand itself was reached."""
    reached = []
    subcommand = args["cron_command"] or "list"
    tokens = set_session_vars(platform=chat, chat_id="home")
    try:
        with patch("hermes_cli.config.load_config_readonly", return_value={"outbound_policy": {"read_only_from": ["canvas"]}}), \
                patch.dict("hermes_cli.cron._CRON_SUBCOMMANDS", {subcommand: lambda _args: reached.append(subcommand) or 0}):
            code = cron_command(SimpleNamespace(**args))
    finally:
        clear_session_vars(tokens)
    return code, reached


@pytest.mark.parametrize("args", [
    *({"cron_command": name} for name in ("create", "add", "edit", "pause", "resume", "run", "cancel", "remove", "tick")),
    {"cron_command": "incidents", "incident_action": "ack"}, {"cron_command": "notepad", "notepad_action": "set"}])
def test_a_read_only_chat_changes_no_cron_job(args, capsys):
    assert _cron_from("canvas", **args) == (1, [])
    assert "can't change cron jobs" in capsys.readouterr().out
    assert _cron_from("slack", **args) == (0, [args["cron_command"]])


@pytest.mark.parametrize("args", [
    *({"cron_command": name} for name in (None, "list", "status", "doctor", "runs")),
    {"cron_command": "incidents", "incident_action": "list"}, {"cron_command": "notepad", "notepad_action": None}])
def test_a_read_only_chat_still_looks_at_cron_jobs(args):
    assert _cron_from("canvas", **args)[0] == 0


_CHILD = """
from unittest.mock import patch
from gateway.outbound.send import send_message_tool
with patch("gateway.outbound.send._handle_send", return_value="handled"):
    print(send_message_tool({"target": "slack:C1", "message": "t"}))
"""


@pytest.mark.parametrize("chat, sends", [("canvas", False), ("slack", True)])
def test_a_script_that_execute_code_starts_knows_its_chat(chat, sends, tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    (home / "config.yaml").write_text("outbound_policy:\n  read_only_from: [canvas]\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    tokens = set_session_vars(platform=chat, chat_id="home")
    try:
        env = _build_child_env(rpc_endpoint="unused", rpc_token="unused", tmpdir=str(tmp_path), child_python=sys.executable)
    finally:
        clear_session_vars(tokens)
    child = subprocess.run([sys.executable, "-c", _CHILD], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False)
    assert child.returncode == 0, child.stderr
    assert (child.stdout.strip() == "handled") is sends
    assert ("can't send messages" in child.stdout) is not sends


_ONE_COMMAND = "from gateway.outbound_policy import read_only_chat_refusal as asked; print(asked() or 'may send')"


@pytest.fixture
def one_shell(tmp_path):
    from terminal_backends.local import LocalEnvironment
    shell = LocalEnvironment(cwd=str(tmp_path), timeout=60)
    shell.init_session()
    yield shell
    shell.cleanup()


def _job_made_in(chat, **fields):
    """A stored job, made in *chat* as the gateway binds a turn there; Canvas can't receive later messages, so its jobs have no ``origin``."""
    tokens = set_session_vars(platform=chat, chat_id="home", async_delivery=chat != "canvas") if chat else []
    try:
        made = json.loads(cronjob(action="create", schedule="every 2h", deliver="local", **fields))
    finally:
        clear_session_vars(tokens)
    return get_job(made["job_id"])


def _change_from_slack(job, **fields):
    tokens = set_session_vars(platform="slack", chat_id="home")
    try:
        assert json.loads(cronjob(action="update", job_id=job["id"], **fields))["success"]
    finally:
        clear_session_vars(tokens)
    return get_job(job["id"])


@pytest.mark.platforms("posix")
def test_a_running_job_keeps_the_limits_of_the_chat_it_was_made_in(tmp_path, one_shell):
    """In the scheduler's process, in its shell's commands and in its scripts. One shell serves all jobs, so none may inherit another's."""
    (get_hermes_home() / "config.yaml").write_text(json.dumps({"outbound_policy": {"read_only_from": ["canvas"]}}))
    root = str(Path(op.__file__).parents[1])

    @keeps_chat_limits
    def run(job):
        scope = _CronRunScope(job, job["id"], "run")
        scope.enter()
        try:
            command = one_shell.execute(f"cd {shlex.quote(root)} && {shlex.quote(sys.executable)} -c {shlex.quote(_ONE_COMMAND)}")["output"]
            env = _build_child_env(rpc_endpoint="unused", rpc_token="unused", tmpdir=str(tmp_path), child_python=sys.executable)
            return op.read_only_chat_refusal(), command, env
        finally:
            scope.exit()

    for made_in, sends in (("canvas", False), ("slack", True), ("canvas", False), (None, True)):
        here, command, env = run(_job_made_in(made_in, prompt="report"))
        script = subprocess.run([sys.executable, "-c", _ONE_COMMAND], env=env, cwd=root, capture_output=True, text=True, timeout=60, check=True).stdout
        assert (here is None) is sends
        assert ("may send" in command, "may send" in script) == (sends, sends), (made_in, command, script)
    assert op.read_only_chat_refusal() is None  # Nothing is left behind.


def test_a_job_changed_elsewhere_keeps_the_chat_it_was_made_in():
    """Its own script included, which runs before the agent or instead of it, and also when a person in the other chat starts it."""
    (get_hermes_home() / "config.yaml").write_text(json.dumps({"outbound_policy": {"read_only_from": ["canvas"]}}))
    scripts = get_hermes_home() / "scripts"
    scripts.mkdir()
    (scripts / "send.py").write_text(f"import sys; sys.path.insert(0, {str(Path(op.__file__).parents[1])!r})\n{_ONE_COMMAND}")
    for made_in, sends in (("canvas", False), ("slack", True)):
        job = _change_from_slack(_job_made_in(made_in, prompt="report"), prompt="another report", script="send.py", no_agent=True)
        with pytest.raises(ValueError, match="made_in"):
            update_job(job["id"], {"made_in": "slack"})
        for started_in in (None, "slack"):
            tokens = set_session_vars(platform=started_in, chat_id="home") if started_in else []
            ok, output, _, error = run_job(job)
            clear_session_vars(tokens)
            assert ok, error
            assert ("may send" in output) is sends, output


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("job_first", [True, False])
@pytest.mark.parametrize("made_in, started_in", [("canvas", "slack"), ("slack", "canvas"), (None, "canvas")])
def test_a_job_and_the_chat_that_starts_it_never_share_a_python_process(made_in, started_in, job_first):
    """Its environment is fixed when it starts: the job would get the chat's freedom, or the chat the job's limits."""
    (get_hermes_home() / "config.yaml").write_text(json.dumps({"outbound_policy": {"read_only_from": ["canvas"]}, "terminal": {"backend": "local"},
                                                                    "approvals": {"mode": "off", "cron_mode": "approve"}}))
    job = _job_made_in(made_in, prompt="report")
    cell = f"import sys; sys.path.insert(0, {str(Path(op.__file__).parents[1])!r})\n{_ONE_COMMAND}"

    @keeps_chat_limits
    def in_the_run(job):
        scope = _CronRunScope(job, job["id"], "run")
        scope.enter()
        try:
            return execute_code(cell, task_id=scope.task_id)
        finally:
            scope.exit()

    def in_the_chat():
        tokens = set_session_vars(platform=started_in, chat_id="home")
        try:
            return execute_code(cell, task_id="turn")
        finally:
            clear_session_vars(tokens)

    token = set_current_session_key("agent:main:chat:dm:home")
    try:
        if job_first:
            run, chat = in_the_run(job), in_the_chat()
        else:
            chat, run = in_the_chat(), in_the_run(job)
    finally:
        reset_current_session_key(token)
        shutdown_all_kernels()
    assert ("Refused" in chat, "Refused" in run) == (started_in == "canvas", made_in == "canvas"), (chat, run)
    assert ("may send" in chat, "may send" in run) == (started_in != "canvas", made_in != "canvas"), (chat, run)


def test_where_a_job_was_made_without_a_bound_turn():
    """A slash command such as ``/suggestions accept`` names the chat only in ``origin``; a running job passes its own chat on."""
    where = {"platform": "canvas", "chat_id": "home"}
    assert create_job(prompt="x", schedule="every 2h", origin=where)["made_in"] == "canvas"
    made = keeps_chat_limits(lambda job: create_job(prompt="x", schedule="every 2h"))({"made_in": "canvas"})
    assert made["made_in"] == "canvas"
    assert "made_in" not in create_job(prompt="x", schedule="every 2h")


def test_a_job_from_before_the_field_existed_is_not_limited():
    (get_hermes_home() / "config.yaml").write_text(json.dumps({"outbound_policy": {"read_only_from": ["canvas"]}}))
    old = {"id": "j", "prompt": "canvas", "origin": {"platform": "canvas", "chat_id": "home"}}
    assert keeps_chat_limits(lambda job: op.read_only_chat_refusal())(old) is None


def test_a_script_does_not_take_itself_for_the_chat(tmp_path):
    tokens = set_session_vars(platform="canvas", chat_id="home")
    try:
        env = _build_child_env(rpc_endpoint="unused", rpc_token="unused", tmpdir=str(tmp_path), child_python=sys.executable)
    finally:
        clear_session_vars(tokens)
    assert not any(name.startswith("HERMES_SESSION_") for name in env)


@pytest.mark.parametrize("handler, args", [(_cron_pause, ["job"]), (_cron_resume, ["job"]), (_cron_resume, ["job", "--run-now"]), (_cron_run, ["job"])])
def test_the_console_changes_no_cron_job_from_a_read_only_chat(handler, args):
    for chat, expected in (("canvas", "can't change cron jobs"), ("slack", "not found")):
        tokens = set_session_vars(platform=chat, chat_id="home")
        try:
            with patch("hermes_cli.config.load_config_readonly", return_value={"outbound_policy": {"read_only_from": ["canvas"]}}), \
                    pytest.raises(ConsoleCommandError, match=expected):
                handler(None, args)
        finally:
            clear_session_vars(tokens)
