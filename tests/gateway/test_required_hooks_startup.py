"""``plugins.required_hooks``: the gateway refuses to start without a safety hook its profile depends on."""

from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig
from gateway.run import GatewayRunner
from hermes_cli.plugins import VALID_HOOKS, PluginContext, PluginManager, PluginManifest
from hermes_cli.required_hooks import required_hooks_violation

# Every hook our plugins enforce something with. A name missing here after a Hermes upgrade is a lost check.
FORK_SAFETY_HOOKS = ("filter_builtin_memory", "authorize_outbound_send", "cron_job_preflight", "whatsapp_transport_event")


def _config(required):
    return {"plugins": {"required_hooks": required}}


@pytest.fixture
def manager(monkeypatch):
    manager = PluginManager()
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", lambda: manager)
    return manager


def _register(manager, hook, plugin="hindsight"):
    PluginContext(PluginManifest(name=plugin, key=plugin, source="user"), manager).register_hook(hook, lambda **_: None)


@pytest.mark.parametrize("hook", FORK_SAFETY_HOOKS)
def test_this_hermes_knows_every_fork_safety_hook(hook):
    assert hook in VALID_HOOKS


@pytest.mark.parametrize("config", [{}, {"plugins": None}, _config(None), _config({}), _config([])])
def test_unset_requires_nothing(manager, config):
    assert required_hooks_violation(config) is None


def test_registered_hook_satisfies_both_forms(manager):
    _register(manager, "filter_builtin_memory")
    assert required_hooks_violation(_config(["filter_builtin_memory"])) is None
    assert required_hooks_violation(_config({"filter_builtin_memory": "hindsight"})) is None
    assert required_hooks_violation(_config({"filter_builtin_memory": None})) is None


def test_unregistered_hook_is_refused(manager):
    assert "has no plugin" in required_hooks_violation(_config(["filter_builtin_memory"]))


def test_another_plugins_registration_does_not_count(manager):
    _register(manager, "filter_builtin_memory", plugin="other")
    assert "not registered by plugin 'hindsight'" in required_hooks_violation(
        _config({"filter_builtin_memory": "hindsight"}))


def test_hook_unknown_to_the_core_is_refused_even_when_a_plugin_registered_it(manager):
    """The upgrade trap: the registration succeeds with a log line, and the core never calls it."""
    _register(manager, "guard_this_core_never_calls")
    assert "unknown to this Hermes" in required_hooks_violation(_config(["guard_this_core_never_calls"]))


def test_memory_providers_hooks_are_there_before_the_first_session(manager, tmp_path, monkeypatch):
    """Discovery skips memory providers, so the check loads the configured one; a real provider directory."""
    home = tmp_path / "home"
    provider = home / "plugins" / "guardmem"
    provider.mkdir(parents=True)
    (provider / "plugin.yaml").write_text("name: guardmem\nversion: 1.0.0\n", encoding="utf-8")
    (provider / "__init__.py").write_text(
        "from agent.memory_provider import MemoryProvider\n"
        "def register(ctx):\n"
        "    from hermes_cli import plugins as api\n"
        "    manifest = api.PluginManifest(name='guardmem', key='guardmem')\n"
        "    api.PluginContext(manifest, api.get_plugin_manager()).register_hook(\n"
        "        'filter_builtin_memory', lambda **_: None)\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    config = {**_config({"filter_builtin_memory": "guardmem"}), "memory": {"provider": "guardmem"}}
    assert required_hooks_violation(config) is None
    assert "has no plugin" in required_hooks_violation(
        {**_config(["authorize_outbound_send"]), "memory": {"provider": "guardmem"}})


@pytest.mark.parametrize("required", ["filter_builtin_memory", 3, [""], {"filter_builtin_memory": 3}, {1: None}])
def test_malformed_setting_is_refused(manager, required):
    assert "must map hook names" in required_hooks_violation(_config(required))


def test_a_check_that_fails_is_a_refusal(monkeypatch):
    def _boom():
        raise RuntimeError("no manager")
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", _boom)
    assert "could not be checked" in required_hooks_violation(_config(["filter_builtin_memory"]))


def _runner(monkeypatch, violation):
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    exits = []
    runner._request_clean_exit = exits.append
    monkeypatch.setattr("hermes_cli.required_hooks.required_hooks_violation", lambda: violation)
    monkeypatch.setattr("gateway.run._write_runtime_status_quiet", lambda **kw: exits.append(SimpleNamespace(**kw)))
    return runner, exits


def test_gateway_start_is_refused_with_the_reason(monkeypatch):
    runner, exits = _runner(monkeypatch, "required hook 'x' has no plugin: its check would never run")
    assert runner._start_check_access_policy() is True
    assert exits[0].gateway_state == "startup_failed" and exits[1] == exits[0].exit_reason


def test_no_agent_is_built_without_the_hook_in_any_process(monkeypatch):
    """Managed workers, cron runs and the CLI load their own plugins and never pass the gateway's start-up."""
    from agent.agent_init import _load_tools
    monkeypatch.setattr("hermes_cli.required_hooks.required_hooks_violation", lambda: "required hook 'x' is missing")
    agent = SimpleNamespace(platform="cli", quiet_mode=True)
    with pytest.raises(RuntimeError, match="Refusing to run: required hook 'x' is missing"):
        _load_tools(agent, None, None)
    assert not hasattr(agent, "tools")


def test_a_second_profile_is_refused_by_its_own_config(tmp_path, monkeypatch):
    """The real per-profile load: the launch profile requires nothing, the second one a hook nobody registers."""
    import asyncio

    from gateway.run import MultiplexConfigError
    launch, second = tmp_path / "home", tmp_path / "home" / "profiles" / "second"
    second.mkdir(parents=True)
    (launch / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    runner._subscribe_plugin_rewire = lambda *a, **k: None
    runner._register_config_hooks = lambda *a, **k: None
    runner._snapshot_profile_busy_modes = lambda *a, **k: None
    (second / "config.yaml").write_text("{}\n", encoding="utf-8")
    assert asyncio.run(runner._load_secondary_profile_config("second", second)) is not None
    (second / "config.yaml").write_text(
        "plugins:\n  required_hooks:\n    authorize_outbound_send: slack-joined-history\n", encoding="utf-8")
    with pytest.raises(MultiplexConfigError, match="Profile 'second': required hook 'authorize_outbound_send'"):
        asyncio.run(runner._load_secondary_profile_config("second", second))


def test_gateway_starts_when_nothing_is_missing(monkeypatch):
    runner, exits = _runner(monkeypatch, None)
    assert runner._start_check_access_policy() is False
    assert exits == []
