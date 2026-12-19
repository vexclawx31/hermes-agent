"""``plugins.required_hooks``: safety hooks a profile's gateway must not run without (fork).

A plugin hook the core does not know registers with only a log warning and is never called, and a plugin that
fails to load registers nothing. Either way the check it stood for is silently gone while the agent looks
healthy. A profile that depends on such a check names it; its gateway refuses to start, and no agent is built in
any process, without it::

    plugins:
      required_hooks:
        filter_builtin_memory: hindsight-privacy   # this plugin must have registered it
        authorize_outbound_send:                   # any plugin may

A list of hook names is accepted too. This proves the hook exists and is registered; that the core calls it at
its real place, and obeys the answer, is what the tests of each hook prove.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _required(config: Any) -> Optional[dict[str, Optional[str]]]:
    """``{hook: plugin id or None}``, ``{}`` when unset, None when the setting is malformed."""
    plugins = config.get("plugins") if isinstance(config, dict) else None
    raw = plugins.get("required_hooks") if isinstance(plugins, dict) else None
    if raw is None:
        return {}
    if isinstance(raw, (list, tuple)):
        raw = dict.fromkeys(raw)
    if not isinstance(raw, dict):
        return None
    required: dict[str, Optional[str]] = {}
    for hook, plugin in raw.items():
        if not isinstance(hook, str) or not hook.strip() or not (plugin is None or isinstance(plugin, str)):
            return None
        required[hook.strip()] = (plugin or "").strip() or None
    return required


def hook_is_required(hook: str) -> bool:
    """Whether the active profile requires *hook*, for a check whose callback is missing right now (a reload
    empties the hooks before plugins register again): missing then means no, not "no plugin installed". Fails
    closed on an unreadable config or a malformed setting."""
    from hermes_cli.config import load_config_readonly
    from hermes_cli.config_read_errors import FailedConfigRead
    config = load_config_readonly()
    if isinstance(config, FailedConfigRead) and config.fallback == "defaults":
        return True
    required = _required(config)
    return required is None or hook in required


def _load_memory_provider(config: Any) -> None:
    """Load the profile's memory provider, as its first session would: plugin discovery leaves it out, so the
    hooks it registers at load would otherwise be missing at every start-up."""
    memory = config.get("memory") if isinstance(config, dict) else None
    name = memory.get("provider") if isinstance(memory, dict) else None
    if isinstance(name, str) and name.strip():
        from plugins.memory import load_memory_provider
        load_memory_provider(name.strip())


def required_hooks_violation(config: Optional[dict] = None) -> Optional[str]:
    """Why the active profile's gateway must not start, or None. Call after plugin discovery. Fails closed: an
    unreadable config, a malformed setting or an error while checking is a violation."""
    from hermes_cli.plugins import VALID_HOOKS, get_plugin_manager
    try:
        if config is None:
            from hermes_cli.config import load_config_readonly
            from hermes_cli.config_read_errors import FailedConfigRead
            config = load_config_readonly()
            # A live gateway keeps serving its last good settings after a bad edit; those still name the hooks.
            if isinstance(config, FailedConfigRead) and config.fallback == "defaults":
                return "plugins.required_hooks: config.yaml could not be read"
        required = _required(config)
        if required is None:
            return "plugins.required_hooks must map hook names to a plugin id (or nothing)"
        if not required:
            return None
        manager = get_plugin_manager()
        if any(hook in VALID_HOOKS and not manager.iter_hook_callbacks(hook) for hook in required):
            _load_memory_provider(config)
        for hook, plugin in required.items():
            if hook not in VALID_HOOKS:
                return f"required hook {hook!r} is unknown to this Hermes: its check would never run"
            owners = {manager._hook_owners.get((hook, id(cb))) for cb in manager.iter_hook_callbacks(hook)}
            if not owners:
                return f"required hook {hook!r} has no plugin: its check would never run"
            if plugin is not None and plugin not in owners:
                return f"required hook {hook!r} was not registered by plugin {plugin!r}"
    except Exception as exc:  # health: allow BLE001 -- a safety check that cannot be made is a refusal
        logger.exception("required hooks check failed")
        return f"plugins.required_hooks could not be checked ({type(exc).__name__})"
    return None
