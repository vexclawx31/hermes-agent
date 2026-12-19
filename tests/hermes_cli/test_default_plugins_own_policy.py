"""The default-plugins pass walks every profile on the host. A process whose own profile forbids installs must not
install into the others: during a staged upgrade they still run an older core."""

import pytest


def _home(path, allow):
    path.mkdir(parents=True)
    (path / "config.yaml").write_text("" if allow is None else f"security:\n  allow_lazy_installs: {str(allow).lower()}\n",
                                      encoding="utf-8")
    return path


@pytest.mark.parametrize("own, other, policy", [
    (False, None, "denied"), (False, True, "denied"), (None, None, "allowed"), (True, False, "denied")])
def test_a_process_that_may_not_install_installs_for_nobody(tmp_path, monkeypatch, own, other, policy):
    from hermes_cli import default_plugins
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    mine, theirs = _home(tmp_path / "dumx", own), _home(tmp_path / "alex", other)
    monkeypatch.setattr("hermes_constants.get_process_hermes_home", lambda: mine)
    assert default_plugins.fetch_policy(theirs) == policy


def test_an_unreadable_own_config_installs_for_nobody_and_stays_owed(tmp_path, monkeypatch):
    from hermes_cli import default_plugins
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    mine, theirs = _home(tmp_path / "dumx", None), _home(tmp_path / "alex", True)
    (mine / "config.yaml").write_text("security: [broken\n", encoding="utf-8")
    monkeypatch.setattr("hermes_constants.get_process_hermes_home", lambda: mine)
    assert default_plugins.fetch_policy(theirs) == "unreadable"  # owed, so a repaired file is picked up
    (mine / "config.yaml").write_text("", encoding="utf-8")
    assert default_plugins.fetch_policy(theirs) == "allowed"


def test_the_boot_step_starts_no_installer_for_the_other_profiles(tmp_path, monkeypatch):
    from hermes_cli import default_plugins
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    mine, theirs = _home(tmp_path / "dumx", False), _home(tmp_path / "alex", None)
    monkeypatch.setattr("hermes_constants.get_process_hermes_home", lambda: mine)
    monkeypatch.setattr("pm.plugins_state.dependency_homes", lambda: [mine, theirs])
    monkeypatch.setattr(default_plugins, "spawn_install", lambda *a: pytest.fail("started an installer"))
    assert default_plugins.step_install_default_plugins() == {"ok": True, "skipped": "lazy-installs-disabled"}
