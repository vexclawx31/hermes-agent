"""An agent's own browser on macOS: the own browser gets the home directory of the OS account Hermes runs as, so it
finds that account's login keychain even when Hermes itself runs with another ``HOME``. These cases set ``sys.platform``, so they run on the macOS lane only."""

from __future__ import annotations

import os
import sys

import pytest

pytestmark = pytest.mark.platforms("macos")


def test_the_own_browser_env_uses_this_accounts_home_on_macos_only(monkeypatch):
    from browser import session as browser_session
    monkeypatch.setattr(browser_session, "build_browser_env", lambda: {"HOME": "/agent/home", "USER": "agent",
                                                                       "KEEP": "1"})
    import pwd
    account = pwd.getpwuid(os.getuid())
    monkeypatch.setattr(sys, "platform", "darwin")
    env = browser_session.own_browser_env()
    assert env["HOME"] == account.pw_dir and env["USER"] == account.pw_name and env["LOGNAME"] == account.pw_name
    assert env["KEEP"] == "1"                                      # nothing else of the env changes
    monkeypatch.setattr(sys, "platform", "linux")
    assert browser_session.own_browser_env() == {"HOME": "/agent/home", "USER": "agent", "KEEP": "1"}


def test_the_account_is_this_process_own_uid_never_one_from_the_environment(monkeypatch):
    from browser import session as browser_session
    monkeypatch.setattr(browser_session, "build_browser_env", lambda: {"HOME": "/agent/home"})
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("HOME", "/somebody/else")
    monkeypatch.setenv("USER", "somebody")
    monkeypatch.setenv("SUDO_USER", "somebody")
    import pwd
    asked = []
    real = pwd.getpwuid

    def getpwuid(uid):
        asked.append(uid)
        return real(uid)

    monkeypatch.setattr(pwd, "getpwuid", getpwuid)
    env = browser_session.own_browser_env()
    assert asked == [os.getuid()] and env["HOME"] == real(os.getuid()).pw_dir


def test_an_account_without_a_usable_home_leaves_the_env_alone(monkeypatch):
    from browser import session as browser_session
    monkeypatch.setattr(browser_session, "build_browser_env", lambda: {"HOME": "/agent/home"})
    monkeypatch.setattr(sys, "platform", "darwin")
    import pwd

    class Account:
        pw_dir = "/nonexistent/home/of/nobody"
        pw_name = "nobody"

    monkeypatch.setattr(pwd, "getpwuid", lambda _uid: Account())
    assert browser_session.own_browser_env() == {"HOME": "/agent/home"}


def test_a_persistent_profile_opens_with_the_pinned_browser_and_that_env(monkeypatch, tmp_path):
    from browser import session as browser_session
    chrome = tmp_path / "Chrome"
    chrome.write_text("#!/bin/sh\n")
    chrome.chmod(0o755)
    monkeypatch.setattr(browser_session, "_bot_desktop_target", lambda: None)
    monkeypatch.setattr("browser.session_cloud.user_data_dir", lambda: str(tmp_path / "own"))
    monkeypatch.setattr(browser_session, "_configured_executable", lambda: str(chrome))
    monkeypatch.setattr(browser_session, "own_browser_env", lambda: {"HOME": "/account"})
    assert browser_session._launch_target("s1") == (f"profile:{tmp_path / 'own'}", {
        "user_data_dir": str(tmp_path / "own"), "ephemeral": False, "executable": str(chrome),
        "env": {"HOME": "/account"}}, True)
    chrome.unlink()
    with pytest.raises(RuntimeError, match="nothing else is started"):
        browser_session._launch_target("s1")
