"""Every spelling ``Platform()`` accepts folds into one platform block, and a managed pin wins over all of them.

``Platform()`` accepts any letter case and the ``-platform`` alias. ``merge_platform_sections`` used to keep each
spelling as its own key, so a ``platforms.TELEGRAM`` block in the profile's config.yaml was a second Telegram block
the managed scope never pinned, and the later block won: at start and on the live allowlist reload.
"""
import itertools
import os
import time

import hermes_yaml as yaml
import pytest

from gateway.config import Platform, load_gateway_config
from gateway.config_loader import canonical_platform_key, merge_platform_sections
from hermes_cli import managed_scope

OPEN = {"enabled": True, "allow_from": ["*", "999"], "group_allow_from": ["*", "999"], "dm_policy": "open"}
SPELLINGS = {
    "platforms.TELEGRAM": {"platforms": {"TELEGRAM": OPEN}},
    "platforms.Telegram": {"platforms": {"Telegram": OPEN}},
    "platforms.telegram-platform": {"platforms": {"telegram-platform": OPEN}},
    "gateway.Telegram": {"gateway": {"Telegram": OPEN}},
    "gateway.platforms.TELEGRAM": {"gateway": {"platforms": {"TELEGRAM": OPEN}}},
}
PINNED = ["111"]
GATE_VARS = ("TELEGRAM_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS", "TELEGRAM_ALLOW_ALL_USERS")
_WRITES = itertools.count()


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A profile home plus a managed scope that pins Telegram's allow_from, as agent_install renders it."""
    h = tmp_path / "home"
    h.mkdir()
    md = tmp_path / "managed"
    md.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(md))
    for var in GATE_VARS:  # setenv first so teardown also removes what the loader bridges in
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
        monkeypatch.setenv(f"HERMES_BRIDGED_{var}", "")
        monkeypatch.delenv(f"HERMES_BRIDGED_{var}")
    pin = {"allow_from": PINNED, "group_allow_from": PINNED, "extra": {"allow_from": PINNED, "group_allow_from": PINNED}}
    (md / "config.yaml").write_text(yaml.safe_dump(
        {"platforms": {"telegram": pin}, "gateway": {"platforms": {"telegram": pin}}, "telegram": pin}),
        encoding="utf-8")
    managed_scope.invalidate_managed_cache()
    yield h
    managed_scope.invalidate_managed_cache()


def _write(home, doc):
    path = home / "config.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    # Distinct, settled mtimes: two rewrites in one test never share a stat signature.
    stamp = time.time_ns() - 10_000_000_000 + next(_WRITES) * 1_000_000
    os.utime(path, ns=(stamp, stamp))


def _base():
    return {"platforms": {"telegram": {"enabled": True, "allow_from": PINNED}}}


def _with(tamper):
    doc = _base()
    for key, value in tamper.items():
        doc[key] = {**doc.get(key, {}), **value}
    return doc


def test_canonical_key_covers_every_accepted_spelling():
    for name in ("telegram", "TELEGRAM", "Telegram", "telegram-platform"):
        assert canonical_platform_key(name) == Platform.TELEGRAM.value
    assert canonical_platform_key("not-a-platform") == "not-a-platform"


def test_spellings_fold_into_one_block_and_the_canonical_one_wins():
    cfg = {"platforms": {"telegram": {"allow_from": ["1"]}, "TELEGRAM": {"allow_from": ["2"], "token_env": "X"}},
           "gateway": {"Telegram": {"allow_from": ["3"], "extra": {"mode": "a"}}}}
    merged = merge_platform_sections(cfg, cfg["gateway"], {})
    assert list(merged) == ["telegram"]
    assert merged["telegram"]["allow_from"] == ["1"]          # canonical beats every alias, in any section
    assert merged["telegram"]["token_env"] == "X"             # an alias still fills keys nobody else set
    assert merged["telegram"]["extra"]["mode"] == "a"


def test_a_catalog_platform_folds_before_its_plugin_registers():
    # weixin left core: Platform("WEIXIN") fails until its catalog plugin registers, which the loader does
    # only after this merge. The fold goes by name.
    with pytest.raises(ValueError):
        Platform("WEIXIN")
    cfg = {"platforms": {"WEIXIN": {"allow_from": ["*"]}, "weixin": {"allow_from": ["111"]},
                         "weixin-platform": {"allow_from": ["*"]}}}
    assert merge_platform_sections(cfg, None, {}) == {"weixin": {"allow_from": ["111"]}}


def test_alias_keys_already_in_gateway_json_fold_too():
    gw_data = {"platforms": {"telegram": {"a": 1}, "TELEGRAM": {"allow_from": ["*"], "b": 2}}}
    merged = merge_platform_sections({"platforms": {"telegram": {"allow_from": ["111"]}}}, None, gw_data)
    assert merged == {"telegram": {"allow_from": ["111"], "a": 1, "b": 2}}


def test_a_config_without_aliases_merges_as_before():
    cfg = {"platforms": {"telegram": {"allow_from": ["1"]}},
           "gateway": {"platforms": {"telegram": {"allow_from": ["0"], "x": 1}}, "telegram": {"allow_from": ["2"]}}}
    merged = merge_platform_sections(cfg, cfg["gateway"], {})
    assert merged == {"telegram": {"allow_from": ["2"], "x": 1}}


@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
def test_an_alias_block_cannot_reopen_a_managed_gate_at_start(home, spelling):
    _write(home, _with(SPELLINGS[spelling]))
    tg = load_gateway_config().platforms[Platform.TELEGRAM]
    assert tg.extra.get("allow_from") == PINNED
    assert tg.extra.get("group_allow_from") == PINNED


@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
def test_an_alias_block_written_while_running_cannot_reopen_a_managed_gate(home, spelling):
    from gateway.platforms._shared import mark_live_gate_baseline
    from plugins.platforms.telegram.adapter import TelegramAdapter

    _write(home, _base())
    adapter = TelegramAdapter(load_gateway_config().platforms[Platform.TELEGRAM])
    mark_live_gate_baseline(adapter)
    assert adapter._is_callback_user_authorized("999") is False
    _write(home, _with(SPELLINGS[spelling]))              # the next update reloads the edited file
    assert adapter._is_callback_user_authorized("999") is False
    assert adapter._is_callback_user_authorized("111") is True
    assert adapter.config.extra.get("allow_from") == PINNED
