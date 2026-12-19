"""One standalone agent on a new core must not upgrade the database of another agent that still runs an older core."""

import sqlite3

import pytest

from persistence.core.errors import PermanentStoreError
from persistence.sqlite._schema_ddl import SCHEMA_VERSION


def _agent(root, name, *, standalone=True, version=32):
    home = root / "profiles" / name if name != "default" else root
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(f"gateway:\n  standalone: {str(standalone).lower()}\n", encoding="utf-8")
    con = sqlite3.connect(home / "state.db")
    con.execute("CREATE TABLE schema_version (version INTEGER)")
    con.execute("INSERT INTO schema_version VALUES (?)", (version,))
    con.commit()
    con.close()
    return home


def _version(home):
    con = sqlite3.connect(home / "state.db")
    try:
        return con.execute("SELECT version FROM schema_version").fetchone()[0]
    finally:
        con.close()


@pytest.fixture
def host(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    homes = {name: _agent(root, name) for name in ("default", "dumx", "alex")}
    monkeypatch.setattr("hermes_cli.profiles._get_default_hermes_home", lambda: root)

    def run_as(name):
        monkeypatch.setattr("hermes_constants.get_process_hermes_home", lambda: homes[name])
        return homes
    return run_as


def _open(home):
    from hermes_state import SessionDB
    SessionDB(db_path=home / "state.db").close()


@pytest.mark.parametrize("me, other", [("dumx", "alex"), ("dumx", "default"), ("default", "alex")])
def test_another_agents_database_is_never_upgraded(host, me, other):
    homes = host(me)
    with pytest.raises(PermanentStoreError, match="belongs to another standalone agent"):
        _open(homes[other])
    assert _version(homes[other]) == 32


@pytest.mark.parametrize("config", ["gateway: [broken\n", "- just\n- a list\n", "gateway: yes please\n", None,
                                    "gateway:\n  standalone: maybe\n", "gateway:\n  standalone:\n",
                                    "gateway:\n  standalone: [false]\n"])
@pytest.mark.parametrize("broken", ["alex", "dumx"])
def test_an_unreadable_config_is_not_permission_to_upgrade(host, config, broken):
    """Broken on either side: the other agent's, or this process's own. ``None``: the file cannot be opened."""
    homes = host("dumx")
    for name in ("alex", "dumx"):
        (homes[name] / "config.yaml").write_text("gateway:\n  standalone: false\n", encoding="utf-8")
    path = homes[broken] / "config.yaml"
    path.write_text(config or "", encoding="utf-8")
    if config is None:
        path.chmod(0)
    try:
        with pytest.raises(PermanentStoreError, match="belongs to another standalone agent"):
            _open(homes["alex"])
    finally:
        path.chmod(0o600)
    assert _version(homes["alex"]) == 32
    path.write_text("gateway:\n  standalone: false\n", encoding="utf-8")  # repaired: confirmed, so allowed again
    _open(homes["alex"])
    assert _version(homes["alex"]) == SCHEMA_VERSION


def test_an_agent_upgrades_its_own_database_and_may_write_one_already_on_this_version(host):
    homes = host("dumx")
    _open(homes["dumx"])
    assert _version(homes["dumx"]) == SCHEMA_VERSION
    host("alex")
    _open(homes["alex"])
    host("dumx")
    _open(homes["alex"])


def test_profiles_the_host_serves_are_still_upgraded_by_it(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    host_home, served = _agent(root, "default"), _agent(root, "helper", standalone=False)
    monkeypatch.setattr("hermes_cli.profiles._get_default_hermes_home", lambda: root)
    monkeypatch.setattr("hermes_constants.get_process_hermes_home", lambda: host_home)
    _open(served)
    assert _version(served) == SCHEMA_VERSION


@pytest.mark.parametrize("me, marked", [("dumx", ["dumx"]), ("default", ["default"])])
def test_stopping_a_gateway_marks_helper_work_only_in_its_own_store(host, monkeypatch, me, marked):
    from agent.subagents import resumable
    from persistence_assembly import profile_scope
    homes = host(me)
    monkeypatch.setattr(resumable, "_profile_dbs", lambda: [profile_scope(home=h) for h in homes.values()])
    written = []
    monkeypatch.setattr(resumable, "_write", lambda db, fn: written.append(db.profile_dir) or 0)
    resumable.note_gateway_shutdown()
    assert [str(h) for h in written] == [str(homes[n]) for n in marked]
