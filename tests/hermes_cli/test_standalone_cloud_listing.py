"""A standalone profile's gateway does not list Hermes Cloud machines: that enters the default profile, and the process
then counts as a multi-profile host, which refuses the memory write of any turn already in flight."""

import pytest


@pytest.mark.parametrize("standalone, listed", [(True, []), (False, ["cloud-list-at-boot"])])
def test_only_a_host_gateway_lists_cloud_machines(tmp_path, monkeypatch, standalone, listed):
    from hermes_cli.cloud_agents import machines
    home = tmp_path / ".hermes" / "profiles" / "alex"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text(f"gateway:\n  standalone: {str(standalone).lower()}\n", encoding="utf-8")
    monkeypatch.setattr("hermes_constants.get_process_hermes_home", lambda: home)
    started = []

    class Thread:
        def __init__(self, name):
            self.name = name

        def start(self):
            started.append(self.name)

    monkeypatch.setattr(machines, "spawn_context_thread", lambda fn, name: Thread(name))
    machines.start_discovery("cloud-list-at-boot")
    assert started == listed
