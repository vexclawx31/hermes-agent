"""A release folder that keeps its ``.git`` and carries an ``updateMechanism: external`` stamp.

Somebody else replaces such a tree. The stamp names the code when git refuses the folder (it belongs to another
user), and Hermes neither syncs dependencies at launch nor offers an update of itself.
"""

import json

import pytest

from hermes_cli import source_check, steward, venv_sync, version_info

COMMIT = "a" * 40


@pytest.fixture
def release(tmp_path):
    root = tmp_path / "release"
    (root / ".git").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    return root


def _stamp(root, mechanism="external"):
    (root / "install-stamp.json").write_text(json.dumps({
        "schemaVersion": 1, "commit": COMMIT, "branch": None, "dirty": False, "source": "build",
        "baseVersion": "1.0.7", "displayVersion": "1.0.7", "updateMechanism": mechanism}), encoding="utf-8")


def _why_no_update(root):
    return source_check._unsupported_reason(
        steward.read_install_stamp(root), root, explicit_root=False, embedded=None)


def test_the_stamp_names_the_code_when_git_cannot(release, monkeypatch):
    _stamp(release)
    monkeypatch.setattr("pm.paths.repo_root", lambda: release)
    monkeypatch.setattr(version_info, "_run_git", lambda *a, **k: None)
    info = version_info._stamp_version_info()
    assert (info.commit, info.base_version) == (COMMIT, "1.0.7")


def test_no_update_is_offered(release):
    assert _why_no_update(release) is None  # without the stamp the checkout looks like ours to update
    _stamp(release)
    assert _why_no_update(release)["reason"] == "update-root-steward-owned-git-tree"


def test_launch_never_syncs_dependencies(release, monkeypatch):
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)

    def looked(*args, **kwargs):
        raise AssertionError("launch looked at the release's dependencies")

    monkeypatch.setattr("pm.venv_is_current", looked)
    _stamp(release, "self")
    with pytest.raises(AssertionError, match="looked at"):  # the guard below is reached for a self-managed tree
        venv_sync.prepare_launch(release, ["gateway", "run"])
    _stamp(release)
    assert venv_sync.prepare_launch(release, ["gateway", "run"]) is None
