"""The arguments of the restore drill, and what it refuses to touch (MVP-039, WS-05.17). No Docker, no stack.

The drill destroys a database. So it runs on a stack of the e2e harness only, whose data is synthetic.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from scripts.test import restore_drill as drill
from solace_testing import e2e

REPO = Path(__file__).resolve().parents[2]
FRAGMENT = str(REPO / "docker-compose.backup.yml")


@pytest.fixture
def run_dir(tmp_path):
    path = tmp_path / "run"
    path.mkdir()
    (path / e2e.RUN_MARKER).write_text("solace-e2e run dir\n", encoding="utf-8")
    (path / "e2e.env").write_text('ENVIRONMENT="production"\n', encoding="utf-8")
    return path


@pytest.fixture
def drills(monkeypatch):
    """The configurations that a drill was started with; nothing runs."""
    started = []

    class Never(drill.Drill):
        def run(self):
            started.append(self.config)
            self.checks.update(dict.fromkeys(self.checks, True))

    monkeypatch.setattr(drill, "Drill", Never)
    return started


def _argv(run_dir, **changed) -> list[str]:
    options = {"--project": "solace-e2e-zzut", "--env-file": str(run_dir / "e2e.env"), "--out": str(run_dir / "drill.json"),
               **{f"--{name.replace('_', '-')}": value for name, value in changed.items()}}
    files = changed.pop("compose_file", [str(REPO / "docker-compose.yml"), FRAGMENT])
    options.pop("--compose-file", None)
    return [*(word for name, value in options.items() if value is not None for word in (name, value)),
            *(word for path in files for word in ("--compose-file", path))]


def test_the_drill_uses_the_project_the_files_and_the_run_that_it_is_given(run_dir, drills):
    assert drill.main(_argv(run_dir)) == 0
    [config] = drills
    assert (config.project, config.profile, config.environment) == ("solace-e2e-zzut", "strict", "production")
    assert config.env_file == run_dir / "e2e.env" and config.compose_files == [str(REPO / "docker-compose.yml"), FRAGMENT]


@pytest.mark.parametrize("missing", ["project", "env_file", "out"])
def test_every_option_is_required(run_dir, drills, missing):
    assert drill.main(_argv(run_dir, **{missing: None})) == 2
    assert drill.main([*_argv(run_dir), "--unknown"]) == 2
    assert drills == []


def test_a_compose_file_is_required(run_dir, drills):
    assert drill.main(_argv(run_dir, compose_file=[])) == 2 and drills == []


def _foreign_run(run_dir):
    (run_dir / e2e.RUN_MARKER).unlink()


def _dev_run(run_dir):
    (run_dir / "e2e.env").write_text('ENVIRONMENT="development"\n', encoding="utf-8")


def _no_environment(run_dir):
    (run_dir / "e2e.env").write_text("", encoding="utf-8")


@pytest.mark.parametrize(("prepare", "changed", "reason"), [
    (_foreign_run, {}, "e2e run dir"),                                             # /etc/solace/production.env, say
    (_dev_run, {}, "strict"),
    (_no_environment, {}, "strict"),
    (None, {"project": "solace"}, "solace-e2e-"),                                 # the project of a real host
    (None, {"compose_file": [str(REPO / "docker-compose.yml")]}, "docker-compose.backup.yml"),
    (None, {"out": str(REPO / "restore-drill.json")}, "outside the repository"),
], ids=["foreign run", "dev", "no environment", "foreign project", "no fragment", "report in the repository"])
def test_it_refuses_whatever_is_not_a_strict_stack_of_the_harness(run_dir, drills, capsys, prepare, changed, reason):
    if prepare is not None:
        prepare(run_dir)
    assert drill.main(_argv(run_dir, **changed)) == 2
    assert drills == [] and reason in capsys.readouterr().err
    assert not (run_dir / "drill.json").exists() and not (REPO / "restore-drill.json").exists()


def test_it_refuses_another_file_than_the_one_of_the_run(run_dir, drills):
    """The harness reads e2e.env of the run directory, so another name would be ignored in silence."""
    (run_dir / "other.env").write_text('ENVIRONMENT="production"\n', encoding="utf-8")
    assert drill.main(_argv(run_dir, env_file=str(run_dir / "other.env"))) == 2 and drills == []
