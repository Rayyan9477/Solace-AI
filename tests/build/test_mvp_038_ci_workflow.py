"""MVP-038/112/246: CI runs every suite from the same registry as make ci-local, and builds images from the repo root."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github" / "workflows" / "ci.yml"


def _wf() -> dict:
    return yaml.safe_load(CI.read_text(encoding="utf-8"))


def _runs(job: dict) -> str:
    return "\n".join(step.get("run", "") for step in job.get("steps", []))


def test_mvp_038_jobs_exist_and_tests_do_not_wait_for_lint() -> None:
    jobs = _wf()["jobs"]
    assert {"plan", "lint", "unit", "realinfra", "images", "e2e"} <= set(jobs)
    for name in ("unit", "realinfra", "images"):
        needs = jobs[name].get("needs", [])
        assert "lint" not in (needs if isinstance(needs, list) else [needs]), name


def test_mvp_038_unit_matrix_comes_from_the_suite_registry() -> None:
    jobs = _wf()["jobs"]
    assert "run_suites.py --list-json" in _runs(jobs["plan"])
    assert jobs["unit"]["strategy"]["matrix"]["suite"] == "${{ fromJSON(needs.plan.outputs.suites) }}"
    assert "run_suites.py --tier unit --suite" in _runs(jobs["unit"])
    assert "--tier realinfra --require-realinfra" in _runs(jobs["realinfra"])


def test_mvp_038_installs_only_from_the_hashed_dev_lock() -> None:
    text = CI.read_text(encoding="utf-8")
    assert 'pip install -e' not in text and '.[dev]' not in text
    for name, job in _wf()["jobs"].items():
        if name != "plan":
            assert "uv pip sync --system --require-hashes requirements-dev.lock" in _runs(job), name


def test_mvp_246_no_suite_or_file_is_ignored() -> None:
    assert "--ignore" not in CI.read_text(encoding="utf-8")


def test_mvp_112_images_build_from_repo_root_with_probe() -> None:
    jobs = _wf()["jobs"]
    assert "build_images.py --list-json" in _runs(jobs["plan"])
    assert jobs["images"]["strategy"]["matrix"]["image"] == "${{ fromJSON(needs.plan.outputs.images) }}"
    assert re.search(r"build_images\.py --image \"?\$\{\{ matrix\.image \}\}\"? --tag ci --probe", _runs(jobs["images"]))
    assert "./services/" not in CI.read_text(encoding="utf-8")


def test_e2e_job_requires_real_infrastructure() -> None:
    # WS-05.F1 (W0-close review CR-4): without the flag a runner whose Docker daemon is unreachable skips every
    # e2e test and the job goes green with nothing run; with it, a missing Docker fails the job.
    runs = [step["run"] for step in _wf()["jobs"]["e2e"].get("steps", []) if "run_suites.py" in step.get("run", "")]
    assert runs, "the e2e job must run the e2e tier through run_suites.py"
    for run in runs:
        assert "--tier e2e" in run and "--require-realinfra" in run, run


def test_ws13_f11_a_change_of_documents_only_runs_the_tests_that_read_them() -> None:
    """AUD-WS-01-3: ci.yml leaves such a change alone, but tests read the runbooks and the secret scan covers ``docs/``."""
    ignored = {path for trigger in ("push", "pull_request")
               for path in (_wf().get("on") or _wf()[True])[trigger].get("paths-ignore", [])} - {".vscode/**"}
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "docs.yml").read_text(encoding="utf-8"))
    triggers = workflow.get("on") or workflow[True]
    assert ignored == {"**.md", "docs/**"}
    for trigger in ("push", "pull_request"):
        assert (triggers[trigger]["branches"], set(triggers[trigger]["paths"])) == (["main"], ignored)
    (job,) = workflow["jobs"].values()
    assert "uv pip sync --system --require-hashes requirements-dev.lock" in _runs(job)
    # every unit suite, so that no list of files can go out of date; tests/build among them runs the secret scan
    assert "python scripts/ci/run_suites.py --tier unit" in [step.get("run") for step in job["steps"]]
    assert workflow["permissions"] == {"contents": "read"}


def test_mvp_038_lint_gate_and_e2e_trigger() -> None:
    jobs = _wf()["jobs"]
    assert "ruff check . --select E9,F63,F7,F82 --no-fix" in _runs(jobs["lint"])
    assert "workflow_dispatch" in jobs["e2e"]["if"]
    triggers = _wf().get("on", _wf().get(True))
    assert {"push", "pull_request", "workflow_dispatch"} <= set(triggers)
    assert "ci-test-secret" not in CI.read_text(encoding="utf-8")


# --- WS-09.F6 (HUNT-tests-6): a release is published only from a commit that CI has passed, and claims no more ------

CD = ROOT / ".github" / "workflows" / "cd.yml"


def _cd() -> dict:
    return yaml.safe_load(CD.read_text(encoding="utf-8"))["jobs"]


def test_ws09_f6_publish_and_the_summary_need_a_green_ci_run_of_the_commit() -> None:
    jobs = _cd()
    gate = jobs["ci-green"]
    assert gate["permissions"] == {"contents": "read", "actions": "read"}
    assert "ci-green" in jobs["publish"]["needs"] and "ci-green" in jobs["deployment-manifest"]["needs"]
    # A gate or a push that is left out, or whose failure is swallowed, would leave its job green.
    pushes = [step for step in jobs["publish"]["steps"] if "docker push" in step.get("run", "")]
    assert pushes
    for part in (gate, *gate["steps"], *pushes):
        assert "if" not in part, part
    for part in (gate, *gate["steps"], jobs["publish"], *jobs["publish"]["steps"]):
        assert "continue-on-error" not in part, part
    # A status function in the condition replaces the implicit success(): publish would run after a red gate.
    assert not re.search(r"\b(always|success|failure|cancelled)\s*\(", jobs["publish"].get("if", ""), re.IGNORECASE)


@pytest.mark.parametrize("gate", ["success", "failure", "cancelled", "skipped"])
@pytest.mark.parametrize("publish", ["success", "failure", "cancelled", "skipped"])
def test_ws09_f6_the_summary_runs_only_after_a_green_gate(gate, publish) -> None:
    # The condition has always(), so it must itself ask for the gate. An operator not known here makes eval fail.
    condition = _cd()["deployment-manifest"]["if"]
    results = {"ci-green": gate, "publish": publish}
    condition = re.sub(r"needs\.([\w-]+)\.result", lambda name: repr(results[name[1]]), condition)
    condition = condition.replace("always()", "True").replace("&&", " and ").replace("||", " or ")
    runs = eval(condition, {"__builtins__": {}})  # noqa: S307 - text of our own workflow file
    assert runs is (gate == "success" and publish in {"success", "skipped"})


@pytest.mark.parametrize("runs,passes", [
    ([], False),
    ([{"event": "pull_request"}], False),  # that run tested the merge with main, not this commit
    ([{"event": "push"}], True),
    ([{"event": "workflow_dispatch"}], True),
], ids=["none", "pull-request-only", "push", "dispatch"])
@pytest.mark.skipif(not (shutil.which("bash") and shutil.which("jq")), reason="needs bash and jq")
def test_ws09_f6_the_gate_step_fails_without_a_green_run(tmp_path, runs, passes) -> None:
    [step] = [s for s in _cd()["ci-green"]["steps"] if "run" in s]
    fake = tmp_path / "gh"  # answers `gh run list ... --jq F` with the given runs, and refuses any other question
    fake.write_text(
        "#!/usr/bin/env bash\n"
        'args=" $* "\n'
        'for need in " run list " " --repo o/r " " --workflow ci.yml " " --commit abc123 " " --status success "; do\n'
        '  [[ "$args" == *"$need"* ]] || exit 9\n'
        "done\n"
        'while [[ "$1" != --jq ]]; do shift; done\n'
        f"echo '{json.dumps(runs)}' | jq \"$2\"\n")
    fake.chmod(0o755)
    env = {"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "GITHUB_REPOSITORY": "o/r", "GITHUB_SHA": "abc123"}
    done = subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]], env=env, capture_output=True, text=True)  # noqa: S603, S607
    assert (done.returncode == 0) is passes, done.stdout + done.stderr
    assert passes or "No green CI run" in done.stdout


def test_ws09_f6_the_summary_claims_no_check_that_no_step_makes() -> None:
    text = CD.read_text(encoding="utf-8")
    assert "docker-compose.prod.yml" not in text and "Verified against" not in text


@pytest.mark.parametrize("publish", ["success", "skipped"])
@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_ws09_f6_the_summary_names_images_only_if_they_were_pushed(tmp_path, publish) -> None:
    script = _runs(_cd()["deployment-manifest"])
    script = re.sub(r"\$\{\{\s*needs\.publish\.result\s*\}\}", publish, script)
    script = re.sub(r"\$\{\{.*?\}\}", "x", script)
    out = tmp_path / "summary.md"
    env = {"PATH": os.environ["PATH"], "GITHUB_STEP_SUMMARY": str(out)}
    done = subprocess.run(["bash", "-eo", "pipefail", "-c", script], env=env, capture_output=True, text=True)  # noqa: S603, S607
    assert done.returncode == 0, done.stderr
    summary = out.read_text(encoding="utf-8")
    pushed = publish == "success"
    assert ("Images Built & Tagged" in summary) is pushed and ("GHCR" in summary) is pushed, summary
    assert ("not published by this run" in summary) is not pushed, summary
