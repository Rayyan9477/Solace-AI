"""MVP-043/044 (supporting WS-03.11): make ci-local and CI lint the staging CloudFormation template; no config-service image."""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.ci import ci_local, iac_lint
from scripts.ci.images import IMAGES

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "infrastructure" / "aws-staging" / "solace-staging.yaml"
RULES = ROOT / "infrastructure" / "aws-staging" / "guard" / "solace-staging.guard"


LINT = "python scripts/ci/iac_lint.py --require-guard"
needs_guard = pytest.mark.skipif(shutil.which("cfn-guard") is None, reason="cfn-guard not installed; the iac job of CI runs it")


class _Done:
    def __init__(self, returncode: int = 0, stdout: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout


def _tree(tmp_path: Path, *, template: str | None = "Resources: {}\n", rules: str | None = "rule r {\n    this exists\n}\n") -> Path:
    side = [(rel, "Resources:\n  Topic:\n    Type: AWS::SNS::Topic\n") for rel in iac_lint.TEMPLATES if rel != iac_lint.TEMPLATE]
    for rel, text in ((iac_lint.TEMPLATE, template), (iac_lint.GUARD_RULES, rules), *side):
        if text is not None:
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_text(text, encoding="utf-8")
    return tmp_path


def _fake_tools(monkeypatch, *, installed: bool = True, lint: int = 0, guard: int = 0, out: str = "x.guard/r  PASS\n") -> list[list[str]]:
    ran: list[list[str]] = []

    def _run(cmd, **kw):
        ran.append(cmd)
        return _Done(guard, out) if cmd[0] == "cfn-guard" else _Done(lint)

    monkeypatch.setattr(iac_lint.shutil, "which", lambda name: f"/bin/{name}" if installed else None)
    monkeypatch.setattr(iac_lint.subprocess, "run", _run)
    return ran


def test_iac_lint_runs_cfn_lint_on_every_template_then_cfn_guard_on_the_staging_one() -> None:
    lint, guard = iac_lint.commands(ROOT, python="py")
    # the pinned cfn-lint has no ``python -m cfnlint``: its console entry point is called through the interpreter
    assert lint[:2] == ["py", "-c"] and "cfnlint.runner" in lint[2] and lint[3:] == [str(ROOT / name) for name in iac_lint.TEMPLATES]
    # a template that nobody lints fails only at the owner's first run
    found = {p for p in TEMPLATE.parent.glob("*.yaml") if "AWSTemplateFormatVersion" in p.read_text(encoding="utf-8")}
    assert found == {ROOT / name for name in iac_lint.TEMPLATES}
    assert guard == ["cfn-guard", "validate", "-d", str(TEMPLATE), "-r", str(RULES)]


@pytest.mark.parametrize("template,expected", [
    ("Resources:\n  Topic:\n    Type: AWS::SNS::Topic\n", 0),
    ("Resources:\n  Topic:\n    Type: AWS::SNS::Topic\n    Properties:\n      NoSuchProperty: 1\n", 1),
])
def test_the_cfn_lint_command_really_judges_the_template(tmp_path, monkeypatch, template, expected) -> None:
    monkeypatch.setattr(iac_lint.shutil, "which", lambda name: None)
    assert iac_lint.run(_tree(tmp_path, template=template), python=sys.executable, require_guard=False) == expected


def test_missing_cfn_guard_fails_only_when_required(monkeypatch, capsys) -> None:
    ran = _fake_tools(monkeypatch, installed=False)
    assert iac_lint.run(ROOT, python=sys.executable, require_guard=False) == 0
    assert "SKIP cfn-guard (not installed)" in capsys.readouterr().out
    assert iac_lint.run(ROOT, python=sys.executable, require_guard=True) == 1
    assert "FAIL cfn-guard not installed" in capsys.readouterr().out
    assert len(ran) == 2 and all(cmd[0] != "cfn-guard" for cmd in ran)


def test_missing_rules_file_fails_only_when_guard_is_required(tmp_path, monkeypatch, capsys) -> None:
    ran = _fake_tools(monkeypatch)
    root = _tree(tmp_path, rules=None)
    assert iac_lint.run(root, python="py", require_guard=False) == 0
    assert "SKIP cfn-guard" in capsys.readouterr().out
    assert iac_lint.run(root, python="py", require_guard=True) == 1
    assert "FAIL" in capsys.readouterr().out
    assert all(cmd[0] != "cfn-guard" for cmd in ran)


@pytest.mark.parametrize("rules", ["", "# rule r { this exists }\n", "let volumes = Resources.*\n"])
def test_a_rules_file_without_a_rule_fails(tmp_path, monkeypatch, capsys, rules) -> None:
    ran = _fake_tools(monkeypatch)  # cfn-guard itself exits 0 on such a file, so it would read PASS
    assert iac_lint.run(_tree(tmp_path, rules=rules), python="py", require_guard=False) == 1
    assert "FAIL cfn-guard rules hold no rule" in capsys.readouterr().out
    assert all(cmd[0] != "cfn-guard" for cmd in ran)


@pytest.mark.parametrize("require", [False, True])
@pytest.mark.parametrize("out,ok", [
    ("x.guard/a  PASS\nx.guard/no_other_ingress_rule_opens_a_port  SKIP\n", True),
    ("x.guard/a  PASS\nx.guard/every_ebs_volume_is_encrypted  SKIP\n", False),
    ("x.guard/every_ebs_volume_is_encrypted  SKIP\n", False),
    ("x.guard/no_other_ingress_rule_opens_a_port  SKIP\n", False),
    ("", False),
    ("a table of another cfn-guard\n", False)])
def test_a_guard_run_that_leaves_a_rule_out_fails(monkeypatch, capsys, out, ok, require) -> None:
    _fake_tools(monkeypatch, out=out)  # cfn-guard exits 0 on every one of them
    assert (iac_lint.run(ROOT, python="py", require_guard=require) == 0) is ok
    said = capsys.readouterr().out
    assert out in said and ("PASS cfn-guard" in said) is ok and ("FAIL cfn-guard" in said) is not ok


def _real_run(tmp_path, capfd, template: str, rules: str) -> tuple[int, str]:
    root = _tree(tmp_path, template=template, rules=rules)
    rc = iac_lint.run(root, python=sys.executable, require_guard=True)
    return rc, capfd.readouterr().out


@needs_guard
@pytest.mark.parametrize("old,new", [
    ("[ Type == 'AWS::EC2::Volume' ]", "[ Typ == 'AWS::EC2::Volume' ]"),
    ("when %volumes !empty", "when %volumes empty"),
    ("[ Type ==", "[ Typ =="),                                          # every filter: no rule runs at all
])
def test_the_real_cfn_guard_run_fails_when_a_rule_matches_nothing(tmp_path, capfd, old, new) -> None:
    good, rules = TEMPLATE.read_text(encoding="utf-8"), RULES.read_text(encoding="utf-8")
    rc, out = _real_run(tmp_path, capfd, good, rules)
    assert rc == 0 and "PASS cfn-guard" in out, out
    assert old in rules
    rc, out = _real_run(tmp_path, capfd, good, rules.replace(old, new))
    assert rc == 1 and "every_ebs_volume_is_encrypted" in out.split("FAIL cfn-guard", 1)[1], out


# the clauses that no case of tests/deploy/test_mvp_043_cfn_template.py would miss if they were dropped
@needs_guard
@pytest.mark.parametrize("old,new,nth", [
    (r"BlockDeviceMappings:\n(?: {8}.*\n)+", "BlockDeviceMappings: []\n", 0),
    (r"FromPort: 80\n( +)ToPort: 80\n", r"FromPort: 22\n\1ToPort: 22\n", 0),
    *((f"{key}: true", f"{key}: false", nth)                                        # both buckets
      for key in ("BlockPublicAcls", "IgnorePublicAcls", "RestrictPublicBuckets") for nth in (0, 1)),
])
def test_the_real_cfn_guard_run_refuses_these_faults_too(tmp_path, capfd, old, new, nth) -> None:
    good = TEMPLATE.read_text(encoding="utf-8")
    hit = list(re.finditer(old, good))[nth]
    rc, out = _real_run(tmp_path, capfd, good[:hit.start()] + hit.expand(new) + good[hit.end():], RULES.read_text(encoding="utf-8"))
    assert rc == 1 and "FAIL cfn-guard (exit 19)" in out, out


@pytest.mark.parametrize("require", [False, True])
def test_missing_template_fails(tmp_path, monkeypatch, capsys, require) -> None:
    ran = _fake_tools(monkeypatch)
    assert iac_lint.run(_tree(tmp_path, template=None), python="py", require_guard=require) == 1
    assert "FAIL" in capsys.readouterr().out and ran == []


@pytest.mark.parametrize("name", iac_lint.TEMPLATES)
def test_no_template_can_be_missing_or_wrong_without_a_failure(tmp_path, monkeypatch, capsys, name) -> None:
    monkeypatch.setattr(iac_lint.shutil, "which", lambda _: None)
    good = "Resources:\n  Topic:\n    Type: AWS::SNS::Topic\n"
    root = _tree(tmp_path, template=good)
    assert iac_lint.run(root, python=sys.executable, require_guard=False) == 0
    (root / name).write_text(good + "    Properties:\n      NoSuchProperty: 1\n", encoding="utf-8")
    assert iac_lint.run(root, python=sys.executable, require_guard=False) == 1
    (root / name).unlink()
    assert iac_lint.run(root, python=sys.executable, require_guard=False) == 1
    assert f"FAIL template not found: {name}" in capsys.readouterr().out


@pytest.mark.parametrize("lint,guard,ok", [(0, 0, True), (2, 0, False), (0, 19, False), (4, 19, False), (0, -9, False)])
def test_either_tool_failing_fails_the_run(monkeypatch, lint, guard, ok) -> None:
    ran = _fake_tools(monkeypatch, lint=lint, guard=guard)
    assert (iac_lint.run(ROOT, python="py", require_guard=True) == 0) is ok
    assert len(ran) == 2  # both report, so one run shows every finding


def test_a_tool_that_cannot_start_fails(monkeypatch) -> None:
    def _boom(cmd, **kw):
        raise OSError("exec format error")

    monkeypatch.setattr(iac_lint.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(iac_lint.subprocess, "run", _boom)
    assert iac_lint.run(ROOT, python="py", require_guard=False) == 1


def test_the_cli_passes_its_flags_on(monkeypatch) -> None:
    seen: list[tuple] = []
    monkeypatch.setattr(iac_lint, "run", lambda root, **kw: seen.append((root, kw)) or 7)
    assert iac_lint.main(["--require-guard", "--python", "py"]) == 7
    assert iac_lint.main([]) == 7
    assert seen == [(ROOT, {"python": "py", "require_guard": True}),
                    (ROOT, {"python": sys.executable, "require_guard": False})]


def test_iac_lint_is_wired_into_make_and_ci_local() -> None:
    target = re.search(r"^iac-lint:\n((?:\t.*\n)+)", (ROOT / "Makefile").read_text(encoding="utf-8"), re.M)
    assert target and target[1] == "\t$(PYTHON) scripts/ci/iac_lint.py\n"
    names = [name for name, _ in ci_local.STAGES]
    assert names.index("iac-lint") == names.index("lint") + 1
    cmd = dict(ci_local.STAGES)["iac-lint"]
    assert cmd[0] == sys.executable and Path(cmd[1]) == ROOT / "scripts" / "ci" / "iac_lint.py" and cmd[2:] == []


def _workflow() -> dict:
    return yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))


def _planted_faults_step() -> dict:
    (step,) = (s for s in _workflow()["jobs"]["iac"]["steps"] if "pytest" in s.get("run", ""))
    return step


def test_ci_iac_job_requires_a_pinned_cfn_guard() -> None:
    workflow = _workflow()
    job = workflow["jobs"]["iac"]
    # no needs, if, continue-on-error, defaults, container or shell: nothing here can make a step stop gating
    assert "defaults" not in workflow and set(job) == {"name", "runs-on", "steps"}
    assert all(set(s) <= {"name", "uses", "with", "run", "env"} for s in job["steps"])
    runs = [str(s["run"]) for s in job["steps"] if "run" in s]
    text = "\n".join(runs)
    assert "||" not in text and "set +" not in text
    deps, install, lint, planted = (r.strip().splitlines() for r in runs)
    assert deps[-1] == "uv pip sync --system --require-hashes requirements-dev.lock"
    # the crate's archive is checked against its recorded checksum before any of its code runs
    version = re.search(r"cfn-guard-(3\.\d+\.\d+)\.crate", text)[1]
    checksum = re.search(r"\b[0-9a-f]{64}\b", install[2])[0]
    assert install == [
        'cd "${RUNNER_TEMP}"',
        f"curl --proto '=https' --tlsv1.2 -fsSLO https://static.crates.io/crates/cfn-guard/cfn-guard-{version}.crate",
        f'echo "{checksum}  cfn-guard-{version}.crate" | sha256sum -c -',
        f"tar -xzf cfn-guard-{version}.crate",
        f"cargo install --locked --path cfn-guard-{version}"]
    assert lint == [LINT]
    # the planted faults run with the tool that was just installed, and a skipped case fails the step
    assert planted == [
        "python -m pytest tests/deploy/test_mvp_043_cfn_template.py tests/build/test_mvp_043_iac_lint_stage.py"
        ' -k cfn_guard -o addopts= -q --junitxml="${RUNNER_TEMP}/cfn-guard-cases.xml"',
        """grep -q 'skipped="0"' "${RUNNER_TEMP}/cfn-guard-cases.xml\""""]
    assert _planted_faults_step()["env"] == {"PYTHONPATH": "${{ github.workspace }}:${{ github.workspace }}/src"}


@pytest.mark.parametrize("with_guard", [False, pytest.param(True, marks=needs_guard)])
def test_the_planted_fault_step_passes_only_when_no_case_skips(tmp_path, with_guard) -> None:
    step, tools = _planted_faults_step(), tmp_path / "bin"
    tools.mkdir()
    (tools / "python").write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n', encoding="utf-8")
    (tools / "python").chmod(0o755)
    if with_guard:
        (tools / "cfn-guard").symlink_to(shutil.which("cfn-guard"))
    path = os.pathsep.join([str(tools), "/usr/bin", "/bin"])
    assert with_guard or shutil.which("cfn-guard", path=path) is None
    env = {**os.environ, "PATH": path, "RUNNER_TEMP": str(tmp_path), "ENVIRONMENT": "test",
           "PYTHONPATH": step["env"]["PYTHONPATH"].replace("${{ github.workspace }}", str(ROOT))}
    done = subprocess.run(["bash", "-e", "-c", step["run"]], cwd=ROOT, env=env,  # noqa: S603, S607
                          capture_output=True, text=True, timeout=300)
    assert " failed" not in done.stdout and " error" not in done.stdout and " passed" in done.stdout, done.stdout
    assert ("skipped" in done.stdout) is not with_guard and (done.returncode == 0) is with_guard, done.stdout + done.stderr


def test_d19_image_matrix_excludes_config_service() -> None:
    assert "config-service" not in {i.name for i in IMAGES}
    assert "config_service" not in (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
