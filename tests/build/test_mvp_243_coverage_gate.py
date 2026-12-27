"""MVP-243: services/ is measured and a threshold gates CI, with a floor for safety-critical code."""
from __future__ import annotations

import configparser
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
GATE = ROOT / "scripts" / "ci" / "coverage_gate.py"
RUNNER = ROOT / "scripts" / "ci" / "run_suites.py"


def _report(total: float, safety: float) -> dict:
    return {"totals": {"percent_covered": total},
            "files": {"services/safety_service/src/domain/crisis_detector.py": {"summary": {"percent_covered": safety, "num_statements": 100}},
                      "src/solace_common/enums.py": {"summary": {"percent_covered": 100.0, "num_statements": 10}}}}


def _file(statements: int, covered: int, branches: int, covered_branches: int) -> dict:
    return {"summary": {"num_statements": statements, "covered_lines": covered, "num_branches": branches,
                        "covered_branches": covered_branches,
                        "percent_covered": 100.0 * (covered + covered_branches) / (statements + branches)}}


def test_mvp_243_gate_checks_total_and_safety_floor() -> None:
    from scripts.ci.coverage_gate import check

    floors = {"services/safety_service/src": 80.0}
    assert check(_report(75.0, 90.0), 70.0, floors) == []
    assert check(_report(65.0, 90.0), 70.0, floors) == ["total 65.0 < 70.0"]
    assert check(_report(75.0, 50.0), 70.0, floors) == ["services/safety_service/src 50.0 < 80.0"]


def test_mvp_243_pytest_ini_no_longer_overrides_coverage_source() -> None:
    cfg = configparser.ConfigParser()
    cfg.read(ROOT / "pytest.ini", encoding="utf-8")
    assert "--cov" not in cfg["pytest"]["addopts"]


def test_mvp_243_thresholds_configured() -> None:
    tool = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]
    assert tool["coverage"]["run"]["source"] == ["src", "services"]
    assert tool["coverage"]["report"]["fail_under"] > 0
    # five services have no __init__.py: without this their never-imported files are not listed, so not counted
    assert tool["coverage"]["report"]["include_namespace_packages"] is True
    floors = tool["solace"]["coverage_floors"]
    # Measured 78.7: the rest of the 80 is code that nothing loads, which goes with WS-12.13 (Ruling of 2026-12-27).
    assert floors["services/safety_service/src"] >= 78
    for directory in ("services/safety_service/src/domain", "src/solace_clinical", "src/solace_events",
                      "src/solace_security", "services/orchestrator_service/src", "services/notification-service/src"):
        assert floors[directory] >= 90, directory


def test_mvp_243_a_directory_floor_is_weighted_by_lines_and_branches() -> None:
    from scripts.ci.coverage_gate import check

    report = {"totals": {"percent_covered": 90.0}, "files": {
        "services\\safety_service\\src\\big.py": _file(80, 40, 20, 0),  # a Windows report: 40 of 100
        "services/safety_service/src/small.py": _file(10, 10, 0, 0),  # 10 of 10
        "services/safety_service/src_old/other.py": _file(1000, 0, 0, 0)}}  # not under the floor's directory
    assert check(report, 70.0, {"services/safety_service/src": 80.0}) == ["services/safety_service/src 45.4 < 80.0"]


def test_mvp_243_a_value_just_below_a_floor_is_not_printed_as_the_floor() -> None:
    from scripts.ci.coverage_gate import check

    assert check(_report(69.96, 90.0), 70.0, {"src": 1.0}) == ["total 69.9 < 70.0"]


def test_mvp_243_gate_fails_closed() -> None:
    from scripts.ci.coverage_gate import check

    floors = {"services/safety_service/src": 80.0}
    assert check(_report(75.0, 90.0), 70.0, {"src/solace_gone": 80.0}) == ["src/solace_gone: no measured line in the report"]
    assert check(_report(75.0, 90.0), None, floors) == ["no fail_under is configured"]
    assert check(_report(75.0, 90.0), 70.0, {}) == ["no coverage floor is configured"]
    assert "total: not in the report" in check({"files": {}}, 70.0, floors)


def test_mvp_243_a_file_outside_the_measured_source_fails_the_gate() -> None:
    from scripts.ci.coverage_gate import check

    floors = {"services/safety_service/src": 80.0}
    for foreign in ("/tmp/copy/src/solace_clinical/screen.py", "C:\\copy\\src\\a.py", "../src/a.py", "scripts/ci/suites.py"):
        report = _report(75.0, 90.0)
        report["files"][foreign] = _file(10, 10, 0, 0)
        assert check(report, 70.0, floors) == [f"1 file outside src/ and services/ in the report, first {foreign}"]


def _gate(report: Path, pyproject: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(GATE), "--report", str(report), "--pyproject", str(pyproject)],
                          capture_output=True, text=True, timeout=60)


def test_mvp_243_gate_command_exits_1_on_a_shortfall_and_on_no_report(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[tool.coverage.report]\nfail_under = 70\n'
                         '[tool.solace.coverage_floors]\n"services/safety_service/src" = 80\n', encoding="utf-8")
    report = tmp_path / "coverage.json"
    report.write_text(json.dumps(_report(65.0, 50.0)), encoding="utf-8")
    bad = _gate(report, pyproject)
    assert bad.returncode == 1, bad.stdout + bad.stderr
    assert "total 65.0 < 70.0" in bad.stdout and "services/safety_service/src 50.0 < 80.0" in bad.stdout

    report.write_text(json.dumps(_report(75.0, 90.0)), encoding="utf-8")
    good = _gate(report, pyproject)
    assert good.returncode == 0, good.stdout + good.stderr

    for unreadable in (tmp_path / "absent.json", pyproject):  # no file, and not JSON
        gone = _gate(unreadable, pyproject)
        assert gone.returncode == 1 and "cannot read the report" in gone.stdout, gone.stdout + gone.stderr


def _suite(tmp_path: Path, name: str, body: str) -> Path:
    d = tmp_path / name
    d.mkdir()
    (d / f"test_cov_{name}.py").write_text(body, encoding="utf-8")
    return d


def _run(*args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("COV")}
    return subprocess.run([sys.executable, str(RUNNER), *args], capture_output=True, text=True, timeout=600, env=env)


def test_mvp_243_runner_combines_the_coverage_of_every_suite(tmp_path: Path) -> None:
    # each suite imports its own module, so the report holds both only if both data files were combined
    a = _suite(tmp_path, "a", "def test_a():\n    import solace_common.enums\n")
    b = _suite(tmp_path, "b", "def test_b():\n    import solace_common.exceptions\n")
    out = tmp_path / "out"
    out.mkdir()
    (out / ".coverage.7").write_text("left by another run, not a data file", encoding="utf-8")
    r = _run("--tier", "unit", "--path", str(a), "--path", str(b), "--coverage", str(out))
    # 0 although pyproject's fail_under is for the whole tier: no single suite may be held to it
    assert r.returncode == 0, r.stdout + r.stderr
    files = {k.replace("\\", "/"): v["summary"] for k, v in
             json.loads((out / "coverage.json").read_text(encoding="utf-8"))["files"].items()}
    assert files["src/solace_common/enums.py"]["covered_lines"] > 0
    assert files["src/solace_common/exceptions.py"]["covered_lines"] > 0
    # never imported, in a service directory with no __init__.py: listed with nothing covered
    main = files["services/user-service/src/main.py"]
    assert main["num_statements"] > 0 and main["covered_lines"] == 0
    assert not [k for k in files if "/tests/" in k or Path(k).is_absolute()]


def test_mvp_243_a_failing_suite_fails_the_coverage_run(tmp_path: Path) -> None:
    bad = _suite(tmp_path, "c", "def test_c():\n    assert False\n")
    r = _run("--tier", "unit", "--path", str(bad), "--coverage", str(tmp_path / "out"))
    assert r.returncode == 1, r.stdout + r.stderr
    assert (tmp_path / "out" / "coverage.json").is_file()


def _files(out: Path) -> dict:
    report = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
    return {k.replace("\\", "/"): v["summary"] for k, v in report["files"].items()}


def test_mvp_243_a_package_copied_by_a_test_is_not_measured(tmp_path: Path) -> None:
    """Two clinical tests run children on a copy of src/ that pytest has deleted by the time of the report."""
    suite = _suite(tmp_path, "d", f"""
import os, shutil, subprocess, sys

def _child(cwd, pythonpath, module):
    subprocess.run([sys.executable, "-c", f"import {{module}}"], cwd=cwd, check=True,
                   env={{**os.environ, "PYTHONPATH": str(pythonpath)}})

def test_d(tmp_path):
    shutil.copytree({str(ROOT / "src" / "solace_common")!r}, tmp_path / "src" / "solace_common")
    _child(tmp_path, tmp_path / "src", "solace_common.enums")
    _child(tmp_path, {str(ROOT / "src")!r}, "solace_common.exceptions")
    shutil.rmtree(tmp_path / "src")
""")
    out = tmp_path / "out"
    r = _run("--tier", "unit", "--path", str(suite), "--coverage", str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    files = _files(out)
    assert [k for k in files if not k.startswith(("src/", "services/"))] == []
    assert files["src/solace_common/exceptions.py"]["covered_lines"] > 0  # the child is measured, wherever it runs


def _data(path: Path, source: str) -> Path:
    from coverage import CoverageData

    data = CoverageData(str(path))
    data.add_arcs({str(ROOT / source): {(-1, 1), (1, -1)}})
    data.write()
    return path


def test_mvp_243_a_suite_that_is_not_there_fails_the_coverage_run(tmp_path: Path) -> None:
    suite = _suite(tmp_path, "f", "def test_f():\n    import solace_common.enums\n")
    paths = ("--tier", "unit", "--path", str(suite), "--path", str(tmp_path / "renamed"))
    r = _run(*paths, "--coverage", str(tmp_path / "out"))
    assert r.returncode == 1, r.stdout + r.stderr
    assert f"MISSING {tmp_path / 'renamed'}" in r.stdout
    assert _run(*paths).returncode == 0  # without --coverage only --strict-paths asks for it


def test_mvp_243_data_that_cannot_be_used_fails_the_combine(tmp_path: Path, capfd: pytest.CaptureFixture) -> None:
    from scripts.ci.run_suites import combine_coverage

    good = _data(tmp_path / ".coverage.0", "src/solace_common/enums.py")
    junk = tmp_path / ".coverage.1"
    junk.write_text("not a database", encoding="utf-8")
    assert combine_coverage([good, junk], tmp_path, dict(os.environ)) is False
    assert f"coverage data not used: {junk}" in capfd.readouterr().out
    # two suites with the same data are no failure: coverage uses one and removes both
    same = [_data(tmp_path / f".coverage.{n}", "src/solace_common/enums.py") for n in (2, 3)]
    assert combine_coverage(same, tmp_path, dict(os.environ)) is True


@pytest.mark.parametrize(("absent", "failing", "expected"), [
    (False, None, True), (True, None, False), (False, "combine", False), (False, "json", False)])
def test_mvp_243_combine_needs_every_data_file_and_both_commands(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, absent: bool, failing: str | None, expected: bool) -> None:
    from scripts.ci import run_suites

    def run(cmd: list[str], **_: object) -> subprocess.CompletedProcess:
        if cmd[3] == "combine":
            for used in cmd[4:]:
                Path(used).unlink()
        return subprocess.CompletedProcess(cmd, int(cmd[3] == failing))

    monkeypatch.setattr(run_suites.subprocess, "run", run)
    files = [tmp_path / ".coverage.0", tmp_path / ".coverage.1"]
    for f in files[:1] if absent else files:
        f.touch()
    assert run_suites.combine_coverage(files, tmp_path, {}) is expected


def test_mvp_243_the_slowest_tests_run_in_the_unit_tier_but_not_under_tracing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    from scripts.ci import run_suites

    calls: list[list[str]] = []

    def run(cmd: list[str], **_: object) -> subprocess.CompletedProcess:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(run_suites.subprocess, "run", run)
    assert run_suites.UNTRACED
    for one in run_suites.UNTRACED:
        path, _, test = one.partition("::")
        # a renamed one would come back into the traced run unseen
        assert (ROOT / path).is_file() and f"def {test}" in (ROOT / path).read_text(encoding="utf-8"), one
        suites = [p for p in run_suites.tier_paths("unit") if path.startswith(p + "/")]
        assert len(suites) == 1, one
        left_out = f"--deselect={one}" if test else f"--ignore={ROOT / path}"
        for args, expected in (([], False), (["--coverage", str(tmp_path / "out")], True)):
            calls.clear()
            run_suites.main(["--suite", suites[0], "--suite", "tests/scripts", *args])
            own, other = (cmd for cmd in calls if "pytest" in cmd)
            assert (left_out in own) is expected
            assert left_out not in other
            assert (f"NOT TRACED {one}\n" in capsys.readouterr().out) is expected


def test_mvp_243_a_test_that_is_left_out_of_the_tracing_is_not_collected() -> None:
    """The flags of the runner, in a real pytest process: a wrong path or id would only be ignored by pytest."""
    from scripts.ci import run_suites

    flags = [a for a in run_suites.coverage_args("tests/clinical") if not a.startswith("--cov")]
    r = subprocess.run([*run_suites.build_command("tests/clinical", "unit"), *flags, "--collect-only"],
                       capture_output=True, text=True, timeout=300, cwd=str(ROOT),
                       env=run_suites.child_env("unit", profile=None, require_realinfra=False))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    ids = {line.split("[")[0] for line in r.stdout.splitlines() if "::" in line}
    assert not [i for i in ids if i.startswith(run_suites.UNTRACED)]
    # the other tests of a file that loses one stay in the traced run
    assert {one.split("::")[0] for one in run_suites.UNTRACED if "::" in one} <= {i.split("::")[0] for i in ids}


def test_mvp_243_the_lexicon_is_compiled_before_any_traced_suite(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A full load takes about 13 times as long under tracing (32 s of processor time, 411 s), in every process."""
    from scripts.ci import run_suites

    calls: list[list[str]] = []

    def run(cmd: list[str], **_: object) -> subprocess.CompletedProcess:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(run_suites.subprocess, "run", run)
    run_suites.main(["--suite", "tests/scripts", "--coverage", str(tmp_path / "out")])
    assert "write_compiled_lexicon" in calls[0][-1] and "pytest" in calls[1]


def test_mvp_243_no_data_leaves_no_old_report_for_the_gate(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "coverage.json").write_text(json.dumps(_report(99.0, 99.0)), encoding="utf-8")
    r = _run("--tier", "unit", "--path", str(tmp_path / "absent"), "--coverage", str(out))
    assert r.returncode == 1, r.stdout + r.stderr
    assert not (out / "coverage.json").exists()


def test_mvp_243_coverage_is_wired_into_ci_local_make_and_ci() -> None:
    from scripts.ci import ci_local

    stages = dict(ci_local.STAGES)
    run, gate = stages["coverage"], stages["coverage-gate"]
    assert Path(run[1]).name == "run_suites.py" and run[run.index("--tier") + 1] == "unit"
    out = Path(run[run.index("--coverage") + 1])
    assert Path(gate[1]).name == "coverage_gate.py"
    assert Path(gate[gate.index("--report") + 1]) == out / "coverage.json"
    names = [name for name, _ in ci_local.STAGES]
    assert names.index("coverage-gate") == names.index("coverage") + 1

    target = re.search(r"^coverage:\n((?:\t.*\n)+)", (ROOT / "Makefile").read_text(encoding="utf-8"), re.M)
    assert target and "scripts/ci/run_suites.py --tier unit --coverage" in target[1]
    assert "scripts/ci/coverage_gate.py --report" in target[1]

    job = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]["coverage"]
    runs = "\n".join(step.get("run", "") for step in job["steps"])
    assert "run_suites.py --tier unit --coverage build/coverage" in runs
    assert "coverage_gate.py --report build/coverage/coverage.json" in runs
    assert "if" not in job and not job.get("continue-on-error")
    assert 0 < job["timeout-minutes"] <= 360  # GitHub's own limit would end the job without a word on the gate
    # the tests need the same throwaway secrets as in the unit job
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    secrets = [s["run"] for s in jobs["unit"]["steps"] if s.get("name") == "Generate throwaway test secrets"]
    assert secrets and secrets[0] in runs
