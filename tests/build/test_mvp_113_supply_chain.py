"""MVP-113/355: CI gates on dependency and image vulnerabilities, emits SBOMs and pins every image."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]
TODAY = date(2026, 10, 20)


@pytest.fixture(autouse=True)
def _packages_of_today(monkeypatch):
    """The gate wants fresh Alpine packages (WS-01.F6). No unit test may turn red because the days pass."""
    from scripts.ci import supply_chain as sc

    monkeypatch.setattr(sc, "packages_date", date.today)


def test_mvp_113_gate_fails_unaccepted_and_expired_findings() -> None:
    from scripts.ci.supply_chain import Acceptance, Finding, gate

    findings = [Finding("GHSA-aaaa", "pyjwt", "HIGH"),
                Finding("CVE-2026-1", "solace/user-service", "CRITICAL", package="debian:libc6"),
                Finding("CVE-2026-2", "solace/user-service", "MEDIUM")]
    accepted = [Acceptance("CVE-2026-1", "solace/user-service", "no fix upstream", "ops", date(2026, 11, 1),
                           "CRITICAL", ("debian:libc6",))]
    assert gate(findings, accepted, today=date(2026, 10, 20)) == ["GHSA-aaaa pyjwt HIGH"]
    assert "CVE-2026-1 solace/user-service CRITICAL (debian:libc6)" in gate(findings, accepted, today=date(2026, 11, 2))


def test_mvp_113_acceptances_expire_within_90_days() -> None:
    from scripts.ci.supply_chain import load_acceptances

    for a in load_acceptances(ROOT / "scripts/ci/accepted_vulns.yaml"):
        assert (a.expires - date.today()).days <= 90 and a.owner and a.reason


def test_mvp_113_dependabot_covers_pip_docker_and_actions() -> None:
    cfg = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text(encoding="utf-8"))
    assert {u["package-ecosystem"] for u in cfg["updates"]} >= {"pip", "docker", "github-actions"}


def test_mvp_113_dependabot_watches_every_dockerfile() -> None:
    cfg = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text(encoding="utf-8"))
    watched = {d.strip("/") for u in cfg["updates"] if u["package-ecosystem"] == "docker"
               for d in u.get("directories", [u.get("directory")])}
    # not the images of the program's own cloud tooling under docs/
    tracked = subprocess.run(["git", "ls-files", "*Dockerfile", ":!docs"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.split()
    assert tracked
    assert sorted({Path(p).parent.as_posix() for p in tracked} - watched) == []


# --- the .in files and the locks agree ----------------------------------------------------------------------
# Dependabot edits only the .in files. CI, the audit and the images read the locks, so without this check a merged
# "bump x" pull request would change nothing that is installed.

INPUTS = {"requirements.in": "requirements.lock", "requirements-dev.in": "requirements-dev.lock"}


def _direct_requirements(path: Path) -> list[Requirement]:
    """Every requirement of an .in file and of the files it includes. A line it cannot read is an error."""
    found = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = re.sub(r"(^|\s)#.*", "", raw).strip()
        if include := re.fullmatch(r"-r\s+(\S+)", line):
            found += _direct_requirements(path.parent / include[1])
        elif line:
            found.append(Requirement(line))
    return found


def _lock_drift(root: Path) -> list[str]:
    """The requirements that the pin in the lock does not satisfy, or that the lock does not have."""
    drift = []
    for source, lock in INPUTS.items():
        pins: dict[str, list[str]] = {}
        for name, version in re.findall(r"^([A-Za-z0-9][\w.-]*)(?:\[[^\]]*\])?==([^\s;\\]+)",
                                        (root / lock).read_text(encoding="utf-8"), re.M):
            pins.setdefault(canonicalize_name(name), []).append(version)
        for req in _direct_requirements(root / source):
            locked = pins.get(canonicalize_name(req.name), [])
            if not locked or not all(req.specifier.contains(v, prereleases=True) for v in locked):
                drift.append(f"{source}: {req}, but {lock} has {', '.join(locked) or 'no pin'}")
    return drift


def test_mvp_355_the_locks_satisfy_every_direct_requirement() -> None:
    assert _lock_drift(ROOT) == [], "recompile BOTH locks with the command in their headers"


@pytest.mark.parametrize(("source", "old", "new", "locks"), [
    ("requirements.in", r"^cryptography==\S+", "cryptography==999.0.1", ["requirements.lock", "requirements-dev.lock"]),
    ("requirements.in", r"^aiokafka~=\S+", "aiokafka~=999.0", ["requirements.lock", "requirements-dev.lock"]),
    ("requirements.in", r"^uvicorn\[standard\]==\S+", "uvicorn[standard]==999.0",
     ["requirements.lock", "requirements-dev.lock"]),
    ("requirements-dev.in", r"^ruff==\S+", "ruff==999.0", ["requirements-dev.lock"]),
    ("services/user-service/requirements.txt", r"^argon2-cffi\b", "not-in-any-lock",
     ["requirements.lock", "requirements-dev.lock"]),
])
def test_mvp_355_a_bump_of_an_input_file_alone_is_found(
        tmp_path: Path, source: str, old: str, new: str, locks: list[str]) -> None:
    for path in (*INPUTS, *INPUTS.values(), *(p.relative_to(ROOT) for p in ROOT.glob("services/*/requirements.txt"))):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / path, tmp_path / path)
    text, count = re.subn(old, new, (ROOT / source).read_text(encoding="utf-8"), flags=re.M)
    assert count == 1
    (tmp_path / source).write_text(text, encoding="utf-8")
    drift = [line for line in _lock_drift(tmp_path) if new in line]
    assert len(drift) == len(locks)
    for line, lock in zip(drift, locks, strict=True):
        assert f"but {lock} has" in line


def test_mvp_113_ci_runs_the_supply_chain_gate() -> None:
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    runs = "\n".join(s.get("run", "") for s in jobs["supply-chain"]["steps"])
    for sub in ("supply_chain.py audit", "supply_chain.py scan", "supply_chain.py sbom", "supply_chain.py gate"):
        assert sub in runs


def test_mvp_113_ci_job_builds_its_own_images_and_never_narrows_the_gate() -> None:
    job = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]["supply-chain"]
    assert job["needs"] == ["images"]
    assert "continue-on-error" not in job and not any("continue-on-error" in s for s in job["steps"])
    runs = "\n".join(s.get("run", "") for s in job["steps"])
    assert runs.index("build_images.py --all --tag ci") < runs.index("supply_chain.py scan --tag ci")
    assert runs.index("supply_chain.py gate") > runs.index("supply_chain.py scan")
    assert "--locks-only" not in runs


def test_mvp_113_local_entrypoints_run_the_gate() -> None:
    from scripts.ci import ci_local

    cmd = dict(ci_local.STAGES)["supply-chain"]
    assert Path(cmd[1]).name == "supply_chain.py" and cmd[2:] == ["all", "--tag", "ci"]
    names = [n for n, _ in ci_local.STAGES]
    assert names.index("supply-chain") > names.index("images")
    target = re.search(r"^supply-chain:\n((?:\t.*\n)+)", (ROOT / "Makefile").read_text(encoding="utf-8"), re.M)
    assert target and "scripts/ci/build_images.py --all" in target[1] and "scripts/ci/supply_chain.py all" in target[1]


class _ComposeLoader(yaml.SafeLoader):
    """safe_load that also reads compose's merge tags (!override, !reset) of docker-compose.prod.yml."""


def _untagged(loader: yaml.SafeLoader, _suffix: str, node: yaml.Node) -> object:
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node)
    return loader.construct_scalar(node)


_ComposeLoader.add_multi_constructor("!", _untagged)


def test_mvp_355_compose_images_are_digest_pinned_and_app_images_tagged() -> None:
    for name in ("docker-compose.yml", "docker-compose.prod.yml"):
        services = yaml.load((ROOT / name).read_text(encoding="utf-8"), Loader=_ComposeLoader).get("services", {})
        for svc, spec in services.items():
            image = spec.get("image")
            if "build" in spec:
                assert image and re.match(r"^solace/[a-z-]+:\$\{SOLACE_IMAGE_TAG", image), f"{name}:{svc}"
            elif image:
                assert "@sha256:" in image, f"{name}:{svc} {image}"


# --- the gate's pure functions ------------------------------------------------------------------------------


def _accept(vid: str, target: str, days: int = 30, severity: str = "", packages: tuple[str, ...] = ()):
    from scripts.ci.supply_chain import Acceptance

    return Acceptance(vid, target, "reason", "owner", TODAY + timedelta(days=days), severity, packages)


def test_mvp_113_gate_matches_by_alias_and_canonical_package_name() -> None:
    from scripts.ci.supply_chain import Finding, gate

    finding = Finding("PYSEC-1", "Python_Jose", "UNKNOWN", ("CVE-9",))
    assert gate([finding], [_accept("CVE-9", "python-jose")], TODAY) == []
    assert gate([finding], [_accept("CVE-9", "pyjwt")], TODAY) == ["PYSEC-1 Python_Jose UNKNOWN"]


def test_mvp_113_gate_wildcard_accepts_images_only() -> None:
    from scripts.ci.supply_chain import Finding, gate

    accepted = [_accept("CVE-1", "solace/*", severity=s, packages=("debian:libc6",)) for s in ("HIGH", "CRITICAL")]
    images = [Finding("CVE-1", "solace/user-service", "HIGH", package="debian:libc6"),
              Finding("CVE-1", "solace/migrate", "CRITICAL", package="debian:libc6")]
    assert gate(images, accepted, TODAY) == []
    assert gate([Finding("CVE-1", "openssl", "UNKNOWN")], accepted, TODAY) == ["CVE-1 openssl UNKNOWN"]
    one = [_accept("CVE-1", "solace/user-service", severity=s, packages=("debian:libc6",)) for s in ("HIGH", "CRITICAL")]
    assert gate(images, one, TODAY) == ["CVE-1 solace/migrate CRITICAL (debian:libc6)"]


def test_mvp_113_gate_rejects_an_entry_more_than_90_days_ahead() -> None:
    from scripts.ci.supply_chain import gate

    assert gate([], [_accept("CVE-1", "pyjwt", 90)], TODAY) == []
    problems = gate([], [_accept("CVE-1", "pyjwt", 91)], TODAY)
    assert len(problems) == 1 and "CVE-1 pyjwt" in problems[0] and "90" in problems[0]


def test_mvp_113_an_entry_is_dead_on_its_expiry_day() -> None:
    from scripts.ci.supply_chain import Finding, gate

    assert gate([Finding("CVE-1", "pyjwt", "HIGH")], [_accept("CVE-1", "pyjwt", 0)], TODAY) == ["CVE-1 pyjwt HIGH"]


@pytest.mark.parametrize("text", [
    "", "accepted: nope\n", "other: []\n",
    "accepted:\n  - {id: CVE-1, target: pyjwt, owner: o, expires: 2026-11-01}\n",
    "accepted:\n  - {id: CVE-1, target: pyjwt, reason: ' ', owner: o, expires: 2026-11-01}\n",
    "accepted:\n  - {id: CVE-1, target: pyjwt, reason: r, owner: o, expires: soon}\n",
    # an entry for an image names the rating that was judged and the packages, each with its kind (WS-01.F6)
    *(f"accepted:\n  - {{id: CVE-1, target: {target}, reason: r, owner: o, expires: 2026-11-01{more}}}\n"
      for target, more in (("solace/*", ""), ("solace/migrate", ", packages: ['debian:libc6']"),
                           ("solace/*", ", severity: HIGH"), ("solace/*", ", severity: HIGH, packages: []"),
                           ("solace/*", ", severity: HIGH, packages: 'debian:libc6'"),
                           ("solace/*", ", severity: HIGH, packages: [libc6]"),
                           ("solace/*", ", severity: SEVERE, packages: ['debian:libc6']"))),
])
def test_mvp_113_unreadable_acceptances_fail_closed(tmp_path: Path, text: str) -> None:
    from scripts.ci.supply_chain import SupplyChainError, load_acceptances

    path = tmp_path / "a.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SupplyChainError):
        load_acceptances(path)
    with pytest.raises(SupplyChainError):
        load_acceptances(tmp_path / "missing.yaml")


# --- reports ------------------------------------------------------------------------------------------------

AUDIT_OK = {"dependencies": [
    {"name": "pyjwt", "version": "1.0", "vulns": [{"id": "PYSEC-1", "aliases": ["CVE-9"], "fix_versions": []}]},
    {"name": "httpx", "version": "1.0", "vulns": []}]}
TRIVY_SEVERITIES = {"UNKNOWN", "LOW", "MEDIUM", "HIGH", "CRITICAL"}
TRIVY_OK = {"SchemaVersion": 2, "Results": [
    {"Target": "img (debian 12)", "Class": "os-pkgs", "Type": "debian", "Vulnerabilities": [
        {"VulnerabilityID": "CVE-2", "PkgName": "openssl", "Severity": "CRITICAL", "Status": "affected"}]},
    {"Target": "Python", "Class": "lang-pkgs"}]}


def test_mvp_113_report_parsers_read_findings() -> None:
    from scripts.ci.supply_chain import Finding, parse_pip_audit, parse_trivy

    assert parse_pip_audit(json.dumps(AUDIT_OK)) == [Finding("PYSEC-1", "pyjwt", "UNKNOWN", ("CVE-9",))]
    assert parse_trivy(json.dumps(TRIVY_OK), "solace/x") == [
        Finding("CVE-2", "solace/x", "CRITICAL", package="debian:openssl")]


@pytest.mark.parametrize("text", [
    "", "not json", "[]", "{}", '{"dependencies": []}',
    '{"dependencies": [{"name": "a", "skip_reason": "not on PyPI"}]}',
    '{"dependencies": [{"name": "a", "version": "1"}]}',
])
def test_mvp_113_unreadable_audit_reports_fail(text: str) -> None:
    from scripts.ci.supply_chain import SupplyChainError, parse_pip_audit

    with pytest.raises(SupplyChainError):
        parse_pip_audit(text)


@pytest.mark.parametrize("text", [
    "", "not json", "[]", "{}", '{"SchemaVersion": 2}', '{"SchemaVersion": 2, "Results": []}',
    '{"SchemaVersion": 2, "Results": [{"Target": "Python", "Class": "lang-pkgs"}]}',
    '{"SchemaVersion": 2, "Results": [{"Class": "os-pkgs", "Vulnerabilities": [{"PkgName": "a"}]}]}',
    '{"SchemaVersion": 2, "Results": [{"Class": "os-pkgs", "Vulnerabilities": [{"VulnerabilityID": "a", "Severity": "HIGH"}]}]}',
])
def test_mvp_113_unreadable_scan_reports_fail(text: str) -> None:
    from scripts.ci.supply_chain import SupplyChainError, parse_trivy

    with pytest.raises(SupplyChainError):
        parse_trivy(text, "solace/x")


def _clean_reports(reports: Path) -> None:
    from scripts.ci import supply_chain as sc

    reports.mkdir(parents=True, exist_ok=True)
    for lock in sc.LOCKS:
        sc.audit_report(reports, lock).write_text(
            json.dumps({"dependencies": [{"name": "httpx", "version": "1", "vulns": []}]}), encoding="utf-8")
    for name in sc.scanned_images():
        sc.scan_report(reports, name).write_text(
            json.dumps({"SchemaVersion": 2, "Results": [{"Class": "os-pkgs"}]}), encoding="utf-8")


def test_mvp_113_every_registered_image_and_the_operator_images_are_scanned() -> None:
    from scripts.ci import supply_chain as sc
    from scripts.ci.images import IMAGES

    assert sc.scanned_images() == (*[i.name for i in IMAGES], "pg-backup", "sops-tools")
    compose = yaml.safe_load((ROOT / "docker-compose.backup.yml").read_text(encoding="utf-8"))["services"]
    assert compose["pg-backup"]["build"]["dockerfile"] == sc.EXTRA_IMAGES["pg-backup"]


NOT_SCANNED = {  # Dockerfile -> why its image is not in the scan
    "services/config_service/Dockerfile": "frozen and not deployed (D-19)",
    "infrastructure/test/fake-llm/Dockerfile": "test stand only",
    "infrastructure/test/stub-oidc/Dockerfile": "test stand only",
}


def test_mvp_113_every_dockerfile_is_scanned_or_exempt_with_a_reason() -> None:
    from scripts.ci import supply_chain as sc
    from scripts.ci.images import IMAGES

    # not the images of the program's own cloud tooling under docs/
    tracked = {p for p in subprocess.run(["git", "ls-files", ":!docs"], cwd=ROOT, capture_output=True, text=True,
                                         check=True).stdout.splitlines()
               if re.search(r"(dockerfile|containerfile)[^/]*$", p, re.I) and not p.endswith(".py")}
    scanned = {i.dockerfile for i in IMAGES} | set(sc.EXTRA_IMAGES.values())
    assert not scanned & set(NOT_SCANNED)
    assert sorted(tracked) == sorted(scanned | set(NOT_SCANNED))


def test_mvp_113_gate_command_passes_only_with_every_report(tmp_path: Path) -> None:
    from scripts.ci import supply_chain as sc

    reports = tmp_path / "r"
    _clean_reports(reports)
    assert sc.main(["gate", "--reports", str(reports)]) == 0
    sc.scan_report(reports, "migrate").unlink()
    assert sc.main(["gate", "--reports", str(reports)]) == 1
    assert sc.main(["gate", "--reports", str(reports), "--locks-only"]) == 0
    sc.audit_report(reports, sc.LOCKS[0]).write_text("Traceback", encoding="utf-8")
    assert sc.main(["gate", "--reports", str(reports), "--locks-only"]) == 1


def test_mvp_113_gate_command_fails_on_an_unaccepted_image_finding(tmp_path: Path, capsys) -> None:
    from scripts.ci import supply_chain as sc

    reports = tmp_path / "r"
    _clean_reports(reports)
    sc.scan_report(reports, "safety-service").write_text(json.dumps(TRIVY_OK), encoding="utf-8")
    assert sc.main(["gate", "--reports", str(reports)]) == 1
    assert "CVE-2 solace/safety-service CRITICAL" in capsys.readouterr().out


# --- the tools ----------------------------------------------------------------------------------------------


def _fake_run(calls: list, returncode: int = 0, stdout: str = ""):
    def run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, returncode, stdout, "boom")

    return run


@pytest.mark.parametrize(("returncode", "stdout"), [
    (2, json.dumps(AUDIT_OK)), (0, "garbage"),
    (1, json.dumps({"dependencies": [{"name": "a", "version": "1", "vulns": []}]})),  # 1 means findings
])
def test_mvp_113_an_audit_that_cannot_run_fails_and_leaves_no_stale_report(
        tmp_path: Path, monkeypatch, returncode: int, stdout: str) -> None:
    from scripts.ci import supply_chain as sc

    _clean_reports(tmp_path)
    monkeypatch.setattr(sc.subprocess, "run", _fake_run([], returncode, stdout))
    assert sc.main(["audit", "--reports", str(tmp_path)]) == 1
    assert not any(sc.audit_report(tmp_path, lock).exists() for lock in sc.LOCKS)


def test_mvp_113_audit_runs_pip_audit_on_both_locks(tmp_path: Path, monkeypatch) -> None:
    from scripts.ci import supply_chain as sc

    calls: list = []
    monkeypatch.setattr(sc.subprocess, "run", _fake_run(calls, 1, json.dumps(AUDIT_OK)))
    assert sc.main(["audit", "--reports", str(tmp_path)]) == 0
    assert [Path(c[c.index("-r") + 1]).name for c in calls] == ["requirements.lock", "requirements-dev.lock"]
    for call in calls:
        assert call[1:3] == ["-m", "pip_audit"]
        assert {"--require-hashes", "--disable-pip", "--no-deps"} <= set(call)
        assert call[call.index("-f") + 1] == "json"


def test_mvp_113_scan_uses_a_pinned_trivy_without_the_docker_socket(tmp_path: Path, monkeypatch) -> None:
    from scripts.ci import supply_chain as sc

    calls: list = []
    monkeypatch.setattr(sc.subprocess, "run", _fake_run(calls, 0, json.dumps(TRIVY_OK)))
    assert sc.main(["scan", "--tag", "ci", "--reports", str(tmp_path)]) == 0
    assert re.fullmatch(r"aquasec/trivy:\d+\.\d+\.\d+@sha256:[0-9a-f]{64}", sc.TRIVY_IMAGE)
    builds = [c for c in calls if c[:2] == ["docker", "build"]]
    assert builds == [["docker", "build", "-f", "deploy/backup/Dockerfile", "-t", "solace/pg-backup:ci", "."],
                      ["docker", "build", "-f", "deploy/sops/Dockerfile", "-t", "solace/sops-tools:ci", "."]]
    saves = [c[-1] for c in calls if c[:2] == ["docker", "save"]]
    assert saves == [f"solace/{n}:ci" for n in sc.scanned_images()]
    runs = [c for c in calls if c[:2] == ["docker", "run"] and "--input" in c]
    assert len(runs) == len(sc.scanned_images())
    for run in runs:
        assert sc.TRIVY_IMAGE in run and not any("docker.sock" in a for a in run)
        assert any(a.endswith(":/scan:ro") for a in run)
        # Trivy drops what the flag does not name, so it must name every severity that the gate stops
        assert set(run[run.index("--severity") + 1].split(",")) == TRIVY_SEVERITIES - sc.NOT_GATING
        assert run[run.index("-f") + 1] == "json"
        assert run[run.index("--input") + 1] == "/scan/image.tar"
        assert "--ignore-unfixed" not in run
    assert all(sc.scan_report(tmp_path, n).is_file() for n in sc.scanned_images())


@pytest.mark.parametrize(("severity", "code"), [
    ("", 1), ("UNKNOWN", 1), ("HIGH", 1), ("CRITICAL", 1), ("MEDIUM", 0), ("LOW", 0)])
def test_mvp_113_a_finding_that_gates_survives_the_scan(
        tmp_path: Path, monkeypatch, capsys, severity: str, code: int) -> None:
    from scripts.ci import supply_chain as sc

    def trivy(cmd, **kwargs):
        # as Trivy's pkg/result/filter.go: no severity becomes UNKNOWN, then what --severity does not name is dropped
        rated = severity or "UNKNOWN"
        wanted = cmd[cmd.index("--severity") + 1].split(",") if "--severity" in cmd else TRIVY_SEVERITIES
        vulns = [{"VulnerabilityID": "CVE-9", "PkgName": "zlib1g", "Severity": rated}] if rated in wanted else []
        report = {"SchemaVersion": 2, "Results": [{"Class": "os-pkgs", "Type": "debian", "Vulnerabilities": vulns}]}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(report), "")

    _clean_reports(tmp_path)
    monkeypatch.setattr(sc.subprocess, "run", trivy)
    assert sc.main(["scan", "--tag", "ci", "--reports", str(tmp_path)]) == 0
    assert sc.main(["gate", "--reports", str(tmp_path)]) == code
    assert ("CVE-9 solace/migrate" in capsys.readouterr().out) == bool(code)


@pytest.mark.parametrize("failing", ["build", "save", "run"])
def test_mvp_113_a_scan_that_cannot_run_fails_and_leaves_no_stale_report(
        tmp_path: Path, monkeypatch, failing: str) -> None:
    from scripts.ci import supply_chain as sc

    _clean_reports(tmp_path)

    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, int(cmd[1] == failing), json.dumps(TRIVY_OK), "boom")

    monkeypatch.setattr(sc.subprocess, "run", run)
    assert sc.main(["scan", "--tag", "ci", "--reports", str(tmp_path)]) == 1
    assert not any(sc.scan_report(tmp_path, n).exists() for n in sc.scanned_images())


def test_mvp_113_sbom_is_cyclonedx_for_each_lock_and_image(tmp_path: Path, monkeypatch) -> None:
    from scripts.ci import supply_chain as sc

    calls: list = []
    monkeypatch.setattr(sc.subprocess, "run", _fake_run(calls, 0, json.dumps({"bomFormat": "CycloneDX"})))
    assert sc.main(["sbom", "--out", str(tmp_path), "--tag", "ci"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [f"{lock}.cdx.json" for lock in sc.LOCKS] + [f"image-{n}.cdx.json" for n in sc.scanned_images()])
    assert not any("--download-db-only" in c for c in calls)  # an SBOM needs no vulnerability database
    audits = [c for c in calls if c[1:3] == ["-m", "pip_audit"]]
    assert [c[c.index("-f") + 1] for c in audits] == ["cyclonedx-json"] * len(sc.LOCKS)
    assert all(c[c.index("-f") + 1] == "cyclonedx" for c in calls if c[:2] == ["docker", "run"])


def test_mvp_113_an_sbom_that_is_not_cyclonedx_fails(tmp_path: Path, monkeypatch) -> None:
    from scripts.ci import supply_chain as sc

    monkeypatch.setattr(sc.subprocess, "run", _fake_run([], 0, "{}"))
    assert sc.main(["sbom", "--out", str(tmp_path), "--locks-only"]) == 1
    assert list(tmp_path.iterdir()) == []


# --- one download of the database, and a proxy with its own certificate (WS-01.F6) ----------------------------


def test_ws01f6_the_database_is_downloaded_once_and_no_scan_has_a_network(tmp_path: Path, monkeypatch) -> None:
    from scripts.ci import supply_chain as sc

    calls: list = []
    monkeypatch.setattr(sc.subprocess, "run", _fake_run(calls, 0, json.dumps(TRIVY_OK)))
    assert sc.main(["scan", "--tag", "ci", "--reports", str(tmp_path)]) == 0
    runs = [c for c in calls if c[:2] == ["docker", "run"]]
    assert ["--download-db-only" in r for r in runs] == [True] + [False] * len(sc.scanned_images())
    cache = next(a for a in runs[0] if a.endswith(":/cache"))
    for run in runs[1:]:
        assert cache in run and "--skip-db-update" in run
        assert run[run.index("--network") + 1] == "none"
    assert "--network" not in runs[0]


def test_ws01f6_a_failed_download_of_the_database_stops_the_scan(tmp_path: Path, monkeypatch) -> None:
    from scripts.ci import supply_chain as sc

    calls: list = []

    def run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, int("--download-db-only" in cmd), json.dumps(TRIVY_OK), "x509")

    _clean_reports(tmp_path)
    monkeypatch.setattr(sc.subprocess, "run", run)
    assert sc.main(["scan", "--tag", "ci", "--reports", str(tmp_path)]) == 1
    assert not any("--input" in c for c in calls)
    assert not any(sc.scan_report(tmp_path, n).exists() for n in sc.scanned_images())


@pytest.mark.parametrize("how", ["option", "variable", "both"])
def test_ws01f6_the_named_ca_bundle_reaches_what_goes_out(tmp_path: Path, monkeypatch, how: str) -> None:
    from scripts.ci import supply_chain as sc

    calls: list = []

    def run(cmd, **kwargs):
        calls.append((list(cmd), kwargs.get("env") or {}))
        text = {"bomFormat": "CycloneDX"} if "cyclonedx" in str(cmd) else AUDIT_OK if "pip_audit" in cmd else TRIVY_OK
        return subprocess.CompletedProcess(cmd, 0, json.dumps(text), "")

    bundle, other = tmp_path / "proxy-ca.pem", tmp_path / "other.pem"
    bundle.write_text("synthetic", encoding="utf-8")
    other.write_text("synthetic", encoding="utf-8")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    if how != "option":
        monkeypatch.setenv("SSL_CERT_FILE", str(bundle if how == "variable" else other))
    option = [] if how == "variable" else ["--ca-bundle", str(bundle)]
    monkeypatch.setattr(sc.subprocess, "run", run)
    sc.main(["all", "--tag", "ci", "--reports", str(tmp_path / "r"), *option])
    audits = [env for cmd, env in calls if "pip_audit" in cmd]
    assert audits and all(env["REQUESTS_CA_BUNDLE"] == str(bundle) for env in audits)
    downloads = [cmd for cmd, _ in calls if "--download-db-only" in cmd]
    assert len(downloads) == 1
    mount = next(a for a in downloads[0] if a.startswith(f"{bundle}:"))
    inside = mount.removeprefix(f"{bundle}:").removesuffix(":ro")
    assert mount.endswith(":ro") and f"SSL_CERT_FILE={inside}" in downloads[0]
    # only the bundle changes: no check is off, and what has no network does not get it
    assert not any(re.search("insecure|skip.tls|no.verify", a, re.I) for cmd, _ in calls for a in cmd)
    assert not any(str(bundle) in a for cmd, _ in calls if "--input" in cmd for a in cmd)


def test_ws01f6_without_a_bundle_nothing_is_mounted(tmp_path: Path, monkeypatch) -> None:
    from scripts.ci import supply_chain as sc

    calls: list = []
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setattr(sc.subprocess, "run", _fake_run(calls, 0, json.dumps(TRIVY_OK)))
    assert sc.main(["scan", "--tag", "ci", "--reports", str(tmp_path)]) == 0
    assert not any("SSL_CERT_FILE" in a for c in calls for a in c)


def test_ws01f6_a_bundle_that_is_not_there_is_a_failure(tmp_path: Path, monkeypatch, capsys) -> None:
    from scripts.ci import supply_chain as sc

    calls: list = []
    monkeypatch.setattr(sc.subprocess, "run", _fake_run(calls, 0, json.dumps(TRIVY_OK)))
    # docker would make a directory of that name on the host, and Trivy would then trust nothing
    assert sc.main(["scan", "--tag", "ci", "--reports", str(tmp_path), "--ca-bundle", str(tmp_path / "no.pem")]) == 1
    assert calls == [] and "no.pem" in capsys.readouterr().err


def test_ws01f6_the_help_says_that_the_bundle_does_not_reach_docker(capsys) -> None:
    from scripts.ci import supply_chain as sc

    with pytest.raises(SystemExit):
        sc.main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert text.count("Docker itself") == 2  # in the description and at the option
    assert all(name in text.split("Docker itself")[1] for name in sc.EXTRA_IMAGES)


# --- the cryptography upgrade (ledger ruling: part of this task) ---------------------------------------------


def test_mvp_113_cryptography_is_upgraded_and_no_longer_accepted() -> None:
    from scripts.ci.supply_chain import load_acceptances

    assert [a.id for a in load_acceptances(ROOT / "scripts/ci/accepted_vulns.yaml") if a.target == "cryptography"] == []
    for name in ("requirements.lock", "requirements-dev.lock"):
        pin = re.search(r"^cryptography==([0-9.]+)", (ROOT / name).read_text(encoding="utf-8"), re.M)
        assert pin and Version(pin[1]) >= Version("50.0.0"), name
