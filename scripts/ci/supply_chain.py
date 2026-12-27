"""MVP-113/355: the supply-chain gate: dependency audit, image scan, SBOMs and the accepted-advisory list.

  audit [--reports DIR]              pip-audit of both hash-pinned locks
  scan --tag TAG [--reports DIR]     Trivy (HIGH, CRITICAL, UNKNOWN) over every image of ours, as solace/<name>:TAG
  sbom [--out DIR] [--tag TAG]       CycloneDX: one per lock and one per image
  gate [--reports DIR]               fail on any finding without an unexpired entry in accepted_vulns.yaml
  all --tag TAG                      the four above, stopping at the first failure

It fails closed: an audit or a scan that cannot run, or a report that is missing or unreadable, is a failure.
`--locks-only` leaves the images out of `sbom` and `gate`, for a machine that cannot scan them; CI never passes it.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):  # allow `python scripts/ci/supply_chain.py`
    sys.path.insert(0, str(ROOT))

from scripts.ci.build_images import image_ref  # noqa: E402
from scripts.ci.images import IMAGES  # noqa: E402

ACCEPTED = ROOT / "scripts" / "ci" / "accepted_vulns.yaml"
LOCKS = ("requirements.lock", "requirements-dev.lock")
REPORTS = ROOT / "build" / "supply-chain"
# Trivy 0.77.0, by the digest of its multi-platform index. A new release is a reviewed change of this line.
TRIVY_IMAGE = "aquasec/trivy:0.77.0@sha256:6c905f47039ccead7e05e9c452b9a880e02d5a410d7eb6b70fa71fd9f7f54a36"
#: Images of ours that build_images.py does not build; `scan` builds them from the repository root. sops-tools is the
#: one that renders the secrets on the host. The test names the Dockerfiles that are left out, and why.
EXTRA_IMAGES = {"pg-backup": "deploy/backup/Dockerfile", "sops-tools": "deploy/sops/Dockerfile"}
MAX_ACCEPT_DAYS = 90
IMAGE_PREFIX = "solace/"
ANY_IMAGE = "solace/*"
NOT_GATING = frozenset({"LOW", "MEDIUM"})  # everything else gates, an unknown severity included
#: Trivy drops every severity that --severity does not name, and calls a finding without one UNKNOWN.
SCAN_SEVERITIES = ",".join(s for s in ("UNKNOWN", "LOW", "MEDIUM", "HIGH", "CRITICAL") if s not in NOT_GATING)
TIMEOUT_SECONDS = 1800


class SupplyChainError(Exception):
    """A tool could not run, or a file the gate depends on cannot be read."""


@dataclass(frozen=True)
class Finding:
    id: str
    target: str
    severity: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Acceptance:
    id: str
    target: str
    reason: str
    owner: str
    expires: date


def _target(name: str) -> str:
    return name if name.startswith(IMAGE_PREFIX) else canonicalize_name(name)


def _accepts(entry: Acceptance, finding: Finding) -> bool:
    if entry.id not in (finding.id, *finding.aliases):
        return False
    if entry.target == ANY_IMAGE:
        return finding.target.startswith(IMAGE_PREFIX)
    return _target(entry.target) == _target(finding.target)


def gate(findings: list[Finding], accepted: list[Acceptance], today: date) -> list[str]:
    """What stops the build: an entry dated too far ahead, and a gating finding without an unexpired entry."""
    problems = [f"{a.id} {a.target}: acceptance expires {a.expires}, more than {MAX_ACCEPT_DAYS} days ahead"
                for a in accepted if (a.expires - today).days > MAX_ACCEPT_DAYS]
    live = [a for a in accepted if a.expires > today]
    for finding in findings:
        if finding.severity.upper() not in NOT_GATING and not any(_accepts(a, finding) for a in live):
            problems.append(f"{finding.id} {finding.target} {finding.severity}")
    return list(dict.fromkeys(problems))


def load_acceptances(path: Path) -> list[Acceptance]:
    try:
        entries = yaml.safe_load(path.read_text(encoding="utf-8"))["accepted"]
        if not isinstance(entries, list):
            raise ValueError("'accepted' is not a list")
        loaded = []
        for entry in entries:
            text = {k: str(entry[k] or "").strip() for k in ("id", "target", "reason", "owner")}
            if not all(text.values()):
                raise ValueError(f"blank field in the entry {text['id'] or '?'}")
            expires = entry["expires"]
            loaded.append(Acceptance(**text, expires=expires if isinstance(expires, date)
                                     else date.fromisoformat(str(expires))))
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as exc:
        raise SupplyChainError(f"{path.name}: {type(exc).__name__}: {exc}") from exc
    return loaded


# --- reports ------------------------------------------------------------------------------------------------


def parse_pip_audit(text: str) -> list[Finding]:
    """pip-audit reports no severity, so every finding of it gets UNKNOWN, which gates."""
    try:
        dependencies = json.loads(text)["dependencies"]
        if not dependencies:
            raise ValueError("no dependency was audited")
        skipped = sorted(d["name"] for d in dependencies if "skip_reason" in d)
        if skipped:
            raise ValueError(f"pip-audit skipped {', '.join(skipped)}")
        return [Finding(v["id"], canonicalize_name(d["name"]), "UNKNOWN", tuple(v.get("aliases", ())))
                for d in dependencies for v in d["vulns"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise SupplyChainError(f"unreadable pip-audit report: {type(exc).__name__}: {exc}") from exc


def parse_trivy(text: str, target: str) -> list[Finding]:
    try:
        report = json.loads(text)
        report["SchemaVersion"]
        results = report["Results"]
        # every one of our images has an operating system: without it Trivy did not understand the image
        if not any(result.get("Class") == "os-pkgs" for result in results):
            raise ValueError("no operating-system packages were scanned")
        return [Finding(v["VulnerabilityID"], target, v["Severity"])
                for result in results for v in result.get("Vulnerabilities") or ()]
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise SupplyChainError(f"unreadable Trivy report for {target}: {type(exc).__name__}: {exc}") from exc


def _check_cyclonedx(text: str, what: str) -> None:
    try:
        if json.loads(text)["bomFormat"] != "CycloneDX":
            raise ValueError("bomFormat is not CycloneDX")
    except (KeyError, TypeError, ValueError) as exc:
        raise SupplyChainError(f"unreadable SBOM of {what}: {type(exc).__name__}: {exc}") from exc


def audit_report(reports: Path, lock: str) -> Path:
    return reports / f"audit-{lock}.json"


def scan_report(reports: Path, name: str) -> Path:
    return reports / f"scan-{name}.json"


def scanned_images() -> tuple[str, ...]:
    return (*(image.name for image in IMAGES), *EXTRA_IMAGES)


# --- the tools ----------------------------------------------------------------------------------------------


def _run(cmd: Sequence[str], ok: tuple[int, ...] = (0,), capture: bool = True) -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(list(cmd), cwd=ROOT, capture_output=capture, text=True, encoding="utf-8",
                              timeout=TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SupplyChainError(f"cannot run {' '.join(cmd[:4])}: {type(exc).__name__}: {exc}") from exc
    if proc.returncode not in ok:
        raise SupplyChainError(f"{' '.join(cmd[:4])} exited {proc.returncode}: {(proc.stderr or '')[-3000:]}")
    return proc


def _pip_audit(lock: str, fmt: str) -> subprocess.CompletedProcess:
    # exit 1 means "vulnerabilities found"; any other non-zero code is a tool failure
    return _run([sys.executable, "-m", "pip_audit", "-r", str(ROOT / lock), "--require-hashes", "--disable-pip",
                 "--no-deps", "-f", fmt, "--progress-spinner", "off"], ok=(0, 1))


def run_audit(reports: Path) -> None:
    reports.mkdir(parents=True, exist_ok=True)
    for lock in LOCKS:  # an earlier run's report must never stand in for this one
        audit_report(reports, lock).unlink(missing_ok=True)
    for lock in LOCKS:
        proc = _pip_audit(lock, "json")
        findings = parse_pip_audit(proc.stdout)
        if proc.returncode and not findings:
            raise SupplyChainError(f"pip-audit of {lock} failed without a finding: {(proc.stderr or '')[-3000:]}")
        audit_report(reports, lock).write_text(proc.stdout, encoding="utf-8")
        print(f"audit {lock}: {len(findings)} finding(s)")


def _trivy(name: str, tag: str, cache: str, options: Sequence[str]) -> str:
    """Trivy reads the image from a `docker save` tar mounted read-only: it never gets the Docker socket."""
    with tempfile.TemporaryDirectory() as work:
        _run(["docker", "save", "-o", str(Path(work) / "image.tar"), image_ref(name, tag)])
        # as the caller, so that the files Trivy leaves in the cache can be removed again
        user = ["--user", f"{os.getuid()}:{os.getgid()}"] if hasattr(os, "getuid") else []
        return _run(["docker", "run", "--rm", *user, "-v", f"{work}:/scan:ro", "-v", f"{cache}:/cache",
                     TRIVY_IMAGE, "image", "--input", "/scan/image.tar", "--cache-dir", "/cache",
                     "--no-progress", *options]).stdout


def run_scan(tag: str, reports: Path) -> None:
    reports.mkdir(parents=True, exist_ok=True)
    for name in scanned_images():
        scan_report(reports, name).unlink(missing_ok=True)
    for name, dockerfile in EXTRA_IMAGES.items():
        _run(["docker", "build", "-f", dockerfile, "-t", image_ref(name, tag), "."], capture=False)
    with tempfile.TemporaryDirectory() as cache:
        for name in scanned_images():
            text = _trivy(name, tag, cache, ["--scanners", "vuln", "--severity", SCAN_SEVERITIES, "-f", "json"])
            findings = parse_trivy(text, IMAGE_PREFIX + name)
            scan_report(reports, name).write_text(text, encoding="utf-8")
            print(f"scan {name}: {len(findings)} finding(s)")


def run_sbom(out: Path, tag: str, locks_only: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for lock in LOCKS:
        text = _pip_audit(lock, "cyclonedx-json").stdout
        _check_cyclonedx(text, lock)
        (out / f"{lock}.cdx.json").write_text(text, encoding="utf-8")
        print(f"sbom {lock}")
    if locks_only:
        return
    with tempfile.TemporaryDirectory() as cache:
        for name in scanned_images():
            text = _trivy(name, tag, cache, ["-f", "cyclonedx"])
            _check_cyclonedx(text, name)
            (out / f"image-{name}.cdx.json").write_text(text, encoding="utf-8")
            print(f"sbom {name}")


def run_gate(reports: Path, locks_only: bool, today: date) -> int:
    wanted = [(audit_report(reports, lock), None) for lock in LOCKS]
    if not locks_only:
        wanted += [(scan_report(reports, name), IMAGE_PREFIX + name) for name in scanned_images()]
    findings: list[Finding] = []
    problems: list[str] = []
    for path, image in wanted:
        try:
            text = path.read_text(encoding="utf-8")
            findings += parse_trivy(text, image) if image else parse_pip_audit(text)
        except (OSError, UnicodeError) as exc:
            problems.append(f"{path.name}: no report ({type(exc).__name__})")
        except SupplyChainError as exc:
            problems.append(f"{path.name}: {exc}")
    problems += gate(findings, load_acceptances(ACCEPTED), today)
    for line in problems:
        print(line)
    if locks_only:
        print("--locks-only: the images were NOT scanned")
    print(f"supply-chain gate: {len(problems)} problem(s)" if problems else "supply-chain gate: passed")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("audit", "scan", "sbom", "gate", "all"))
    parser.add_argument("--tag")
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--out", type=Path, help="SBOM directory (default: <reports>/sbom)")
    parser.add_argument("--locks-only", action="store_true", help="sbom and gate: leave the images out")
    args = parser.parse_args(argv)
    if args.command in ("scan", "all") and not args.tag:
        parser.error(f"{args.command} needs --tag")
    if args.command == "sbom" and not (args.tag or args.locks_only):
        parser.error("sbom needs --tag, or --locks-only")
    if args.command == "all" and args.locks_only:
        parser.error("all scans the images; --locks-only is for sbom and gate")
    reports, out = args.reports.resolve(), args.out or args.reports / "sbom"
    try:
        if args.command in ("audit", "all"):
            run_audit(reports)
        if args.command in ("scan", "all"):
            run_scan(args.tag, reports)
        if args.command in ("sbom", "all"):
            run_sbom(out.resolve(), args.tag, args.locks_only)
        if args.command in ("gate", "all"):
            return run_gate(reports, args.locks_only, date.today())
    except SupplyChainError as exc:
        print(f"supply-chain {args.command} failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
