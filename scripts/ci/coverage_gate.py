"""MVP-243: fail when the measured coverage is below the total threshold or a safety-critical floor. Stdlib only.

The thresholds are in pyproject.toml ([tool.coverage.report] fail_under and [tool.solace.coverage_floors]). The report
is the coverage.json of ``run_suites.py --coverage OUTDIR``. Whatever cannot be read or matched is a failure.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
#: [tool.coverage.run] source. Another file in the report, such as a copy that a test made, would count in the total.
MEASURED = ("src/", "services/")


def _shown(percent: float) -> float:
    """One decimal, rounded down, so that a shortfall never reads as the floor itself."""
    return math.floor(percent * 10 + 1e-6) / 10


def _directory_percent(files: dict, directory: str) -> float | None:
    """Covered lines and branches over all of them, or None when no file of the report is under the directory."""
    prefix = directory.replace("\\", "/").rstrip("/")
    covered = total = 0.0
    for name, data in files.items():
        path = name.replace("\\", "/")
        if path != prefix and not path.startswith(prefix + "/"):
            continue
        summary = data["summary"]
        size = summary["num_statements"] + summary.get("num_branches", 0)
        if "covered_lines" in summary:
            covered += summary["covered_lines"] + summary.get("covered_branches", 0)
        else:
            covered += summary["percent_covered"] / 100 * size
        total += size
    return 100 * covered / total if total else None


def check(report: dict, fail_under: float | None, floors: dict[str, float]) -> list[str]:
    """Every shortfall, one line each. An empty list is a pass."""
    problems: list[str] = []
    total = report.get("totals", {}).get("percent_covered")
    if fail_under is None:
        problems.append("no fail_under is configured")
    elif total is None:
        problems.append("total: not in the report")
    elif total < fail_under:
        problems.append(f"total {_shown(total)} < {float(fail_under)}")
    foreign = [name for name in report.get("files", {}) if not name.replace("\\", "/").startswith(MEASURED)]
    if foreign:
        problems.append(f"{len(foreign)} file{'s' * (len(foreign) > 1)} outside src/ and services/ in the report, "
                        f"first {foreign[0]}")
    if not floors:
        problems.append("no coverage floor is configured")
    for directory, floor in floors.items():
        percent = _directory_percent(report.get("files", {}), directory)
        if percent is None:
            problems.append(f"{directory}: no measured line in the report")
        elif percent < floor:
            problems.append(f"{directory} {_shown(percent)} < {float(floor)}")
    return problems


def thresholds(pyproject: Path) -> tuple[float | None, dict[str, float]]:
    tool = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("tool", {})
    return (tool.get("coverage", {}).get("report", {}).get("fail_under"),
            tool.get("solace", {}).get("coverage_floors", {}))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", required=True, help="coverage.json of run_suites.py --coverage")
    ap.add_argument("--pyproject", default=str(ROOT / "pyproject.toml"))
    args = ap.parse_args(argv)

    try:
        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"coverage gate: cannot read the report {args.report}: {exc}")
        return 1
    fail_under, floors = thresholds(Path(args.pyproject))
    problems = check(report, fail_under, floors)
    for problem in problems:
        print(f"coverage gate: {problem}")
    if not problems:
        print(f"coverage gate: total {_shown(report['totals']['percent_covered'])} and every floor hold")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
