"""Run every test suite in its own pytest process and print one PASS/FAIL/MISSING line per suite."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ci.suites import REALINFRA_PATHS, SUITES  # noqa: E402

#: WS-12.F4: without the compiled crisis lexicon every process that screens spends some 20 s of processor time on it.
#: The file is used only for exactly this YAML, code and Python, so an old one costs time and changes no result.
_COMPILE_LEXICON = ("from solace_clinical import lexicon as x; "
                    "x.compiled_lexicon_is_current() or x.write_compiled_lexicon()")
#: MVP-243 Ruling: a --coverage run leaves these out; the unit tier itself runs them (CI's unit job, ci_local's unit
#: stage). The first file takes more than an hour even without tracing. Each of the others does a full load or lint of
#: the shipped lexicon (or shares a fixture that does) or screens a very large product of texts: over 200 s under
#: tracing. The other tests still measure 96 % of src/solace_clinical (2026-12-26). Cost if wrong: the total and the
#: floor read a little too low, never too high. A file, or one test as file::name.
UNTRACED = (
    "tests/clinical/test_screen_text_properties.py",
    "tests/clinical/test_lexicon_closing_rule.py::test_the_statement_ends_after_every_exclusion_of_a_rule_that_pages",
    "tests/clinical/test_lexicon_closing_rule.py::test_any_word_but_a_listed_one_fills_no_object_of_an_act",
    "tests/clinical/test_lexicon_closing_rule.py::test_every_exclusion_before_an_act_is_listed",
    "tests/clinical/test_lexicon_compiled_file.py::test_every_shipped_pattern_is_the_one_of_a_fresh_compile",
    "tests/clinical/test_lexicon_compiled_file.py::test_the_whole_phrase_set_and_every_witness_screen_the_same",
    "tests/clinical/test_lexicon_compiled_file.py::test_no_phrase_makes_a_process_compile_a_pattern",
    "tests/clinical/test_lexicon_compiled_file.py::"
    "test_a_start_with_the_file_costs_a_few_seconds_of_processor_time_at_most",
    "tests/clinical/test_lexicon_lint_digest.py::test_the_shipped_lexicon_passes_the_whole_lint_whatever_the_digest_says",
    "tests/clinical/test_recall_suicide.py::test_an_exclusion_of_a_new_rule_never_holds_after_a_joiner",
)
TIERS = ("unit", "realinfra", "e2e", "clinical", "contract")
_BASE = ["-o", "addopts=", "-p", "no:logging", "-q"]


def coverage_args(suite: str) -> list[str]:
    """pytest-cov for one suite of a --coverage run: data only, over src/ and services/ of this tree.

    The two are absolute: every Python that a test starts gets them too, and would find a relative one in its own
    working directory, such as the copy of src/ that a test made and pytest deletes before the report is written.
    pytest-cov takes fail_under from pyproject.toml; it is for the combined report, so no single suite is held to it.
    """
    untraced = [f"--deselect={one}" if "::" in one else f"--ignore={ROOT / one}"
                for one in UNTRACED if one.startswith(suite.rstrip("/") + "/")]
    return [*untraced, f"--cov={ROOT / 'src'}", f"--cov={ROOT / 'services'}",
            f"--cov-config={ROOT / 'pyproject.toml'}", "--cov-branch", "--cov-report=", "--cov-fail-under=0"]


def combine_coverage(data_files: list[Path], outdir: Path, env: dict[str, str]) -> bool:
    """Combine exactly this run's data files into OUTDIR/coverage.json. False when any of them is not in it."""
    env = {k: v for k, v in env.items() if not k.startswith("COV_CORE_")}
    env["COVERAGE_FILE"] = str(outdir / ".coverage")
    have = [str(f) for f in data_files if f.is_file()]
    for f in data_files:
        if not f.is_file():
            print(f"no coverage data: {f}")
    if not have:
        return False
    coverage = [sys.executable, "-m", "coverage"]
    for cmd in (["combine", *have], ["json", "--fail-under=0", "-o", str(outdir / "coverage.json")]):
        if subprocess.run(coverage + cmd, env=env, cwd=str(ROOT)).returncode:
            return False
    left = [f for f in have if Path(f).exists()]  # coverage removes what it used and only warns about the rest
    for f in left:
        print(f"coverage data not used: {f}")
    return len(have) == len(data_files) and not left


def build_command(path: str, tier: str) -> list[str]:
    cmd = [sys.executable, "-m", "pytest", path, *_BASE]
    if tier == "unit":
        cmd += ["-m", "not realinfra and not e2e"]
    elif tier == "realinfra":
        # some container tests carry only the mark e2e; no folder of this tier starts the whole stack (WS-03.F6)
        cmd += ["-m", "realinfra or e2e"]
    elif tier == "e2e":
        cmd += ["-m", "e2e"]
    elif tier == "clinical":
        cmd += ["-m", "clinical"]
    elif tier == "contract":
        cmd += ["-m", "contract"]
    else:
        raise ValueError(f"unknown tier: {tier}")
    return cmd


def child_env(tier: str, *, profile: str | None, require_realinfra: bool) -> dict[str, str]:
    env = dict(os.environ)
    env["ENVIRONMENT"] = "test"
    env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{ROOT / 'src'}"
    if tier == "e2e" and profile:
        env["SOLACE_E2E_PROFILE"] = profile
    if tier == "realinfra":  # tests/deploy and tests/bootstrap skip their container tests without it
        env["SOLACE_RUN_DOCKER_TESTS"] = "1"
    if require_realinfra:
        env["SOLACE_REQUIRE_REALINFRA"] = "1"
    return env


def tier_paths(tier: str) -> list[str]:
    if tier == "unit":
        return [s.path for s in SUITES]
    if tier == "realinfra":
        return list(REALINFRA_PATHS)
    if tier == "e2e":
        return ["tests/e2e"]
    if tier == "clinical":
        return ["tests/clinical"]
    return ["tests/contracts"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier", choices=TIERS, default="unit")
    ap.add_argument("--suite", action="append", default=[], help="select a listed suite by path")
    ap.add_argument("--path", action="append", default=[], help="run an arbitrary directory as a suite")
    ap.add_argument("--profile", choices=("dev", "strict"), default=None)
    ap.add_argument("--require-realinfra", action="store_true")
    ap.add_argument("--strict-paths", action="store_true")
    ap.add_argument("--cwd", default=None)
    ap.add_argument("--coverage", metavar="OUTDIR", help="measure coverage and write OUTDIR/coverage.json")
    ap.add_argument("--list-json", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    paths = tier_paths(args.tier)
    if args.suite:
        paths = list(args.suite)
    if args.path:
        paths = (paths if args.suite else []) + list(args.path)

    if args.list_json:
        print(json.dumps(paths))
        return 0

    env = child_env(args.tier, profile=args.profile, require_realinfra=args.require_realinfra)
    cwd = str(Path(args.cwd).resolve()) if args.cwd else str(ROOT)
    if args.tier == "unit" and not args.dry_run and (args.coverage or not (args.suite or args.path)):
        # the whole tier, or any --coverage run: a full load of the lexicon takes minutes under tracing
        # a broken lexicon is for the tests to report, so the answer is not looked at
        subprocess.run([sys.executable, "-c", _COMPILE_LEXICON], env=env, cwd=str(ROOT))
    outdir = Path(args.coverage).resolve() if args.coverage and not args.dry_run else None
    data_files: list[Path] = []
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "coverage.json").unlink(missing_ok=True)  # the gate must never read an earlier run's report
    results: list[tuple[str, str]] = []
    for p in paths:
        target = Path(p) if Path(p).is_absolute() else ROOT / p
        if not target.exists():
            results.append(("MISSING", p))
            continue
        run_path = str(target) if args.cwd else p
        cmd = build_command(run_path, args.tier)
        if not target.resolve().is_relative_to(ROOT):
            # a suite outside the repo must not let pytest derive its rootdir from the drive root
            cmd += ["--rootdir", str(target.resolve())]
        if args.dry_run:
            print(" ".join(cmd))
            results.append(("DRY", p))
            continue
        suite_env = env
        if outdir:
            data_file = outdir / f".coverage.{len(data_files)}"
            data_file.unlink(missing_ok=True)
            data_files.append(data_file)
            cmd += coverage_args(p)
            suite_env = {**env, "COVERAGE_FILE": str(data_file)}
        rc = subprocess.run(cmd, env=suite_env, cwd=cwd).returncode
        results.append(("PASS" if rc in (0, 5) else "FAIL", p))

    combined = combine_coverage(data_files, outdir, env) if outdir else True

    print()
    for status, p in results:
        print(f"{status} {p}")
    failed = any(s == "FAIL" for s, _ in results)
    missing = any(s == "MISSING" for s, _ in results)
    if outdir:
        for one in UNTRACED:
            print(f"NOT TRACED {one}")
    if not combined:
        print("FAIL coverage report")
    # a suite that is not there is missing from the report too, so a --coverage run cannot pass without it
    return 1 if failed or not combined or (missing and (args.strict_paths or outdir)) else 0


if __name__ == "__main__":
    sys.exit(main())
