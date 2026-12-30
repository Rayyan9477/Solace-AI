"""Lint the CloudFormation templates with cfn-lint, and the staging one with cfn-guard. It deploys nothing and needs no AWS access.

``make ci-local`` runs it without flags, so a machine without cfn-guard skips that half and says so. CI passes
``--require-guard``, where a missing binary or rules file fails.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = "infrastructure/aws-staging/solace-staging.yaml"
# the owner's side stacks (DEPLOY.md) hold nothing that the guard rules are about
TEMPLATES = (TEMPLATE, "infrastructure/aws-staging/solace-mail.yaml", "infrastructure/aws-staging/solace-staging-watch.yaml")
GUARD_RULES = "infrastructure/aws-staging/guard/solace-staging.guard"
# the pinned cfn-lint has no ``python -m cfnlint``; its console entry point, run by the chosen interpreter
CFN_LINT = "import sys; from cfnlint.runner import main; sys.argv[0] = 'cfn-lint'; main()"
# cfn-guard skips a rule whose filter matches nothing and still exits 0. Only a rule for a type that the template does
# not hold may skip; a planted fault in tests/deploy/test_mvp_043_cfn_template.py proves that it still works.
MAY_SKIP = {"no_other_ingress_rule_opens_a_port"}


def commands(root: Path, *, python: str) -> list[list[str]]:
    return [[python, "-c", CFN_LINT, *(str(root / name) for name in TEMPLATES)],
            ["cfn-guard", "validate", "-d", str(root / TEMPLATE), "-r", str(root / GUARD_RULES)]]


def _passes(tool: str, cmd: list[str], root: Path) -> bool:
    try:
        rc = subprocess.run(cmd, cwd=str(root)).returncode  # noqa: S603
    except OSError as exc:
        print(f"FAIL {tool} cannot start: {exc}")
        return False
    print(f"PASS {tool}" if rc == 0 else f"FAIL {tool} (exit {rc})", flush=True)
    return rc == 0


def _guard_passes(cmd: list[str], root: Path) -> bool:
    """Exit code 0 is not enough: the summary must show rules that ran, and no skipped one beyond ``MAY_SKIP``."""
    try:
        done = subprocess.run([*cmd, "-S", "all"], cwd=str(root), stdout=subprocess.PIPE, encoding="utf-8")  # noqa: S603
    except OSError as exc:
        print(f"FAIL cfn-guard cannot start: {exc}")
        return False
    print(done.stdout, end="")
    rules = re.findall(r"^\S+/(\S+)[ \t]+(PASS|SKIP)[ \t]*$", done.stdout, re.M)
    skipped = sorted({name for name, status in rules if status == "SKIP"} - MAY_SKIP)
    if done.returncode != 0:
        trouble = f"(exit {done.returncode})"
    elif skipped:
        trouble = f"checked nothing for: {', '.join(skipped)}"
    elif not any(status == "PASS" for _, status in rules):
        trouble = "evaluated no rule"
    else:
        print("PASS cfn-guard", flush=True)
        return True
    print(f"FAIL cfn-guard {trouble}", flush=True)
    return False


def run(root: Path, *, python: str, require_guard: bool) -> int:
    missing_templates = [name for name in TEMPLATES if not (root / name).is_file()]
    if missing_templates:
        print(f"FAIL template not found: {', '.join(missing_templates)}")
        return 1
    lint, guard = commands(root, python=python)
    ok = _passes("cfn-lint", lint, root)
    if shutil.which(guard[0]) is None:
        missing = "cfn-guard not installed"
    elif not (root / GUARD_RULES).is_file():
        missing = f"cfn-guard rules not found: {GUARD_RULES}"
    elif not re.search(r"^\s*rule\s", (root / GUARD_RULES).read_text(encoding="utf-8"), re.M):
        print(f"FAIL cfn-guard rules hold no rule: {GUARD_RULES}")  # cfn-guard would exit 0 and check nothing
        return 1
    else:
        return 0 if _guard_passes(guard, root) and ok else 1
    if require_guard:
        print(f"FAIL {missing}")
        return 1
    print("SKIP cfn-guard (not installed)" if missing == "cfn-guard not installed" else f"SKIP cfn-guard ({missing})")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--require-guard", action="store_true", help="fail when cfn-guard or its rules are missing")
    parser.add_argument("--python", default=sys.executable, help="interpreter that has cfn-lint")
    args = parser.parse_args(argv)
    return run(ROOT, python=args.python, require_guard=args.require_guard)


if __name__ == "__main__":
    sys.exit(main())
