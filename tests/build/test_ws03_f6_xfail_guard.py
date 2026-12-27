"""WS-03.F6: an expected failure of a unit suite is strict and names the task that ends it.

A marker that is not strict stays green when its test passes and when it fails, so it hides both. The two that were
called flakes failed every time they ran alone.
"""
from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

from scripts.ci.suites import SUITES

ROOT = Path(__file__).resolve().parents[2]
TASK_ID = re.compile(r"\b(?:WS-\d+\.\w+|MVP-\d+)\b")


def _is_xfail_mark(node: ast.AST) -> bool:
    """``pytest.mark.xfail``, or ``mark.xfail`` where ``mark`` was imported. Code held in a string is not a node."""
    return (isinstance(node, ast.Attribute) and node.attr == "xfail"
            and getattr(node.value, "attr", getattr(node.value, "id", "")) == "mark")


def _bad_marks(source: str) -> Iterator[int]:
    """The line of every xfail mark that is not ``strict=True`` or whose literal reason names no task."""
    tree = ast.parse(source)
    calls = {id(n.func): n for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for node in ast.walk(tree):
        if not _is_xfail_mark(node):
            continue
        call = calls.get(id(node))
        given = {k.arg: k.value.value for k in call.keywords if isinstance(k.value, ast.Constant)} if call else {}
        if given.get("strict") is not True or not TASK_ID.search(str(given.get("reason", ""))):
            yield node.lineno


def test_the_guard_finds_every_form_of_a_mark_that_hides_a_result() -> None:
    bad = ["@pytest.mark.xfail\ndef test_a(): pass",
           "@pytest.mark.xfail(reason='WS-1.1 later', strict=False)\ndef test_a(): pass",
           "@pytest.mark.xfail(reason='WS-1.1 later')\ndef test_a(): pass",
           "@pytest.mark.xfail(reason='flake', strict=True)\ndef test_a(): pass",
           "@pytest.mark.xfail(strict=True)\ndef test_a(): pass",
           "pytestmark = pytest.mark.xfail(reason='flake')",
           "pytestmark = [mark.xfail]",
           "CASES = [pytest.param(1, marks=pytest.mark.xfail(strict=True))]",
           "def test_a(request): request.node.add_marker(pytest.mark.xfail(reason='flake'))"]
    for source in bad:
        assert list(_bad_marks(source)), source
    assert not list(_bad_marks("@pytest.mark.xfail(reason='WS-12.6: the fix', strict=True)\ndef test_a(): pass"))
    assert not list(_bad_marks("CODE = '@pytest.mark.xfail'"))


def test_every_xfail_of_a_unit_suite_is_strict_and_names_a_task() -> None:
    files = [f for s in SUITES for f in ([ROOT / s.path] if s.path.endswith(".py") else (ROOT / s.path).rglob("*.py"))]
    assert len(files) > 300
    found = [f"{f.relative_to(ROOT).as_posix()}:{line}" for f in files
             for line in _bad_marks(f.read_text(encoding="utf-8"))]
    assert found == []
