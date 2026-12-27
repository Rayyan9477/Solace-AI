"""WS-03.F6: every test that starts containers is in a tier of ``run_suites.py``, with the setting that it waits for.

The container tests of ``tests/deploy``, ``tests/bootstrap`` and ``tests/solace_testing`` were in no tier, so no CI
job ran them.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from scripts.ci.run_suites import build_command, child_env, tier_paths

ROOT = Path(__file__).resolve().parents[2]
CONTAINER_MARKS = {"realinfra", "e2e"}
CHANGES = {"rename", "replace", "unlink", "rmdir", "remove", "rmtree", "move", "write_text", "write_bytes", "touch", "chmod"}


def _marks(source: str) -> set[str]:
    """The container marks that a file puts on its tests, wherever it does so. Code held in a string does not count."""
    return {n.attr for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Attribute) and n.attr in CONTAINER_MARKS
            and getattr(n.value, "attr", getattr(n.value, "id", "")) == "mark"}


def _folder_marks(conftest: Path) -> set[str]:
    """The container marks that a conftest puts on every test below it, as tests/realinfra and tests/e2e do."""
    source = conftest.read_text(encoding="utf-8")
    named = {a.value for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_marker"
             for a in n.args if isinstance(a, ast.Constant)}
    return _marks(source) | named & CONTAINER_MARKS


def _container_tests(root: Path = ROOT) -> dict[str, set[str]]:
    found = {}
    for top in ("services", "tests", "infrastructure", "src"):
        folders = {conftest.parent: _folder_marks(conftest) for conftest in (root / top).rglob("conftest.py")}
        for file in (f for pattern in ("test_*.py", "*_test.py") for f in (root / top).rglob(pattern)):   # python_files of pytest.ini
            if marks := _marks(file.read_text(encoding="utf-8")).union(*(folders.get(p, ()) for p in file.parents)):
                found[file.relative_to(root).as_posix()] = marks
    return found


def _selected(tier: str, path: str) -> set[str]:
    """The marks that ``tier`` selects in its suite ``path``."""
    command = build_command(path, tier)
    return set(command[command.index("-m", 3) + 1].split(" or ")) & CONTAINER_MARKS


def _left_out(found: dict[str, set[str]]) -> list[str]:
    left_out = []
    for file, marks in sorted(found.items()):
        run = set()
        for tier in ("realinfra", "e2e"):
            run.update(*(_selected(tier, p) for p in tier_paths(tier) if file.startswith(f"{p}/")), set())
        left_out += [f"{file} ({mark})" for mark in sorted(marks - run)]
    return left_out


def _changed_by_hand(source: str) -> list[int]:
    """The lines where a test itself changes a file of the backup target. The agent's container runs as root, so its
    files belong to root, and the CI runner is another user: only a container may change them."""
    tree = ast.parse(source)
    targets = {name.id for node in ast.walk(tree) if isinstance(node, ast.Dict) for key, value in zip(node.keys, node.values, strict=True)
               if getattr(key, "value", None) == "BACKUP_TARGET_DIR" for name in ast.walk(value) if isinstance(name, ast.Name)} - {"str"}
    return sorted({node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                   and node.func.attr in CHANGES and targets & {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}})


def test_every_container_test_is_selected_by_a_tier() -> None:
    found = _container_tests()
    assert len(found) > 50
    assert _left_out(found) == []


@pytest.mark.parametrize("hook", ["item.add_marker(pytest.mark.realinfra)", "item.add_marker('realinfra')",
                                  "item.add_marker(pytest.mark.e2e(reason='x'))", "mark = pytest.mark.e2e; item.add_marker(mark)"])
def test_a_folder_that_its_conftest_marks_is_found(tmp_path, hook) -> None:
    # as tests/realinfra and tests/e2e do it: the test files themselves show no mark
    folder = tmp_path / "tests/system"
    (folder / "deeper").mkdir(parents=True)
    (folder / "conftest.py").write_text(f"import pytest\ndef pytest_collection_modifyitems(items):\n    for item in items:\n        {hook}\n",
                                        encoding="utf-8")
    for file in ("test_new.py", "deeper/below_test.py"):
        (folder / file).write_text("def test_x():\n    pass\n", encoding="utf-8")
    (tmp_path / "tests/test_beside.py").write_text("def test_x():\n    pass\n", encoding="utf-8")
    mark = "e2e" if "e2e" in hook else "realinfra"
    assert _left_out(_container_tests(tmp_path)) == [f"tests/system/deeper/below_test.py ({mark})", f"tests/system/test_new.py ({mark})"]


def test_no_container_test_changes_the_files_of_the_backup_agent_itself() -> None:
    sources = {file: (ROOT / file).read_text(encoding="utf-8") for file in _container_tests()}
    assert sum("BACKUP_TARGET_DIR" in source for source in sources.values()) >= 4
    assert [f"{file}:{line}" for file, source in sources.items() for line in _changed_by_hand(source)] == []


@pytest.mark.parametrize("change", ["(target / 'wal' / x).rename(aside)", "aside.rename(target / x)", "(target / f'wal/{x}').unlink()",
                                    "shutil.rmtree(target / 'base')", "os.remove(target / x)", "(target / x).write_bytes(b'')"])
def test_a_change_by_hand_is_seen(change) -> None:
    used = "env = {'BACKUP_TARGET_DIR': str(target)}\n"
    assert _changed_by_hand(used + change) == [2]
    assert _changed_by_hand(change) == [] == _changed_by_hand(used + "(target / x).read_bytes(); target.mkdir()")


def test_the_realinfra_tier_sets_what_the_opt_in_folders_wait_for(monkeypatch) -> None:
    for name in ("SOLACE_RUN_DOCKER_TESTS", "SOLACE_REQUIRE_REALINFRA"):
        monkeypatch.delenv(name, raising=False)
    waiting = {c.parent.relative_to(ROOT).as_posix() for c in (ROOT / "tests").glob("*/conftest.py")
               if "SOLACE_RUN_DOCKER_TESTS" in c.read_text(encoding="utf-8")}
    assert waiting and waiting <= set(tier_paths("realinfra"))
    assert child_env("realinfra", profile=None, require_realinfra=False).get("SOLACE_RUN_DOCKER_TESTS") == "1"
    # the unit tier starts no containers of these folders
    assert "SOLACE_RUN_DOCKER_TESTS" not in child_env("unit", profile=None, require_realinfra=False)


def test_the_realinfra_tier_does_not_take_the_suites_of_the_whole_stack() -> None:
    assert not [p for p in tier_paths("realinfra") if p.startswith("tests/e2e")]
