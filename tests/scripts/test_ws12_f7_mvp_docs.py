"""WS-12.F7: the issue register and the tracker are rendered from what is done (AUD-WS-10-8, AUD-WS-04-4).

Every row of the register said "open" while the tracker said that 347 of 351 entries were fixed, and no command rendered it.
"""
from __future__ import annotations

import importlib.util
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PLANS = "docs/superpowers/plans/2026-10-18-mvp-remediation"
TOOLS = ("docs/mvp/tools/mvp_docs.py", "docs/mvp/exec-state/tools/mvp_exec.py")
REGISTER = "docs/MVP-ISSUE-REGISTER.md"


def _tool(root: Path):
    spec = importlib.util.spec_from_file_location(f"mvp_docs_{abs(hash(root))}", root / TOOLS[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(root: Path, *args: str) -> None:
    before, sys.argv = sys.argv, ["mvp_docs.py", *args]
    try:
        _tool(root).main()
    finally:
        sys.argv = before


@pytest.fixture
def repo(tmp_path: Path, monkeypatch) -> Path:
    """A copy of the docs, so that no test writes to the real ones."""
    monkeypatch.setenv("MVP_STATE_LOCK", str(tmp_path / "state.lock"))
    root = tmp_path / "repo"
    for rel in (*TOOLS, REGISTER, "docs/mvp/TRACKER.md", "docs/mvp/README.md", "docs/mvp/LOG.md", "docs/mvp/data/tasks.json",
                "docs/mvp/exec-state/ledger/progress.md"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, root / rel)
    shutil.copytree(ROOT / PLANS, root / PLANS)
    shutil.copytree(ROOT / "docs/mvp/exec-state/reports", root / "docs/mvp/exec-state/reports")
    return root


def _rows(root: Path) -> dict[str, tuple[list[str], str]]:
    """Section 3 of the register: id -> its plan tasks and its status."""
    text = (root / REGISTER).read_text(encoding="utf-8").split("\n## 3. Register", 1)[1].split("\n## 4. ", 1)[0]
    rows = {}
    for line in text.splitlines():
        if re.match(r"\| MVP-\d{3} \|", line):
            cells = [cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
            rows[cells[0]] = re.findall(r"WS-\d{2}\.[A-Za-z0-9]+", cells[-2]), cells[-1]
    return rows


def test_every_status_of_the_register_follows_from_the_tracker():
    done = {task for task, row in _tool(ROOT).read_rows().items() if row["status"] == "done"}
    rows = _rows(ROOT)
    assert len(rows) == 362
    wrong = {}
    for entry, (tasks, status) in rows.items():
        finished = [task for task in tasks if task in done]
        expected = ("open" if not finished else "fixed" if len(finished) == len(tasks)
                    else f"partly fixed ({len(finished)} of {len(tasks)} tasks done)")
        if status != expected:
            wrong[entry] = (status, expected)
    assert wrong == {}


def test_the_summary_of_the_register_counts_its_rows():
    text = (ROOT / REGISTER).read_text(encoding="utf-8")
    statuses = [status for _, status in _rows(ROOT).values()]
    counted = {name: int(re.search(rf"^\| {name} \|.*\| (\d+) \|$", text, re.M).group(1))
               for name in ("listed", "fixed", "partly fixed", "open")}
    assert counted == {"listed": 362, "fixed": statuses.count("fixed"), "open": statuses.count("open"),
                       "partly fixed": sum(status.startswith("partly") for status in statuses)}
    assert "total open" not in text and "no code has changed since the review" not in text


def test_a_task_that_changes_changes_the_register_with_the_same_command(repo):
    entry, (tasks, status) = next((k, v) for k, v in _rows(repo).items() if v[1] == "fixed" and len(v[0]) == 2)
    _run(repo, "set", tasks[0], "fixing")
    assert _rows(repo)[entry][1] == "partly fixed (1 of 2 tasks done)"
    _run(repo, "set", tasks[1], "todo")
    assert _rows(repo)[entry][1] == "open"
    for task in tasks:
        _run(repo, "set", task, "done")
    assert _rows(repo)[entry][1] == "fixed"
    assert (repo / REGISTER).read_bytes() == (ROOT / REGISTER).read_bytes()


def test_the_check_reports_a_register_that_is_out_of_date(repo, capsys):
    path = repo / REGISTER
    path.write_text(re.sub(r"(?m)^(\| MVP-\d{3} \|.*)\| fixed \|$", r"\1| open |", path.read_text(encoding="utf-8"), count=1),
                    encoding="utf-8")
    with pytest.raises(SystemExit) as end:
        _run(repo, "check")
    assert end.value.code == 1 and re.search(r"register out of date: \['MVP-\d{3}'\]", capsys.readouterr().out)
    _run(repo, "register")
    with pytest.raises(SystemExit) as end:
        _run(repo, "check")
    assert end.value.code == 0 and "register out of date: none" in capsys.readouterr().out


def test_the_tools_work_without_a_register(repo):
    (repo / REGISTER).unlink()
    _run(repo, "refresh")
    assert not (repo / REGISTER).exists()


def test_the_three_follow_ups_of_the_runtime_have_a_row():
    rows = _tool(ROOT).read_rows()
    assert {rows[task]["status"] for task in ("WS-04.F3", "WS-04.F4", "WS-04.F5")} == {"done"}
    assert all(rows[task]["notes"] for task in ("WS-04.F3", "WS-04.F4", "WS-04.F5"))


def test_a_build_lists_every_other_follow_up_of_the_ledger(repo):
    """After W0 nearly no follow-up task got a plan section. They are listed once, from the ledger and the reports."""
    title = "\n## Follow-up tasks outside the plans\n"
    assert title in (ROOT / "docs/mvp/TRACKER.md").read_text(encoding="utf-8")
    ledger = repo / "docs/mvp/exec-state/ledger/progress.md"
    ledger.write_text(ledger.read_text(encoding="utf-8") + "- 2026-12-29T00:00:00 WS-99.F1 started\n", encoding="utf-8")
    _run(repo, "build")
    tool = _tool(repo)
    named = set(re.findall(r"\bWS-\d{2}\.F\d+\b", ledger.read_text(encoding="utf-8"))) - set(tool.parse_plans())
    text = (repo / "docs/mvp/TRACKER.md").read_text(encoding="utf-8").split(title, 1)[1]
    assert len(named) > 70 and named <= set(re.findall(r"^- \[?(WS-\d{2}\.F\d+)", text, re.M))
    assert "- WS-99.F1: no report" in text
    for target in re.findall(r"\]\((exec-state/reports/[^)]+)\)", text):
        assert (repo / "docs/mvp" / target).is_file(), target
    assert not named & set(tool.read_rows()), "a bullet must not be read as a row"
    built = (repo / "docs/mvp/TRACKER.md").read_bytes()
    _run(repo, "build")
    assert (repo / "docs/mvp/TRACKER.md").read_bytes() == built
