"""The state lock of W1 Step 0 (plan W1-next-steps 2.1, ruling R-34).

mvp_docs.py and mvp_exec.py take one cross-process lock (D:/tmp/mvp-exec/state.lock by default) around every write to
TRACKER.md, README.md, progress.md, handoffs.md and snapshots.log, so a bookkeeper, a checkpoint and a Step 1 close
that run at the same time lose no row. Every test works on a temporary copy of the tools and the docs: the tools resolve
their state files from their own location, so a copy never touches the real tracker or ledger. MVP_STATE_LOCK points
the lock at a temporary file too, so these tests never wait on (or block) a real run.
"""
from __future__ import annotations

import importlib.util
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS_TOOL = Path("docs/mvp/tools/mvp_docs.py")
EXEC_TOOL = Path("docs/mvp/exec-state/tools/mvp_exec.py")
PLANS = Path("docs/superpowers/plans/2026-10-18-mvp-remediation")
STATE = Path("docs/mvp/exec-state")
PROGRESS_SEED = "# Progress ledger (test copy)\n\n- 2026-01-01T00:00:00 seed line\n"
HANDOFFS_SEED = "# Pending hand-offs (test copy)\n\n## Open, with the owning task\n\n- [ ] WS-00.1: seed item\n"

# One child script plays every role, so each test spawns real separate processes. The tool module is loaded before
# the start signal, and all children wait on one "go" file, so their read-modify-write windows overlap.
CHILD = r'''
import importlib.util, os, sys, time
role, tool, ready, go, *args = sys.argv[1:]
spec = importlib.util.spec_from_file_location("tool_under_test", tool)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if role == "hold":
    with mod.state_lock("test holder"):
        with open(ready, "w") as f:
            f.write(str(os.getpid()))
        time.sleep(float(args[0]))
    sys.exit(0)
if role == "probe":
    try:
        with mod.state_lock("test probe", timeout=float(args[0])):
            print("free")
    except mod.StateLockTimeout:
        print("busy")
    sys.exit(0)
with open(ready, "w") as f:
    f.write(str(os.getpid()))
deadline = time.monotonic() + 60
while not os.path.exists(go):
    if time.monotonic() > deadline:
        sys.exit("no go signal")
    time.sleep(0.0005)
if role == "docs":
    sys.argv = [tool, *args]
    mod.main()
else:  # "exec": run one mvp_exec command `count` times
    count, cmd, text = int(args[0]), args[1], args[2]
    for j in range(count):
        rc = mod.main([cmd, f"{text} {j}"])
        if rc:
            sys.exit(rc)
'''


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Copy:
    """A temporary repo layout with copies of the two tools, the tracker, the README, the plans and seeded ledgers."""

    def __init__(self, base: Path):
        self.root = base / "repo"
        for rel in (DOCS_TOOL, EXEC_TOOL, Path("docs/mvp/TRACKER.md"), Path("docs/mvp/README.md"),
                    Path("docs/mvp/data/tasks.json")):
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, self.root / rel)
        # The live tracker has hardly a todo row left once the program is nearly done; the tests need eight.
        tracker = self.root / "docs/mvp/TRACKER.md"
        text = tracker.read_text(encoding="utf-8")
        tracker.write_bytes(re.sub(r"(?m)^(\| \[?WS-.*\| )`done`( \|[^|\n]*\|)$", r"\1`todo`\2", text, count=20).encode())
        shutil.copytree(ROOT / PLANS, self.root / PLANS)
        (self.root / STATE / "ledger").mkdir(parents=True, exist_ok=True)
        self.progress.write_text(PROGRESS_SEED, encoding="utf-8", newline="\n")
        self.handoffs.write_text(HANDOFFS_SEED, encoding="utf-8", newline="\n")
        self.docs_tool = self.root / DOCS_TOOL
        self.exec_tool = self.root / EXEC_TOOL
        self.child = base / "child.py"
        self.child.write_text(CHILD, encoding="utf-8")
        self.signals = base / "signals"
        self.signals.mkdir()

    tracker = property(lambda self: self.root / "docs/mvp/TRACKER.md")
    readme = property(lambda self: self.root / "docs/mvp/README.md")
    progress = property(lambda self: self.root / STATE / "ledger/progress.md")
    handoffs = property(lambda self: self.root / STATE / "ledger/handoffs.md")
    snapshots = property(lambda self: self.root / STATE / "snapshots/snapshots.log")

    def docs(self):
        return _load(self.docs_tool, f"mvp_docs_copy_{id(self)}")

    def exec(self):
        return _load(self.exec_tool, f"mvp_exec_copy_{id(self)}")


@pytest.fixture
def lock_file(tmp_path: Path, monkeypatch) -> Path:
    path = tmp_path / "lock" / "state.lock"
    monkeypatch.setenv("MVP_STATE_LOCK", str(path))
    monkeypatch.delenv("MVP_STATE_LOCK_TIMEOUT", raising=False)
    return path


@pytest.fixture
def copy(tmp_path: Path, lock_file: Path) -> Copy:
    return Copy(tmp_path)


def _env(**extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env.update(extra)
    return env


def _run_together(copy: Copy, jobs: list[tuple[str, Path, list[str]]],
                  timeout: float = 180) -> list[subprocess.CompletedProcess]:
    """Start every job as a separate process, release them at once, and return their results."""
    procs, results = [], []
    for i, (role, tool, args) in enumerate(jobs):
        ready = copy.signals / f"ready-{time.monotonic_ns()}-{i}"
        procs.append((ready, subprocess.Popen(
            [sys.executable, str(copy.child), role, str(tool), str(ready), str(copy.signals / "go"), *args],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=_env())))
    deadline = time.monotonic() + 60
    try:
        for ready, proc in procs:
            while not ready.exists():
                assert proc.poll() is None, f"child died before the start signal: {proc.communicate()[1][-2000:]}"
                assert time.monotonic() < deadline, "children never got ready"
                time.sleep(0.01)
        (copy.signals / "go").write_text("go", encoding="ascii")
        for _, proc in procs:
            out, err = proc.communicate(timeout=timeout)
            results.append(subprocess.CompletedProcess(proc.args, proc.returncode, out, err))
    finally:
        for _, proc in procs:
            if proc.poll() is None:
                proc.kill()
        (copy.signals / "go").unlink(missing_ok=True)
    return results


class Holder:
    """A separate process that takes the state lock through mvp_exec.py and holds it."""

    def __init__(self, copy: Copy, seconds: float):
        self.ready = copy.signals / f"holder-{time.monotonic_ns()}"
        self.proc = subprocess.Popen(
            [sys.executable, str(copy.child), "hold", str(copy.exec_tool), str(self.ready), "-", str(seconds)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=_env())
        deadline = time.monotonic() + 60
        while not (self.ready.exists() and self.ready.read_text()):
            assert self.proc.poll() is None, f"holder died: {self.proc.communicate()[1][-2000:]}"
            assert time.monotonic() < deadline, "holder never took the lock"
            time.sleep(0.01)
        # On Windows a venv python.exe is a launcher, so the interpreter that holds the lock has its own pid.
        self.pid = int(self.ready.read_text())

    def kill(self) -> None:
        if self.proc.poll() is None:
            try:
                os.kill(self.pid, getattr(signal, "SIGKILL", signal.SIGTERM))  # TerminateProcess on Windows
            except OSError:
                pass
            self.proc.kill()
        self.proc.communicate(timeout=60)


def _probe(copy: Copy, timeout: float = 0.3) -> str:
    out = subprocess.run([sys.executable, str(copy.child), "probe", str(copy.exec_tool), "-", "-", str(timeout)],
                         capture_output=True, text=True, env=_env(), timeout=60)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.strip()


def _todo_rows(copy: Copy, count: int) -> list[str]:
    rows = copy.docs().read_rows()
    ids = [task for task, row in rows.items() if row["status"] == "todo"][:count]
    assert len(ids) == count, "the tracker copy has too few todo rows for this test"
    return ids


def _summary_is_current(copy: Copy) -> None:
    """TRACKER's and README's count blocks must match the rows as they finally stand (no stale last writer)."""
    docs = copy.docs()
    status = {k: v["status"] for k, v in docs.read_rows().items()}
    block, counts = docs.summary(docs.tasks_from_tracker(), status)
    assert block in copy.tracker.read_text(encoding="utf-8")
    by = counts["by"]
    assert f"deferred {by.get('deferred', 0)})" in copy.readme.read_text(encoding="utf-8")


# --- the RED cases named by the task: concurrent writers lose nothing ------------------------------------------------

@pytest.mark.parametrize(("procs", "rounds"), [(2, 4), (6, 1)])
def test_concurrent_set_calls_lose_no_row(copy, procs, rounds):
    before = copy.docs().read_rows()
    targets = _todo_rows(copy, procs * rounds)
    for r in range(rounds):
        batch = targets[r * procs:(r + 1) * procs]
        done = _run_together(copy, [("docs", copy.docs_tool, ["set", task, "deferred", "--note", f"lock test {task}"])
                                    for task in batch])
        assert [p.returncode for p in done] == [0] * procs, [p.stderr[-2000:] for p in done]
    after = copy.docs().read_rows()
    assert set(after) == set(before), "a tracker row disappeared"
    lost = [task for task in targets if (after[task]["status"], after[task]["notes"]) != ("deferred", f"lock test {task}")]
    assert lost == [], f"{len(lost)} of {len(targets)} concurrent updates were lost: {lost}"
    changed = [task for task in set(before) - set(targets) if after[task]["cells"] != before[task]["cells"]]
    assert changed == [], f"rows that no call named were changed: {changed}"
    _summary_is_current(copy)


def test_concurrent_ledger_appends_lose_no_line(copy):
    count = 150
    done = _run_together(copy, [("exec", copy.exec_tool, [str(count), "ledger", f"Ruling: proc {i} line"])
                                for i in range(2)])
    assert [p.returncode for p in done] == [0, 0], [p.stderr[-2000:] for p in done]
    text = copy.progress.read_text(encoding="utf-8")
    assert text.startswith(PROGRESS_SEED)
    lines = text[len(PROGRESS_SEED):].splitlines()
    pattern = re.compile(r"^- \d{4}-\d\d-\d\dT\d\d:\d\d:\d\d Ruling: proc ([01]) line (\d+)$")
    assert all(pattern.match(line) for line in lines), [line for line in lines if not pattern.match(line)][:5]
    seen = sorted((int(m.group(1)), int(m.group(2))) for m in map(pattern.match, lines))
    assert seen == [(i, j) for i in range(2) for j in range(count)], "ledger lines were lost or duplicated"


def test_concurrent_handoff_appends_lose_no_item(copy):
    count = 60
    done = _run_together(copy, [("exec", copy.exec_tool, [str(count), "handoff", f"WS-99.{i} (from the lock test): item"])
                                for i in range(2)])
    assert [p.returncode for p in done] == [0, 0], [p.stderr[-2000:] for p in done]
    text = copy.handoffs.read_text(encoding="utf-8")
    assert text.startswith(HANDOFFS_SEED) and text.endswith("\n")
    added = text[len(HANDOFFS_SEED):].splitlines()
    expected = sorted(f"- [ ] WS-99.{i} (from the lock test): item {j}" for i in range(2) for j in range(count))
    assert sorted(added) == expected


# --- the lock itself -------------------------------------------------------------------------------------------------

def test_both_tools_share_one_lock_and_a_writer_waits_for_the_holder(copy, lock_file):
    task = _todo_rows(copy, 1)[0]
    holder = Holder(copy, seconds=1.5)  # mvp_exec.py holds it; mvp_docs.py must wait for it
    try:
        start = time.monotonic()
        out = subprocess.run([sys.executable, str(copy.docs_tool), "set", task, "deferred"], capture_output=True,
                             text=True, env=_env(), timeout=120)
        waited = time.monotonic() - start
    finally:
        holder.kill()
    assert out.returncode == 0, out.stderr[-2000:]
    assert waited >= 1.0, f"set did not wait for the holder ({waited:.2f} s)"
    assert copy.docs().read_rows()[task]["status"] == "deferred"
    assert lock_file.exists()


def test_a_live_holder_makes_every_writer_fail_closed_after_the_timeout(copy):
    task = _todo_rows(copy, 1)[0]
    watched = [copy.tracker, copy.readme, copy.progress, copy.handoffs]
    before = {p: p.read_bytes() for p in watched}
    holder = Holder(copy, seconds=120)
    try:
        env = _env(MVP_STATE_LOCK_TIMEOUT="0.5")
        calls = [[str(copy.docs_tool), "set", task, "deferred"], [str(copy.docs_tool), "refresh"],
                 [str(copy.exec_tool), "ledger", "Ruling: must not land"],
                 [str(copy.exec_tool), "handoff", "WS-99.9: must not land"],
                 [str(copy.exec_tool), "checkpoint", "must-not-land"]]
        results = [subprocess.run([sys.executable, *call], capture_output=True, text=True, env=env, timeout=120)
                   for call in calls]
    finally:
        holder.kill()
    for call, out in zip(calls, results):
        assert out.returncode != 0, f"{call[1:]} wrote while the lock was held"
        assert "state lock" in out.stderr and f"pid={holder.pid}" in out.stderr, (call[1:], out.stderr[-2000:])
    assert {p: p.read_bytes() for p in watched} == before
    assert not copy.snapshots.exists()


def test_a_lock_left_by_a_killed_holder_does_not_block(copy):
    task = _todo_rows(copy, 1)[0]
    holder = Holder(copy, seconds=120)
    assert _probe(copy) == "busy"
    holder.kill()  # a crashed run: the process dies while it holds the lock
    start = time.monotonic()
    out = subprocess.run([sys.executable, str(copy.docs_tool), "set", task, "deferred"], capture_output=True,
                         text=True, env=_env(MVP_STATE_LOCK_TIMEOUT="20"), timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert time.monotonic() - start < 15
    assert _probe(copy) == "free"


def test_checkpoint_holds_the_lock_while_it_builds_the_tree_and_logs_it(copy, monkeypatch):
    tool = copy.exec()
    seen = []

    def fake_git(*args, env=None):
        seen.append((args[0] if args[0] != "-c" else args[2], _probe(copy)))
        return "f" * 40 + "\n" if "write-tree" in args else ""

    monkeypatch.setattr(tool, "_git", fake_git)
    assert tool.checkpoint("S0-lock:test") == "f" * 40
    assert seen == [("read-tree", "busy"), ("add", "busy"), ("write-tree", "busy")]
    assert copy.snapshots.read_text(encoding="utf-8").endswith("\tS0-lock:test\t" + "f" * 40 + "\n")
    assert _probe(copy) == "free"


def test_the_lock_is_reentrant_within_one_process(copy):
    tool = copy.exec()
    with tool.state_lock("outer", timeout=1):
        with tool.state_lock("inner", timeout=0.2):
            tool.ledger("Ruling: nested write")
        assert _probe(copy) == "busy"
    assert _probe(copy) == "free"
    assert copy.progress.read_text(encoding="utf-8").endswith(" Ruling: nested write\n")


def test_a_lock_path_that_names_a_real_file_is_refused(copy):
    """A mistaken MVP_STATE_LOCK must not let the holder's note overwrite bytes of the file it names."""
    before = copy.tracker.read_bytes()
    out = subprocess.run([sys.executable, str(copy.exec_tool), "ledger", "Ruling: must not land"], capture_output=True,
                         text=True, env=_env(MVP_STATE_LOCK=str(copy.tracker)), timeout=60)
    assert out.returncode != 0
    assert "not a state lock file" in out.stderr
    assert copy.tracker.read_bytes() == before
    assert copy.progress.read_text(encoding="utf-8") == PROGRESS_SEED


def test_default_lock_path_and_the_override(copy, monkeypatch, tmp_path):
    tool = copy.exec()
    monkeypatch.delenv("MVP_STATE_LOCK")
    if os.name == "nt":
        assert tool.state_lock_path() == Path("D:/tmp/mvp-exec/state.lock")
    else:
        assert tool.state_lock_path().parts[-2:] == ("mvp-exec", "state.lock")
    monkeypatch.setenv("MVP_STATE_LOCK", str(tmp_path / "other.lock"))
    assert tool.state_lock_path() == tmp_path / "other.lock"
