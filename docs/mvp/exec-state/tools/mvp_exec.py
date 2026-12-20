"""Cross-platform execution tools for the MVP remediation program.

They replace the Windows PowerShell scripts (checkpoint.ps1, review-package.ps1, extract-brief.ps1)
and the D:\\tmp workspace. Paths are relative to the repository, so the tools work locally and in a
Claude Code cloud session (Ubuntu).

    python docs/mvp/exec-state/tools/mvp_exec.py checkpoint <label>
    python docs/mvp/exec-state/tools/mvp_exec.py review-package <base> <head> <name> [path ...]
    python docs/mvp/exec-state/tools/mvp_exec.py extract-brief <task>
    python docs/mvp/exec-state/tools/mvp_exec.py ledger "<line>"
    python docs/mvp/exec-state/tools/mvp_exec.py handoff "<line>"

`checkpoint` writes a tree id from a temporary index (all tracked and untracked, non-ignored files),
without touching the real index or making a commit. In a cloud session a git commit on the working
branch is the normal checkpoint; the tree id is still logged so reviews can diff tree to tree.
`handoff` appends an open item (`- [ ] <line>`) at the end of ledger/handoffs.md.

State lock (W1 ruling R-34): `checkpoint`, `ledger`, `handoff` and every write of mvp_docs.py (TRACKER.md,
README.md) take one cross-process lock: D:/tmp/mvp-exec/state.lock on Windows, <tmp>/mvp-exec/state.lock
elsewhere, or the path in MVP_STATE_LOCK. It is an OS file lock, so the OS drops it the moment its holder
dies: a crashed run never leaves a stale lock behind. A writer that cannot get it within
MVP_STATE_LOCK_TIMEOUT seconds (default 120) writes nothing, names the live holder and exits 1. A
checkpoint holds the lock while it builds its tree, so a tree never holds a half-written tracker.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import errno
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
STATE = REPO / "docs" / "mvp" / "exec-state"
PLAN_DIR = REPO / "docs" / "superpowers" / "plans" / "2026-10-18-mvp-remediation"
LOCK_ENV = "MVP_STATE_LOCK"
LOCK_TIMEOUT_ENV = "MVP_STATE_LOCK_TIMEOUT"
LOCK_TIMEOUT = 120.0  # seconds; a checkpoint, the longest holder, takes about one
_NOTE_BYTES = 256  # the holder's note, after the locked byte 0; diagnostics only
_BUSY = {errno.EACCES, errno.EAGAIN, errno.EDEADLK}  # EDEADLOCK is EDEADLK on Windows


class StateLockTimeout(RuntimeError):
    """A live process held the state lock past the timeout. The caller has written nothing."""


if os.name == "nt":
    import msvcrt

    def _try_lock(fd: int) -> bool:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if exc.errno in _BUSY:
                return False
            raise
        return True

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _try_lock(fd: int) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in _BUSY:
                return False
            raise
        return True

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


_threads = threading.RLock()
_depth = 0


def state_lock_path() -> Path:
    override = os.environ.get(LOCK_ENV, "").strip()
    if override:
        return Path(override)
    if os.name == "nt":
        return Path("D:/tmp/mvp-exec/state.lock")
    return Path(tempfile.gettempdir()) / "mvp-exec" / "state.lock"


def _lock_timeout() -> float:
    raw = os.environ.get(LOCK_TIMEOUT_ENV, "").strip()
    if not raw:
        return LOCK_TIMEOUT
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise SystemExit(f"{LOCK_TIMEOUT_ENV} must be a finite number of seconds, not {raw!r}")
    return max(value, 0.0)


def _holder(fd: int) -> str:
    try:
        os.lseek(fd, 1, os.SEEK_SET)
        note = os.read(fd, _NOTE_BYTES).decode("utf-8", "replace").strip(" \x00\r\n")
    except OSError:
        note = ""
    return note or "an unnamed holder"


def _set_note(fd: int, note: str) -> None:
    try:
        os.lseek(fd, 1, os.SEEK_SET)
        os.write(fd, note.encode("utf-8", "replace")[:_NOTE_BYTES].ljust(_NOTE_BYTES))
    except OSError:
        pass  # the note only names the holder in a waiter's error


def _acquire(label: str, wait: float) -> int:
    path = state_lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o666)
    size = os.fstat(fd).st_size
    if size > 1 + _NOTE_BYTES:  # the holder's note would overwrite part of a real file
        os.close(fd)
        raise SystemExit(f"{path} is not a state lock file ({size} bytes); check {LOCK_ENV}")
    deadline = time.monotonic() + wait
    try:
        while not _try_lock(fd):
            if time.monotonic() >= deadline:
                raise StateLockTimeout(f"state lock {path} is still held by {_holder(fd)} after {wait:g} s; "
                                       "nothing was written (a dead holder releases it at once, so this one is alive)")
            time.sleep(0.05)
    except BaseException:
        os.close(fd)
        raise
    _set_note(fd, f"pid={os.getpid()} since={_now()} {label}")
    return fd


def _release(fd: int) -> None:
    _set_note(fd, "")
    try:
        _unlock(fd)
    finally:
        os.close(fd)


@contextlib.contextmanager
def state_lock(label: str = "", timeout: float | None = None) -> Iterator[None]:
    """Hold the cross-process state lock; re-entrant within one process."""
    global _depth
    wait = _lock_timeout() if timeout is None else max(timeout, 0.0)
    if not (_threads.acquire(True, wait) if wait > 0 else _threads.acquire(False)):
        raise StateLockTimeout(f"state lock is still held by another thread of pid={os.getpid()} after {wait:g} s")
    try:
        if _depth:
            _depth += 1
            try:
                yield
            finally:
                _depth -= 1
            return
        fd = _acquire(label, wait)
        _depth = 1
        try:
            yield
        finally:
            _depth = 0
            _release(fd)
    finally:
        _threads.release()


def _git(*args: str, env: dict | None = None) -> str:
    out = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, env=env,
                         encoding="utf-8", errors="replace")
    if out.returncode != 0:
        raise SystemExit(f"git {' '.join(args[:2])} failed: {out.stderr.strip()[:400]}")
    return out.stdout


def _now() -> str:
    return _dt.datetime.now().replace(microsecond=0).isoformat()


def checkpoint(label: str) -> str:
    snaps = STATE / "snapshots"
    with state_lock(f"mvp_exec checkpoint {label}"):
        snaps.mkdir(parents=True, exist_ok=True)
        idx = Path(tempfile.gettempdir()) / f"mvp-index-{uuid.uuid4().hex}"
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env["GIT_INDEX_FILE"] = str(idx)
        try:
            _git("read-tree", "HEAD", env=env)
            _git("-c", "core.safecrlf=false", "add", "-A", env=env)
            tree = _git("write-tree", env=env).strip()
        finally:
            idx.unlink(missing_ok=True)
        with open(snaps / "snapshots.log", "a", encoding="utf-8") as f:
            f.write(f"{_now()}\t{label}\t{tree}\n")
    return tree


def review_package(base: str, head: str, name: str, paths: list[str]) -> Path:
    out_dir = STATE / "reviews"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}-{_dt.datetime.now():%Y%m%d-%H%M%S}.diff.md"
    scope = ["--", *paths] if paths else []
    all_changed = _git("diff", "--name-status", base, head)
    stat = _git("diff", "--stat", base, head, *scope)
    diff = _git("diff", "-U10", base, head, *scope)
    declared = ", ".join(paths) if paths else "(whole tree)"
    out.write_text(
        f"# Review package: {name}\n\nBase tree: {base}\nHead tree: {head}\nDeclared paths: {declared}\n\n"
        f"## All changed paths (whole tree, includes other lanes)\n```\n{all_changed}```\n\n"
        f"## Stat (declared paths)\n```\n{stat}```\n\n## Diff (declared paths)\n```diff\n{diff}```\n",
        encoding="utf-8")
    return out


def extract_brief(task: str) -> Path:
    ws = task.split(".")[0]
    files = sorted(PLAN_DIR.glob(f"{ws}-*.md"))
    if not files:
        raise SystemExit(f"No plan file for {ws} in {PLAN_DIR}")
    lines = files[0].read_text(encoding="utf-8").splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith(f"### Task {task}:")), -1)
    if start < 0:
        raise SystemExit(f"Task {task} not found in {files[0].name}")
    end = next((j for j in range(start + 1, len(lines))
                if lines[j].startswith("### Task ") or lines[j].startswith("## ")), len(lines))
    out_dir = STATE / "briefs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{task}-brief.md"
    out.write_text("\n".join([f"<!-- brief extracted from {files[0].name} -->", *lines[start:end]]) + "\n",
                   encoding="utf-8")
    return out


def ledger(line: str) -> None:
    with state_lock("mvp_exec ledger"):
        with open(STATE / "ledger" / "progress.md", "a", encoding="utf-8") as f:
            f.write(f"- {_now()} {line}\n")


def handoff(line: str) -> None:
    path = STATE / "ledger" / "handoffs.md"
    with state_lock("mvp_exec handoff"):
        ends_open = path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n")
        with open(path, "a", encoding="utf-8") as f:
            f.write(("\n" if ends_open else "") + f"- [ ] {line}\n")


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    try:
        if cmd == "checkpoint" and len(rest) == 1:
            print(checkpoint(rest[0]))
        elif cmd == "review-package" and len(rest) >= 3:
            print(review_package(rest[0], rest[1], rest[2], rest[3:]))
        elif cmd == "extract-brief" and len(rest) == 1:
            print(extract_brief(rest[0]))
        elif cmd == "ledger" and len(rest) == 1:
            ledger(rest[0])
        elif cmd == "handoff" and len(rest) == 1:
            handoff(rest[0])
        else:
            print(__doc__)
            return 2
    except StateLockTimeout as exc:
        print(f"mvp_exec {cmd}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
