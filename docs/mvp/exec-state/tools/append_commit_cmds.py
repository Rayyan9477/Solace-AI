"""Write the owner's commit script for one workflow run (plan W1-next-steps 2.1 "append_commit_cmds.py" and
"Script guards", and 2.2; decisions D21, D22 and D23). No agent makes a git write: the owner runs the script.

    python docs/mvp/exec-state/tools/append_commit_cmds.py [--out-dir DIR] [--parse-check] <task.json | ->
    python docs/mvp/exec-state/tools/append_commit_cmds.py [--out-dir DIR] --close <run_id>

The bookkeeper calls it once per finished task with one JSON object (a file, or - for stdin):

    {"run_id", "task_id", "title", "status", "files", "baseline_dirty", "recorded_branch", "recorded_head"}
    optional "new_branch": the branch the script creates when recorded_branch is main (default w1-crisis-path-2, D2)

The run lives in <out>/<run_id>-commit-state.json. Every call rewrites <out>/<run_id>-commit-commands.ps1 from it, so
the script holds one block per task in finishing order; a task sent again is updated in place. <out> is --out-dir,
else MVP_WF_DIR, else D:/tmp/mvp-exec/wf on Windows (<tmp>/mvp-exec/wf elsewhere). The phase close runs --close
last: it re-renders with fresh stamps and parse-checks the script with PowerShell's own parser. Each call prints a
JSON result: files_listed, shared, not_dirty, refused, baseline_warnings, unowned_dirty, script and parse_ok.

The tool:
- lists the paths that differ from HEAD plus the untracked files, from one `git status --porcelain=v1 -z
  --untracked-files=all --no-renames` (its untracked part is the `git ls-files --others --exclude-standard` set). A
  task's files are its declared paths found there; declared paths with no change are reported as not_dirty. Declared
  paths are exact files: a directory entry is refused.
- gives each file to the first task that lists it, which commits all of its edits (D22). Later tasks get
  "# shared with <id>", and the header's shared-files table names every editor.
- writes a WARNING block when a task's file was already dirty at the run's preflight (baseline_dirty, D23), when the
  state block commits a baseline-dirty file, when a shared file crosses a held-back task, and for every refusal.
- refuses, and never reads, .env*, *.pem, *.key and *secret* (any path component, any case). It also refuses names
  that PowerShell 5.1 cannot pass to git intact (control or format characters, double quotes, bytes that are not
  UTF-8) and unmerged paths. A refused path is never put in a git add.
- stamps every task file with its blob id (`git hash-object`, the id `git add` would store), or "deleted".
- calls git with read-only verbs only (status, rev-parse, and hash-object with no option), always with
  --no-optional-locks, so it writes no index, object or ref. It holds the state lock of mvp_exec.py over each call.

The script (Windows PowerShell 5.1: powershell -ExecutionPolicy Bypass -File <script> [-CommitBlocked] [-Trailer x]):
- prints the WARNING blocks;
- stops before its first write unless git's top level is the recorded repo, HEAD is on a branch, the recorded HEAD
  is an ancestor of HEAD, the branch is the run's branch (or main, when the run was recorded on main), no commit
  message or trailer ends in a backslash, nothing outside its files is staged (Assert-OnlyStaged), and every stamp
  still matches (Assert-Files, naming the file);
- stops at any git that cannot start (not found, or a command line over the Windows limit): the exit code is reset
  before each call, so a stale 0 never passes;
- when the run was recorded on main, creates the run's branch first (git switch -c <name>; it stops if the branch
  already exists) and never commits on main or master;
- per task: git add -- <files>; Assert-OnlyStaged; git commit -m <message> -- <files>, for the files with a diff
  left. Tasks that are not done are held back unless -CommitBlocked (default off, D21);
- last, the state block: tracker, README, LOG, ledger, snapshots.log, reports and reviews. They carry no stamps:
  other runs append to them under the state lock.

Exit codes: 0 done; 1 the tool failed (git, the lock, or the script did not parse); 2 usage or input refused
(nothing written).
"""
from __future__ import annotations

import datetime as _dt
import fnmatch
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unicodedata
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
EXEC_TOOL = Path(__file__).resolve().with_name("mvp_exec.py")
WF_DIR_ENV = "MVP_WF_DIR"
READ_ONLY_VERBS = frozenset({"status", "rev-parse", "hash-object"})
SECRET_GLOBS = (".env*", "*.pem", "*.key", "*secret*")
STATUSES = ("todo", "in-progress", "review", "fixing", "done", "blocked", "deferred")  # mvp_docs.py
DEFAULT_NEW_BRANCH = "w1-crisis-path-2"  # decision D2
NEVER_COMMIT_ON = ("main", "master")
TRAILER = "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
STATE_PATHS = ("docs/mvp/TRACKER.md", "docs/mvp/README.md", "docs/mvp/LOG.md", "docs/mvp/exec-state/ledger/",
               "docs/mvp/exec-state/snapshots/snapshots.log", "docs/mvp/exec-state/reports/",
               "docs/mvp/exec-state/reviews/")
REQUIRED = ("run_id", "task_id", "title", "status", "files", "baseline_dirty", "recorded_branch", "recorded_head")
OPTIONAL = ("new_branch",)
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
_TASK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_BRANCH = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,99}")
_HEX = re.compile(r"[0-9a-fA-F]{7,64}")
_PS_QUOTES = "'\u2018\u2019\u201a\u201b"  # PowerShell ends a single-quoted string at any of these
_DOUBLE_QUOTES = '"\u201c\u201d\u201e\u201f'
_BAD_CATEGORIES = {"Cc", "Cf", "Zl", "Zp"}
_HASH_BATCH = 100
_WIDTH = 116


class InputRefused(Exception):
    """The call was refused before anything was written."""


class ToolFailed(Exception):
    """git, the state lock or the parse check failed."""


# --- git, read-only ---------------------------------------------------------------------------------------------------

def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run a read-only git verb in `repo` (raw bytes out). Any other verb, and any option of hash-object (such as
    -w or --stdin-paths), is refused before git starts."""
    if not args or args[0] not in READ_ONLY_VERBS:
        raise ToolFailed(f"git verb not allowed: {args[0] if args else '(none)'}")
    if args[0] == "hash-object" and args[1:2] != ("--",):
        raise ToolFailed(f"git hash-object takes no option here: {' '.join(args[1:3])}")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    out = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args], capture_output=True, env=env)
    if check and out.returncode != 0:
        raise ToolFailed(f"git {args[0]} failed: {out.stderr.decode('utf-8', 'replace').strip()[:400]}")
    return out


def dirty_paths(repo: Path) -> dict[str, str]:
    """{path: kind} for every path that differs from HEAD, plus untracked files (kind: modified, new, deleted,
    unmerged). Ignored files are not listed."""
    out = _git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames",
               "--ignore-submodules=all").stdout
    found: dict[str, str] = {}
    for record in out.split(b"\0"):
        if not record:
            continue
        xy, path = record[:2].decode("ascii", "replace"), record[3:].decode("utf-8", "surrogateescape")
        if xy == "??":
            kind = "new"
        elif "U" in xy or xy in ("DD", "AA"):
            kind = "unmerged"
        elif "D" in xy:
            kind = "deleted"
        else:
            kind = "modified"
        found[path] = kind
    return found


def blob_ids(repo: Path, paths: list[str]) -> dict[str, str]:
    """The blob id `git add` would store for each path, or "deleted" for a path with no file."""
    ids = {p: "deleted" for p in paths if not (repo / p).is_file()}
    present = [p for p in paths if p not in ids]
    for i in range(0, len(present), _HASH_BATCH):
        chunk = present[i:i + _HASH_BATCH]
        lines = _git(repo, "hash-object", "--", *chunk).stdout.decode("ascii").split()
        if len(lines) != len(chunk):
            raise ToolFailed(f"git hash-object gave {len(lines)} ids for {len(chunk)} files")
        ids.update(zip(chunk, lines, strict=True))
    return ids


# --- names ------------------------------------------------------------------------------------------------------------

def is_secret_shaped(path: str) -> bool:
    return any(fnmatch.fnmatchcase(part.lower(), glob) for part in path.split("/") for glob in SECRET_GLOBS)


def path_problem(path: str) -> str | None:
    """Why `path` may not go into the script, or None. Name rules only; nothing is read."""
    if any("\udc80" <= ch <= "\udcff" for ch in path):
        return "a name that is not valid UTF-8"
    if any(unicodedata.category(ch) in _BAD_CATEGORIES for ch in path):
        return "a control or format character in the name"
    if any(ch in _DOUBLE_QUOTES for ch in path):
        return "a double-quote character in the name (PowerShell 5.1 mangles it in native arguments)"
    if is_secret_shaped(path):
        return f"a secret-shaped name ({', '.join(SECRET_GLOBS)})"
    return None


def _shown(path: str) -> str:
    """`path` as it may appear in a comment or a message: escaped when it holds a character that could break a line."""
    if any("\udc80" <= ch <= "\udcff" or unicodedata.category(ch) in _BAD_CATEGORIES for ch in path):
        return path.encode("unicode_escape").decode("ascii")
    return path


def ps_quote(text: str) -> str:
    """A PowerShell single-quoted literal of `text`: every single-quote character PowerShell knows is doubled."""
    return "'" + "".join(ch * 2 if ch in _PS_QUOTES else ch for ch in text) + "'"


def clean_title(raw: str) -> str:
    """One line for a commit message: control and format characters become spaces, double quotes (which PowerShell
    5.1 drops from native arguments) become single quotes, whitespace collapses, trailing backslashes go, and it is
    cut at 150 characters. PowerShell 5.1 wraps a native argument that holds a space in double quotes, and a
    trailing backslash would escape that closing quote: git would get the rest of the command line in the message."""
    text = "".join(" " if unicodedata.category(ch) in _BAD_CATEGORIES or "\ud800" <= ch <= "\udfff" else ch
                   for ch in raw)
    text = "".join("'" if ch in _DOUBLE_QUOTES else ch for ch in text)
    text = " ".join(text.split()).rstrip("\\ ")
    return text if len(text) <= 150 else text[:147].rstrip() + "..."


def _valid_branch(name: object) -> bool:
    return (isinstance(name, str) and bool(_BRANCH.fullmatch(name)) and ".." not in name and "//" not in name
            and "/." not in name and not name.endswith(("/", ".", ".lock")) and name != "HEAD")


def _rel(raw: object, roots: tuple[Path, ...], what: str, allow_dir: bool = False) -> str:
    """The repo-relative POSIX form of a declared path, or InputRefused."""
    if not isinstance(raw, str) or not raw.strip() or "\0" in raw:
        raise InputRefused(f"{what}: {raw!r} is not a path")
    text = raw.strip().replace("\\", "/")
    if re.match(r"[A-Za-z]:/", text) or text.startswith("/"):
        for root in roots:
            base = root.as_posix().rstrip("/") + "/"
            if text.casefold().startswith(base.casefold()):
                text = text[len(base):]
                break
        else:
            raise InputRefused(f"{what}: {raw} is outside the repo {roots[0].as_posix()}")
    is_dir = text.endswith("/")
    if is_dir and not allow_dir:
        raise InputRefused(f"{what}: {raw} names a directory; list each file")
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if not parts or ".." in parts or ":" in text:
        raise InputRefused(f"{what}: {raw} is not a path inside the repo")
    return "/".join(parts) + ("/" if is_dir else "")


# --- the input ----------------------------------------------------------------------------------------------------------

def _check_task(task: object, roots: tuple[Path, ...]) -> dict:
    if not isinstance(task, dict):
        raise InputRefused("the input is not a JSON object")
    missing = [k for k in REQUIRED if k not in task]
    if missing:
        raise InputRefused(f"missing keys: {', '.join(missing)}")
    unknown = sorted(set(task) - set(REQUIRED) - set(OPTIONAL))
    if unknown:
        raise InputRefused(f"unknown keys: {', '.join(unknown)} (allowed: {', '.join(REQUIRED + OPTIONAL)})")
    run_id, task_id, status = task["run_id"], task["task_id"], task["status"]
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise InputRefused(f"run_id {run_id!r}: use letters, digits, '.', '_' and '-' (at most 80)")
    if not isinstance(task_id, str) or not _TASK_ID.fullmatch(task_id):
        raise InputRefused(f"task_id {task_id!r}: use letters, digits, '.', '_' and '-' (at most 64)")
    if status not in STATUSES:
        raise InputRefused(f"status {status!r}: one of {', '.join(STATUSES)}")
    title = clean_title(task["title"]) if isinstance(task["title"], str) else ""
    if not title:
        raise InputRefused("title is empty")
    for key in ("files", "baseline_dirty"):
        if not isinstance(task[key], list):
            raise InputRefused(f"{key} must be a list of paths")
    files = list(dict.fromkeys(_rel(p, roots, "files") for p in task["files"]))
    baseline = sorted({_rel(p, roots, "baseline_dirty", allow_dir=True) for p in task["baseline_dirty"]})
    recorded_branch = task["recorded_branch"]
    if not _valid_branch(recorded_branch):
        raise InputRefused(f"recorded_branch {recorded_branch!r} is not a branch name")
    new_branch = task.get("new_branch", DEFAULT_NEW_BRANCH)
    if not _valid_branch(new_branch) or new_branch in NEVER_COMMIT_ON:
        raise InputRefused(f"new_branch {new_branch!r}: a branch name other than {' or '.join(NEVER_COMMIT_ON)}")
    head = task["recorded_head"]
    if not isinstance(head, str) or not _HEX.fullmatch(head):
        raise InputRefused(f"recorded_head {head!r} is not a commit id")
    found = _git(roots[0], "rev-parse", "--verify", "--quiet", f"{head.lower()}^{{commit}}", check=False)
    if found.returncode != 0:
        raise InputRefused(f"recorded_head {head} is not a commit in {roots[0].as_posix()}")
    create_branch = recorded_branch in NEVER_COMMIT_ON
    return {"run_id": run_id, "task_id": task_id, "title": title, "status": status, "files": files,
            "baseline_dirty": baseline, "recorded_branch": recorded_branch,
            "recorded_head": found.stdout.decode("ascii").strip(), "new_branch": new_branch,
            "create_branch": create_branch, "target_branch": new_branch if create_branch else recorded_branch}


def _task_record(spec: dict, dirty: dict[str, str]) -> dict:
    files, refused, not_dirty = [], [], []
    for path in spec["files"]:
        problem = path_problem(path)
        kind = dirty.get(path)
        if problem:
            refused.append({"path": path, "why": problem})
        elif kind is None:
            not_dirty.append(path)
        elif kind == "unmerged":
            refused.append({"path": path, "why": "unmerged (a conflict); resolve it by hand"})
        else:
            files.append({"path": path, "kind": kind})
    return {"task_id": spec["task_id"], "title": spec["title"], "status": spec["status"],
            "declared": spec["files"], "files": sorted(files, key=lambda f: f["path"]),
            "refused": refused, "not_dirty": sorted(not_dirty)}


# --- state and output files ------------------------------------------------------------------------------------------------

def default_out_dir() -> Path:
    override = os.environ.get(WF_DIR_ENV, "").strip()
    if override:
        return Path(override)
    if os.name == "nt":
        return Path("D:/tmp/mvp-exec/wf")
    return Path(tempfile.gettempdir()) / "mvp-exec" / "wf"


def _paths(out: Path, run_id: str) -> tuple[Path, Path]:
    return out / f"{run_id}-commit-state.json", out / f"{run_id}-commit-commands.ps1"


_lock_module = None
_load_lock = threading.Lock()


def _lock_tool():
    """mvp_exec.py, loaded once: it owns the one state lock (W1 ruling R-34)."""
    global _lock_module
    with _load_lock:
        if _lock_module is None:
            spec = importlib.util.spec_from_file_location("mvp_exec_state_lock", EXEC_TOOL)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _lock_module = module
    return _lock_module


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(data)
        for attempt in range(10):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:  # Windows: a reader holds the file open for a moment
                if attempt == 9:
                    raise
                time.sleep(0.2)
    finally:
        tmp.unlink(missing_ok=True)


def _now() -> str:
    return _dt.datetime.now().replace(microsecond=0).isoformat()


def _in(path: str, entries: list[str] | tuple[str, ...]) -> bool:
    return any(path == e or (e.endswith("/") and path.startswith(e)) for e in entries)


# --- rendering ------------------------------------------------------------------------------------------------------------

_FUNCTIONS = r"""
function Stop-Run([string]$Why) {
    Write-Host ''
    Write-Host ('STOP: ' + $Why) -ForegroundColor Red
    Write-Host 'Nothing after this point ran. Commits made before it stay; fix the cause, then run the script again.' -ForegroundColor Red
    exit 1
}

function Invoke-Git {
    # Every git call of this script. Its arguments are quoted strings or variables, so PowerShell hands them to git
    # unchanged ('--' included). A native command's stderr never stops the script; its exit code is checked instead.
    # A git that cannot start (not found, or a command line over the Windows limit of 32767 characters) stops the
    # run. The exit code is set to -1 first, so the 0 of an earlier call can never pass for this one.
    $ErrorActionPreference = 'Continue'
    $global:LASTEXITCODE = -1
    try {
        & git --no-optional-locks --literal-pathspecs -C $Repo @args
    } catch {
        Stop-Run ('git could not start: ' + $_.Exception.Message)
    }
}

function Assert-Ok([string]$What) {
    if ($LASTEXITCODE -ne 0) { Stop-Run ($What + ' failed (exit code ' + $LASTEXITCODE + ')') }
}

function Split-Nul($Out) {
    return @((@($Out) -join "`n") -split "`0" | Where-Object { $_ -ne '' })
}

function Get-Branch {
    $name = (@(Invoke-Git symbolic-ref '--quiet' '--short' HEAD) -join '').Trim()
    if ($LASTEXITCODE -ne 0 -or $name -eq '') { Stop-Run 'HEAD is detached; switch to the run''s branch first' }
    return $name
}

function Assert-NotSecret([string]$Path) {
    foreach ($part in ($Path -split '/')) {
        foreach ($glob in $SecretGlobs) {
            if ($part -like $glob) {
                Stop-Run ('refusing the secret-shaped path ' + $Path + ' (' + ($SecretGlobs -join ', ') + '); commit it by hand only after you check it')
            }
        }
    }
}

function Test-HasDiff([string]$Path) {
    $out = Invoke-Git status '--porcelain=v1' '-z' '--untracked-files=all' '--' $Path
    Assert-Ok ('git status -- ' + $Path)
    return ((@($out) -join '').Length -gt 0)
}

function Get-PendingFiles([string[]]$Files) {
    # The files that still differ from HEAD (or are untracked). A file with no diff left is skipped.
    $pending = New-Object System.Collections.Generic.List[string]
    foreach ($f in $Files) {
        Assert-NotSecret $f
        if (Test-HasDiff $f) { $pending.Add($f) }
    }
    return $pending.ToArray()
}

function Get-BlobHash([string]$Path) {
    $out = Invoke-Git hash-object '--' $Path
    Assert-Ok ('git hash-object -- ' + $Path)
    return (@($out) -join '').Trim()
}

function Assert-Files([string]$Task, [string[]]$Files) {
    # Stops on any file whose blob id changed since the tool stamped it: another run or a person touched it.
    foreach ($f in $Files) {
        Assert-NotSecret $f
        if (-not $Stamps.ContainsKey($f)) { Stop-Run ($f + ' (' + $Task + ') has no stamp; re-run the tool''s --close') }
        $stamp = $Stamps[$f]
        $full = [System.IO.Path]::Combine($Repo, $f)
        if ($stamp -ceq 'deleted') {
            if (Test-Path -LiteralPath $full) {
                Stop-Run ($f + ' (' + $Task + ') was deleted when the tool stamped it, but it exists again: another run or a person touched it. Check it, then re-run the tool''s --close to restamp.')
            }
        } else {
            if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
                Stop-Run ($f + ' (' + $Task + ') is missing, but the tool stamped it ' + $stamp + '. Check it, then re-run the tool''s --close to restamp.')
            }
            $now = Get-BlobHash $f
            if ($now -cne $stamp) {
                Stop-Run ($f + ' (' + $Task + ') changed since the tool stamped it (stamp ' + $stamp + ', now ' + $now + '): another run or a person touched it. Check it, then re-run the tool''s --close to restamp.')
            }
        }
    }
}

function Get-Staged {
    $out = Invoke-Git diff '--cached' '--name-only' '--no-renames' '-z'
    Assert-Ok 'git diff --cached --name-only'
    return @(Split-Nul $out)
}

function Assert-OnlyStaged([string[]]$Allowed, [string]$Where) {
    $extra = @(Get-Staged | Where-Object { $Allowed -cnotcontains $_ })
    if ($extra.Count -gt 0) {
        Stop-Run ($Where + ': the index holds staged paths that this step does not own: ' + ($extra -join ', ') + '. Unstage them (git restore --staged -- <path>) or commit them yourself, then run this script again.')
    }
}

function Test-Selected([string]$Status) {
    return ($Status -ceq 'done' -or $CommitBlocked.IsPresent)
}

function Invoke-Commit([string]$Id, [string]$Message, [string[]]$Files, [bool]$Stamped) {
    $pending = @(Get-PendingFiles $Files)
    foreach ($f in $Files) { if ($pending -cnotcontains $f) { Write-Host ('  no diff left, skipped: ' + $f) } }
    if ($pending.Count -eq 0) { Write-Host ('  nothing to commit for ' + $Id); return }
    if ($Stamped) { Assert-Files $Id $pending }
    Invoke-Git add '--' @pending
    Assert-Ok ('git add (' + $Id + ')')
    Assert-OnlyStaged $pending ('after git add for ' + $Id)
    $trailerArgs = @()
    if ($Trailer -ne '') { $trailerArgs = @('-m', $Trailer) }
    Invoke-Git commit '-m' $Message @trailerArgs '--' @pending
    Assert-Ok ('git commit (' + $Id + ')')
    Write-Host ('  committed ' + $Id + ': ' + $pending.Count + ' file(s)')
}

function Invoke-TaskCommit($Task) {
    Write-Host ''
    Write-Host ('==== ' + $Task.Id + ' (' + $Task.Status + ')')
    if (-not (Test-Selected $Task.Status)) {
        Write-Host ('SKIPPED: ' + $Task.Id + ' is ' + $Task.Status + ', so its files stay uncommitted. Pass -CommitBlocked to include it.') -ForegroundColor Yellow
        return
    }
    Invoke-Commit $Task.Id $Task.Message $Task.Files $true
}

function Invoke-StateCommit {
    Write-Host ''
    Write-Host '==== state block'
    Invoke-Commit 'state block' $StateMessage $StateFiles $false
}
"""

_GUARDS = r"""
# ==== Run ====
Write-Host ('Commit commands for run ' + $RunId + ' in ' + $Repo)
foreach ($w in $Warnings) { Write-Host $w -ForegroundColor Yellow }

# Guard: git works in the recorded repo.
$top = (@(Invoke-Git rev-parse '--show-toplevel') -join '').Trim()
Assert-Ok 'git rev-parse --show-toplevel'
if ([System.IO.Path]::GetFullPath($top).TrimEnd('\') -ine [System.IO.Path]::GetFullPath($Repo).TrimEnd('\')) {
    Stop-Run ('git works in ' + $top + ', not in ' + $Repo)
}

# Guard: HEAD is on a branch, not detached.
$branch = Get-Branch

# Guard: the recorded HEAD is an ancestor of the current HEAD (equal included).
Invoke-Git merge-base '--is-ancestor' $RecordedHead HEAD | Out-Null
if ($LASTEXITCODE -ne 0) {
    Stop-Run ('the recorded HEAD ' + $RecordedHead + ' is not an ancestor of the current HEAD (git merge-base exit ' + $LASTEXITCODE + '): the history moved under this run, or this is another branch')
}

# Guard: the same branch as the run. Main passes only when the run was recorded on main: the next block leaves it.
if ($branch -cne $TargetBranch -and -not ($CreateBranch -and $branch -ceq $RecordedBranch)) {
    Stop-Run ('HEAD is on ' + $branch + '; this run was recorded on ' + $RecordedBranch + ' and commits only on ' + $TargetBranch)
}

# Guard: no commit message, the trailer included, ends in a backslash. Windows PowerShell 5.1 wraps an argument that
# holds a space in double quotes, and a trailing backslash escapes that closing quote: git would get the rest of the
# command line, '--' and the paths included, inside the message.
$Messages = New-Object System.Collections.Generic.List[string]
$Messages.Add($Trailer)
$Messages.Add($StateMessage)
foreach ($t in $Tasks) { $Messages.Add($t.Message) }
foreach ($m in $Messages) {
    if ($m.EndsWith('\')) {
        Stop-Run ('a commit message ends in a backslash, which Windows PowerShell 5.1 passes to git with its closing quote escaped: ' + $m)
    }
}

# Guard: nothing is staged outside the files this script commits.
$AllFiles = New-Object System.Collections.Generic.List[string]
foreach ($t in $Tasks) { if (Test-Selected $t.Status) { foreach ($f in $t.Files) { $AllFiles.Add($f) } } }
foreach ($f in $StateFiles) { $AllFiles.Add($f) }
Assert-OnlyStaged $AllFiles 'before any commit'

# Guard: every stamp of every task that commits, before the first write.
foreach ($t in $Tasks) {
    if (Test-Selected $t.Status) { Assert-Files $t.Id (Get-PendingFiles $t.Files) }
}
foreach ($f in $StateFiles) { Assert-NotSecret $f }
"""

_BLOCK0 = r"""
# ---- Block 0: create the working branch (the run was recorded on main) ----
if ($branch -ceq $RecordedBranch) {
    Invoke-Git rev-parse '--verify' '--quiet' ('refs/heads/' + $TargetBranch) | Out-Null
    if ($LASTEXITCODE -eq 0) {
        Stop-Run ('the branch ' + $TargetBranch + ' already exists; switch to it yourself (git switch ' + $TargetBranch + '), then run this script again')
    }
    Invoke-Git switch '-c' $TargetBranch
    Assert-Ok ('git switch -c ' + $TargetBranch)
    $branch = Get-Branch
}
"""

_COMMITS = r"""
if ($branch -cne $TargetBranch) { Stop-Run ('HEAD is on ' + $branch + ', not on ' + $TargetBranch) }
if (@('main', 'master') -ccontains $branch) { Stop-Run ('this script never commits on ' + $branch) }

# ==== Commits: one per task, in the order the tasks finished, then the state block ====
foreach ($t in $Tasks) { Invoke-TaskCommit $t }
Invoke-StateCommit

Write-Host ''
Write-Host ('Done on ' + $TargetBranch + '. Check: git log --oneline -20. Then: git push origin ' + $TargetBranch + ' (never main, never --force).') -ForegroundColor Green
exit 0
"""


def _comment(text: str, first: str = "# ", rest: str = "#     ") -> list[str]:
    return textwrap.wrap(text, width=_WIDTH, initial_indent=first, subsequent_indent=rest,
                         break_long_words=False, break_on_hyphens=False) or [first.rstrip()]


def _message(task: dict) -> str:
    suffix = "" if task["status"] == "done" else f" [{task['status']}]"
    return f"{task['task_id']}: {task['title']}{suffix}"


def _analyse(state: dict, dirty: dict[str, str]) -> dict:
    tasks = state["tasks"]
    baseline = state["baseline_dirty"]
    owner: dict[str, str] = {}
    editors: dict[str, list[str]] = {}
    for t in tasks:
        for f in t["files"]:
            owner.setdefault(f["path"], t["task_id"])
            editors.setdefault(f["path"], []).append(t["task_id"])
    status = {t["task_id"]: t["status"] for t in tasks}
    refused_paths = {r["path"] for t in tasks for r in t["refused"]}
    state_files, state_refused = [], []
    for path in sorted(dirty):
        if path in owner or path in refused_paths or not _in(path, STATE_PATHS):
            continue
        problem = path_problem(path) or ("unmerged (a conflict); resolve it by hand" if dirty[path] == "unmerged"
                                         else None)
        (state_refused if problem else state_files).append((path, problem))
    unowned = sorted(p for p in dirty if p not in owner and p not in refused_paths and not _in(p, STATE_PATHS)
                     and not _in(p, baseline))

    warnings: list[str] = []
    for t in tasks:
        for f in t["files"]:
            path = f["path"]
            if _in(path, baseline):
                warnings.append(f"{t['task_id']} edited {path}, which was already dirty before the run started "
                                f"(baseline). Its commit with {owner[path]} carries the pre-run edits too: read the "
                                f"file's diff against HEAD before you run this script.")
    for path, _ in state_files:
        if _in(path, baseline):
            warnings.append(f"the state block commits {path}, which was already dirty before the run started "
                            f"(baseline): its commit carries the pre-run edits too.")
    for path, ids in editors.items():
        first = owner[path]
        for other in ids[1:]:
            if status[first] != "done" and status[other] == "done":
                warnings.append(f"{path} belongs to {first} ({status[first]}); without -CommitBlocked it stays "
                                f"uncommitted, so {other}'s commit lacks its edits to it.")
            elif status[first] == "done" and status[other] != "done":
                warnings.append(f"{path} is committed whole with {first}; it also holds edits of {other} "
                                f"({status[other]}), which is held back.")
    for t in tasks:
        for r in t["refused"]:
            warnings.append(f"REFUSED {_shown(r['path'])} ({t['task_id']}): {r['why']}. This script never adds it; "
                            f"check it, and commit it by hand only if it belongs in the branch.")
    for path, problem in state_refused:
        warnings.append(f"REFUSED {_shown(path)} (state block): {problem}. This script never adds it; check it, "
                        f"and commit it by hand only if it belongs in the branch.")
    warnings = [f"WARNING {i}: {w}" for i, w in enumerate(warnings, 1)]
    return {"owner": owner, "editors": editors, "state_files": [p for p, _ in state_files], "unowned": unowned,
            "warnings": warnings}


def _render(state: dict, facts: dict, stamps: dict[str, str], script: Path, state_path: Path) -> str:
    tasks, owner, editors = state["tasks"], facts["owner"], facts["editors"]
    target = state["target_branch"]
    out: list[str] = [
        f"# Commit commands for run {state['run_id']}, written by docs/mvp/exec-state/tools/append_commit_cmds.py.",
        f"# Do not edit it by hand: each call of the tool rewrites it from {_shown(state_path.as_posix())}.",
        "#",
        "# How to run it (plan W1-next-steps 2.2):",
        "#   1. Read every WARNING below first.",
        f'#   2. powershell -ExecutionPolicy Bypass -File "{_shown(script.as_posix())}"',
        "#      Add -CommitBlocked only to commit the held-back tasks too. -Trailer '' drops the Co-Authored-By line.",
        f"#   3. git log --oneline -20, then git push origin {target}. Never push to main, and never force-push.",
        "# It stops, and names the cause, before its first write when a guard fails. A stop after some commits keeps",
        "# them: fix the cause and run it again; committed files have no diff left and are skipped.",
        "#",
        f"# Repo:      {_shown(state['repo'])}",
        f"# Recorded:  branch {state['recorded_branch']} at {state['recorded_head']}",
        f"# Commits on {target}" + (" (created from the current HEAD first: the run was recorded on "
                                    f"{state['recorded_branch']})" if state["create_branch"] else ""),
        f"# Rendered:  {state['rendered_at']}",
        (f"# Closed: yes ({state['closed_at']}; the phase close stamped every file)" if state.get("closed_at")
         else "# Closed: no (the phase close re-renders it with fresh stamps)"),
        "#",
        f"# Tasks, in the order they finished ({len(tasks)}):",
    ]
    for i, t in enumerate(tasks, 1):
        own = [f for f in t["files"] if owner[f["path"]] == t["task_id"]]
        new = sum(1 for f in own if f["kind"] == "new")
        line = f"#   {i}. {t['task_id']:<14} {t['status']:<11} {len(own)} file{'s' if len(own) != 1 else ''}"
        line += f" ({new} new)" if new else ""
        line += "   held back unless -CommitBlocked" if t["status"] != "done" else ""
        out.append(line)
    if not tasks:
        out.append("#   none yet")
    out += ["#"]
    if facts["warnings"]:
        out.append(f"# ==== WARNINGS ({len(facts['warnings'])}): read each one before you run this script ====")
        for w in facts["warnings"]:
            out += _comment(w)
        out.append("# ==== end of warnings ====")
    else:
        out.append("# No warnings.")
    out += ["#", "# Shared files (the first task to touch a file commits all of its edits, decision D22):"]
    shared = [(p, ids) for p, ids in editors.items() if len(ids) > 1]
    out += [f"#   {p}: committed with {ids[0]}; also edited by {', '.join(ids[1:])}" for p, ids in sorted(shared)] or [
        "#   none"]
    out += ["#", "# Dirty paths that no task of this run claims (this script leaves them alone):"]
    out += [f"#   {_shown(p)}" for p in facts["unowned"]] or ["#   none"]
    out += [
        "",
        "param(",
        "    [switch]$CommitBlocked,",
        f"    [string]$Trailer = {ps_quote(TRAILER)}",
        ")",
        "",
        "$ErrorActionPreference = 'Stop'",
        "Set-StrictMode -Version 2.0",
        "try { [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false } catch { }",
        "",
        f"$RunId = {ps_quote(state['run_id'])}",
        f"$Repo = {ps_quote(state['repo'])}",
        f"$RecordedBranch = {ps_quote(state['recorded_branch'])}",
        f"$RecordedHead = {ps_quote(state['recorded_head'])}",
        f"$TargetBranch = {ps_quote(target)}",
        f"$CreateBranch = {'$true' if state['create_branch'] else '$false'}",
        "$SecretGlobs = @(" + ", ".join(ps_quote(g) for g in SECRET_GLOBS) + ")",
    ]
    if facts["warnings"]:
        out += ["$Warnings = @("] + [f"    {ps_quote(w)}" for w in facts["warnings"]] + [")"]
    else:
        out.append("$Warnings = @()")
    out += _FUNCTIONS.splitlines()
    out += ["", "# ---- Blob-id stamps of every task file, taken when the tool last ran ----",
            "$Stamps = [System.Collections.Generic.Dictionary[string,string]]::new([System.StringComparer]::Ordinal)"]
    out += [f"$Stamps[{ps_quote(p)}] = {ps_quote(stamps[p])}" for p in sorted(stamps)]
    out += ["", "$Tasks = New-Object System.Collections.Generic.List[object]"]
    for i, t in enumerate(tasks, 1):
        tid = t["task_id"]
        own = [f for f in t["files"] if owner[f["path"]] == tid]
        quoted = " ".join(ps_quote(f["path"]) for f in own)
        out += ["", f"# ---- Task {i} of {len(tasks)}: {tid} ({t['status']}) ----", f"# {_message(t)}"]
        for f in own:
            note = "   (untracked; git add includes it)" if f["kind"] == "new" else ""
            note += "   (baseline-dirty: see the WARNINGS)" if _in(f["path"], state["baseline_dirty"]) else ""
            out.append(f"#   {f['kind']:<9} {f['path']}{note}")
        if own:
            out += [f"#   git add -- {quoted}",
                    f"#   git commit -m {ps_quote(_message(t))} -m $Trailer -- {quoted}",
                    "#   (files with no diff left are skipped; without -CommitBlocked only done tasks commit)"]
        else:
            out.append("#   (no files of its own)")
        for f in t["files"]:
            if owner[f["path"]] != tid:
                out.append(f"# shared with {owner[f['path']]}: {f['path']} (its edits are committed in "
                           f"{owner[f['path']]}'s block)")
        for r in t["refused"]:
            out.append(f"# refused: {_shown(r['path'])} (see the WARNINGS)")
        out.append(f"$Tasks.Add(@{{ Id = {ps_quote(tid)}; Status = {ps_quote(t['status'])}; "
                   f"Message = {ps_quote(_message(t))}; Files = [string[]]@(")
        out += [f"    {ps_quote(f['path'])}" for f in own]
        out.append(") })")
    state_quoted = " ".join(ps_quote(p) for p in facts["state_files"])
    state_message = f"{state['run_id']}: tracker, ledger, reports and reviews"
    out += ["", "# ---- Final state block: tracker, README, LOG, ledger, snapshots.log, reports and reviews ----",
            "# No stamps here: other runs append to these files under the state lock."]
    if facts["state_files"]:
        out += [f"#   git add -- {state_quoted}",
                f"#   git commit -m {ps_quote(state_message)} -m $Trailer -- {state_quoted}"]
    out += [f"$StateMessage = {ps_quote(state_message)}", "$StateFiles = [string[]]@("]
    out += [f"    {ps_quote(p)}" for p in facts["state_files"]]
    out.append(")")
    out += _GUARDS.splitlines()
    if state["create_branch"]:
        out += _BLOCK0.splitlines()
    out += _COMMITS.splitlines()
    return "\r\n".join(out) + "\r\n"


def _write_run(state: dict, root: Path, out: Path, dirty: dict[str, str] | None = None) -> tuple[dict, Path, Path]:
    """Re-render the run's script from `state` with fresh stamps, then write the state and the script."""
    state_path, script = _paths(out, state["run_id"])
    if dirty is None:
        dirty = dirty_paths(root)
    facts = _analyse(state, dirty)
    stamps = blob_ids(root, sorted(facts["owner"]))
    state["rendered_at"] = _now()
    text = _render(state, facts, stamps, script, state_path)
    # ASCII JSON: a refused name may hold a lone surrogate (bytes that are not UTF-8), which UTF-8 cannot encode.
    _write_atomic(state_path, (json.dumps(state, indent=2) + "\n").encode("ascii"))
    _write_atomic(script, b"\xef\xbb\xbf" + text.encode("utf-8"))  # PowerShell 5.1 reads UTF-8 only with a BOM
    return facts, state_path, script


def _load(state_path: Path) -> dict | None:
    if not state_path.exists():
        return None
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ToolFailed(f"{state_path}: unreadable run state: {exc}") from exc


# --- the two calls ----------------------------------------------------------------------------------------------------

def append(task: object, *, repo: Path = REPO, out_dir: Path | None = None, check_parse: bool = False) -> dict:
    """Add or update one task's block, then rewrite the run's script. Returns the JSON result."""
    root = Path(repo).resolve()
    spec = _check_task(task, (root, Path(repo)))
    out = Path(out_dir) if out_dir else default_out_dir()
    state_path, script = _paths(out, spec["run_id"])
    with _lock_tool().state_lock(f"append_commit_cmds {spec['run_id']} {spec['task_id']}"):
        state = _load(state_path)
        if state is None:
            state = {"version": 1, "run_id": spec["run_id"], "repo": root.as_posix(),
                     "recorded_branch": spec["recorded_branch"], "recorded_head": spec["recorded_head"],
                     "new_branch": spec["new_branch"], "create_branch": spec["create_branch"],
                     "target_branch": spec["target_branch"], "baseline_dirty": [], "tasks": [],
                     "created_at": _now(), "rendered_at": None, "closed_at": None}
        for key in ("repo", "recorded_branch", "recorded_head", "new_branch"):
            given = root.as_posix() if key == "repo" else spec[key]
            if state[key] != given:
                raise InputRefused(f"{key} {given!r} does not match run {spec['run_id']}'s {state[key]!r}")
        state["baseline_dirty"] = sorted(set(state["baseline_dirty"]) | set(spec["baseline_dirty"]))
        dirty = dirty_paths(root)  # one snapshot for the task's files and the whole script
        record = _task_record(spec, dirty)
        ids = [t["task_id"] for t in state["tasks"]]
        if spec["task_id"] in ids:
            state["tasks"][ids.index(spec["task_id"])] = record
        else:
            state["tasks"].append(record)
        facts, state_path, script = _write_run(state, root, out, dirty)
    listed = [f["path"] for f in record["files"]]
    result = {"run_id": spec["run_id"], "task_id": spec["task_id"], "script": str(script), "state": str(state_path),
              "files_listed": listed,
              "shared": [{"path": p, "owner": facts["owner"][p]} for p in listed
                         if facts["owner"][p] != spec["task_id"]],
              "not_dirty": record["not_dirty"], "refused": record["refused"],
              "baseline_warnings": [p for p in listed if _in(p, state["baseline_dirty"])],
              "unowned_dirty": facts["unowned"], "warnings": len(facts["warnings"]),
              "parse_ok": None, "parse_errors": []}
    if check_parse:
        result["parse_ok"], result["parse_errors"] = parse_check(script)
    return result


def close(run_id: str, *, repo: Path = REPO, out_dir: Path | None = None, check_parse: bool = True) -> dict:
    """The phase close: re-render the run's script with fresh stamps, mark it closed, and parse-check it."""
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise InputRefused(f"run_id {run_id!r} is not a run id")
    root = Path(repo).resolve()
    out = Path(out_dir) if out_dir else default_out_dir()
    state_path, script = _paths(out, run_id)
    with _lock_tool().state_lock(f"append_commit_cmds close {run_id}"):
        state = _load(state_path)
        if state is None:
            raise InputRefused(f"no run {run_id} in {out.as_posix()}")
        if state["repo"] != root.as_posix():
            raise InputRefused(f"run {run_id} belongs to {state['repo']}, not {root.as_posix()}")
        state["closed_at"] = _now()
        facts, state_path, script = _write_run(state, root, out)
    result = {"run_id": run_id, "script": str(script), "state": str(state_path), "tasks": len(state["tasks"]),
              "warnings": len(facts["warnings"]), "unowned_dirty": facts["unowned"],
              "parse_ok": None, "parse_errors": []}
    if check_parse:
        result["parse_ok"], result["parse_errors"] = parse_check(script)
    return result


def parse_check(script: Path) -> tuple[bool | None, list[str]]:
    """(True, []) when PowerShell's own parser reads `script` without an error; (None, [why]) with no PowerShell."""
    shell = shutil.which("powershell") or shutil.which("pwsh")
    if shell is None:
        return None, ["no PowerShell on PATH; the script was not parse-checked"]
    code = ("$errs = $null; [void][System.Management.Automation.Language.Parser]::ParseFile($env:ACC_PARSE_SCRIPT, "
            "[ref]$null, [ref]$errs); foreach ($e in $errs) { 'line ' + $e.Extent.StartLineNumber + ': ' + "
            "$e.Message }; if ($errs.Count -gt 0) { exit 1 }; exit 0")
    out = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", code], capture_output=True, text=True,
                         encoding="utf-8", errors="replace", env={**os.environ, "ACC_PARSE_SCRIPT": str(script)},
                         timeout=120)
    errors = [line for line in out.stdout.splitlines() if line.strip()]
    if out.returncode == 0:
        return True, []
    return False, errors or [out.stderr.strip()[:400] or f"PowerShell exited {out.returncode}"]


def main(argv: list[str], repo: Path = REPO) -> int:
    out_dir, close_id, check_parse, rest = None, None, False, []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("--out-dir", "--close") and i + 1 < len(argv):
            if arg == "--out-dir":
                out_dir = Path(argv[i + 1])
            else:
                close_id = argv[i + 1]
            i += 2
            continue
        if arg == "--parse-check":
            check_parse = True
        else:
            rest.append(arg)
        i += 1
    if (close_id is None and len(rest) != 1) or (close_id is not None and rest):
        print(__doc__)
        return 2
    lock_timeout = _lock_tool().StateLockTimeout
    try:
        if close_id is not None:
            result = close(close_id, repo=repo, out_dir=out_dir)
        else:
            try:
                raw = sys.stdin.read() if rest[0] == "-" else Path(rest[0]).read_text(encoding="utf-8-sig")
                task = json.loads(raw)
            except (OSError, ValueError) as exc:
                raise InputRefused(f"cannot read the task JSON: {exc}") from exc
            result = append(task, repo=repo, out_dir=out_dir, check_parse=check_parse)
    except InputRefused as exc:
        print(f"refused, nothing written: {exc}", file=sys.stderr)
        return 2
    except (ToolFailed, lock_timeout) as exc:  # a lock timeout: a live holder kept it, and nothing was written
        print(f"failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 1 if result["parse_ok"] is False else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
