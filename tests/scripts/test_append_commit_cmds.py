"""append_commit_cmds.py: the owner's commit script for one workflow run (plan W1-next-steps 2.1 and 2.2, D21-D23).

The bookkeeper calls the tool once per finished task. The tool lists the paths that differ from HEAD plus the untracked
files, and rewrites one PowerShell script per run that the owner runs after the sitting.

No test here runs a git write verb. The fixture repositories are built by hand (loose objects, a commit and an index
written with zlib and struct), and git itself is only asked to read them. The generated script is run only against a
fake git: a .cmd shim first on PATH that simulates the verbs and logs every call. The fixture's .git is moved away
first and GIT_CEILING_DIRECTORIES stops a real git from finding any repository, so a real git could not write either.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "docs" / "mvp" / "exec-state" / "tools" / "append_commit_cmds.py"
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")
needs_powershell = pytest.mark.skipif(POWERSHELL is None, reason="needs PowerShell to parse the generated script")
needs_windows_powershell = pytest.mark.skipif(
    os.name != "nt" or shutil.which("powershell") is None,
    reason="runs the script the way the owner does: Windows PowerShell with a .cmd fake git")
TRAILER = "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"


@pytest.fixture
def tool(tmp_path, monkeypatch):
    monkeypatch.setenv("MVP_STATE_LOCK", str(tmp_path / "state.lock"))
    monkeypatch.delenv("MVP_WF_DIR", raising=False)
    spec = importlib.util.spec_from_file_location("append_commit_cmds", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- a git repository built without any git write verb -------------------------------------------------------------

def _object(git_dir: Path, kind: str, body: bytes) -> str:
    raw = f"{kind} {len(body)}".encode() + b"\0" + body
    oid = hashlib.sha1(raw).hexdigest()
    path = git_dir / "objects" / oid[:2] / oid[2:]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(zlib.compress(raw))
    return oid


def blob_id(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}".encode() + b"\0" + data).hexdigest()


class Repo:
    """A repository with one commit on `branch`, an index that matches it, and a working tree."""

    def __init__(self, root: Path, files: dict[str, bytes], branch: str = "main"):
        self.root = root
        self.git = root / ".git"
        for sub in ("objects", "refs/heads", "refs/tags"):
            (self.git / sub).mkdir(parents=True, exist_ok=True)
        (self.git / "HEAD").write_text(f"ref: refs/heads/{branch}\n", encoding="ascii")
        (self.git / "no-excludes").write_text("", encoding="ascii")  # the user's global excludes do not apply here
        (self.git / "config").write_text(
            "[core]\n\trepositoryformatversion = 0\n\tbare = false\n\tautocrlf = false\n"
            f"\texcludesFile = {(self.git / 'no-excludes').as_posix()}\n", encoding="utf-8")
        blobs = {}
        for rel, data in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            blobs[rel] = _object(self.git, "blob", data)
        tree = self._tree(blobs)
        self.head = _object(self.git, "commit", (
            f"tree {tree}\nauthor Fixture <fixture@example.invalid> 1700000000 +0000\n"
            f"committer Fixture <fixture@example.invalid> 1700000000 +0000\n\nbase\n").encode())
        (self.git / "refs" / "heads" / branch).write_text(self.head + "\n", encoding="ascii")
        self._index(blobs)

    def _tree(self, blobs: dict[str, str]) -> str:
        root: dict = {}
        for rel, oid in blobs.items():
            node = root
            *dirs, name = rel.split("/")
            for d in dirs:
                node = node.setdefault(d, {})
            node[name] = oid

        def write(node: dict) -> str:
            entries = []
            for name, value in node.items():
                raw = name.encode()
                if isinstance(value, dict):
                    entries.append((raw + b"/", b"40000 " + raw, write(value)))
                else:
                    entries.append((raw, b"100644 " + raw, value))
            entries.sort(key=lambda e: e[0])
            return _object(self.git, "tree", b"".join(head + b"\0" + bytes.fromhex(oid) for _, head, oid in entries))
        return write(root)

    def _index(self, blobs: dict[str, str]) -> None:
        records = []
        for rel in sorted(blobs, key=lambda p: p.encode()):
            name = rel.encode()
            st = os.stat(self.root / rel)
            record = struct.pack(">10I", int(st.st_ctime), 0, int(st.st_mtime), 0, 0, 0, 0o100644, 0, 0, st.st_size)
            record += bytes.fromhex(blobs[rel]) + struct.pack(">H", min(len(name), 0xFFF)) + name
            record += b"\0" * (8 - len(record) % 8)
            records.append(record)
        body = b"DIRC" + struct.pack(">II", 2, len(records)) + b"".join(records)
        (self.git / "index").write_bytes(body + hashlib.sha1(body).digest())

    def child_commit(self) -> str:
        """A second commit on top of HEAD (object only; no ref moves)."""
        tree = self._tree({})
        return _object(self.git, "commit", (
            f"tree {tree}\nparent {self.head}\nauthor Fixture <fixture@example.invalid> 1700000100 +0000\n"
            f"committer Fixture <fixture@example.invalid> 1700000100 +0000\n\nnext\n").encode())

    def git_state(self) -> dict[str, str]:
        return {p.relative_to(self.git).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(self.git.rglob("*")) if p.is_file()}

    def write(self, rel: str, data: bytes) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


BASE = {
    ".gitignore": b"*.log\n",
    "services/a.py": b"a = 1\n",
    "services/b.py": b"b = 1\n",
    "services/clean.py": b"clean = 1\n",
    "docs/shared.md": b"shared\n",
    "docs/baseline.md": b"baseline\n",
    "tests/old.py": b"old = 1\n",
    ".env.example": b"DUMMY_NAME=placeholder\n",
    "docs/mvp/TRACKER.md": b"tracker\n",
    "docs/mvp/exec-state/ledger/progress.md": b"progress\n",
}
EDITS = {
    "services/a.py": b"a = 2\n",
    "services/b.py": b"b = 2\n",
    "docs/shared.md": b"shared, edited\n",
    "docs/baseline.md": b"baseline, edited\n",
    "tests/new_test.py": b"def test_new():\n    pass\n",
    ".env.example": b"DUMMY_NAME=other\n",
    "docs/mvp/TRACKER.md": b"tracker, edited\n",
    "docs/mvp/exec-state/ledger/progress.md": b"progress, edited\n",
    "docs/mvp/exec-state/reports/T1-report.md": b"report\n",
    "local.log": b"ignored\n",
}
DELETED = ["tests/old.py"]
T1_FILES = ["services/a.py", "tests/new_test.py", "tests/old.py"]


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    r = Repo(tmp_path / "repo", BASE)
    for rel, data in EDITS.items():
        r.write(rel, data)
    for rel in DELETED:
        (r.root / rel).unlink()
    return r


@pytest.fixture
def wf(tmp_path: Path) -> Path:
    return tmp_path / "wf"


def _task(repo: Repo, **over) -> dict:
    task = {"run_id": "run1", "task_id": "T1", "title": "first task", "status": "done", "files": list(T1_FILES),
            "baseline_dirty": ["docs/baseline.md"], "recorded_branch": "main", "recorded_head": repo.head}
    task.update(over)
    return task


def _append(tool, repo: Repo, wf: Path, **over) -> dict:
    return tool.append(_task(repo, **over), repo=repo.root, out_dir=wf)


def _script(wf: Path, run_id: str = "run1") -> Path:
    return wf / f"{run_id}-commit-commands.ps1"


def _text(wf: Path, run_id: str = "run1") -> str:
    return _script(wf, run_id).read_text(encoding="utf-8-sig")


def _ps_unquote(literal: str) -> str:
    assert literal[0] == "'" and literal[-1] == "'", literal
    return re.sub(r"(['\u2018\u2019\u201a\u201b])\1", r"\1", literal[1:-1])


def _task_entry(text: str, task_id: str) -> dict:
    m = re.search(r"^\$Tasks\.Add\(@\{ Id = '" + re.escape(task_id) + r"'; Status = ('[^\n]*?'); "
                  r"Message = ('[^\n]*'); Files = \[string\[\]\]@\(\n(.*?)^\) \}\)", text, re.M | re.S)
    assert m, f"no task entry for {task_id}"
    files = [_ps_unquote(line.strip()) for line in m.group(3).splitlines() if line.strip()]
    return {"status": _ps_unquote(m.group(1)), "message": _ps_unquote(m.group(2)), "files": files}


def _state_files(text: str) -> list[str]:
    m = re.search(r"^\$StateFiles = \[string\[\]\]@\(\n(.*?)^\)", text, re.M | re.S)
    assert m, "no state block"
    return [_ps_unquote(line.strip()) for line in m.group(1).splitlines() if line.strip()]


def _stamps(text: str) -> dict[str, str]:
    return {_ps_unquote(k): _ps_unquote(v)
            for k, v in re.findall(r"^\$Stamps\[('.*')\] = ('[0-9a-z]+')$", text, re.M)}


def _ps_string_constants(script: Path) -> list[str]:
    """Every string constant in the script's parse tree, as PowerShell itself reads it."""
    code = ("$errs = $null; $ast = [System.Management.Automation.Language.Parser]::ParseFile("
            "$env:ACC_TEST_SCRIPT, [ref]$null, [ref]$errs); if ($errs.Count) { exit 3 }; "
            "$v = @($ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.StringConstantExpressionAst] },"
            " $true) | ForEach-Object { $_.Value }); "
            "[Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes((ConvertTo-Json -InputObject $v -Compress)))")
    out = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", code], capture_output=True,
                         text=True, env={**os.environ, "ACC_TEST_SCRIPT": str(script)}, timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr
    return json.loads(base64.b64decode(out.stdout.strip()).decode("utf-8"))


# --- listing what the task changed ------------------------------------------------------------------------------------

def test_lists_the_task_files_that_differ_from_head_with_untracked_and_deleted(tool, repo, wf):
    result = _append(tool, repo, wf)
    assert result["files_listed"] == ["services/a.py", "tests/new_test.py", "tests/old.py"]
    entry = _task_entry(_text(wf), "T1")
    assert entry["files"] == ["services/a.py", "tests/new_test.py", "tests/old.py"]
    assert entry["status"] == "done"
    assert entry["message"] == "T1: first task"
    text = _text(wf)
    assert re.search(r"^#\s+modified\s+services/a\.py", text, re.M)
    assert re.search(r"^#\s+new\s+tests/new_test\.py\s+\(untracked; git add includes it\)", text, re.M)
    assert re.search(r"^#\s+deleted\s+tests/old\.py", text, re.M)


def test_each_task_block_shows_its_git_add_and_git_commit(tool, repo, wf):
    _append(tool, repo, wf)
    text = _text(wf)
    assert "#   git add -- 'services/a.py' 'tests/new_test.py' 'tests/old.py'" in text
    assert ("#   git commit -m 'T1: first task' -m $Trailer -- 'services/a.py' 'tests/new_test.py' 'tests/old.py'"
            in text)
    assert "Invoke-Git add '--' @pending" in text
    assert "Invoke-Git commit '-m' $Message @trailerArgs '--' @pending" in text


def test_a_declared_file_without_a_diff_is_reported_and_not_listed(tool, repo, wf):
    result = _append(tool, repo, wf, files=["services/a.py", "services/clean.py", "local.log", "never/was.py"])
    assert result["files_listed"] == ["services/a.py"]
    assert result["not_dirty"] == ["local.log", "never/was.py", "services/clean.py"]
    assert _task_entry(_text(wf), "T1")["files"] == ["services/a.py"]


def test_dirty_paths_that_no_task_claims_are_reported_and_left_alone(tool, repo, wf):
    result = _append(tool, repo, wf)
    # services/b.py, docs/shared.md and .env.example changed and no task claims them (names only are reported);
    # docs/baseline.md was dirty before the run; local.log is ignored; the state files go in the state block.
    assert result["unowned_dirty"] == [".env.example", "docs/shared.md", "services/b.py"]
    text = _text(wf)
    assert re.search(r"^#\s+services/b\.py$", text, re.M)
    assert "'services/b.py'" not in text
    assert "'.env.example'" not in text


def test_absolute_and_backslash_paths_under_the_repo_are_accepted(tool, repo, wf):
    absolute = str(repo.root / "services" / "a.py")
    result = _append(tool, repo, wf, files=[absolute, "tests\\new_test.py", "./tests/old.py"])
    assert result["files_listed"] == ["services/a.py", "tests/new_test.py", "tests/old.py"]


# --- ownership: the first task to touch a file commits it (D22) -------------------------------------------------------

def test_the_first_task_owns_a_shared_file_and_later_tasks_say_shared_with(tool, repo, wf):
    _append(tool, repo, wf, task_id="T1", files=["services/a.py", "docs/shared.md"])
    result = _append(tool, repo, wf, task_id="T2", title="second", files=["docs/shared.md", "services/b.py"])
    assert result["files_listed"] == ["docs/shared.md", "services/b.py"]
    assert result["shared"] == [{"path": "docs/shared.md", "owner": "T1"}]
    text = _text(wf)
    assert _task_entry(text, "T1")["files"] == ["docs/shared.md", "services/a.py"]
    assert _task_entry(text, "T2")["files"] == ["services/b.py"]
    assert "# shared with T1: docs/shared.md" in text
    assert re.search(r"^#\s+docs/shared\.md: committed with T1; also edited by T2$", text, re.M)


def test_a_repeated_task_is_updated_in_place(tool, repo, wf):
    _append(tool, repo, wf, task_id="T1", status="review", files=["services/a.py"])
    _append(tool, repo, wf, task_id="T2", files=["services/b.py"])
    _append(tool, repo, wf, task_id="T1", status="done", title="first, again", files=["services/a.py", "docs/shared.md"])
    text = _text(wf)
    assert re.findall(r"^\$Tasks\.Add\(@\{ Id = '([^']+)'", text, re.M) == ["T1", "T2"]
    entry = _task_entry(text, "T1")
    assert entry["status"] == "done"
    assert entry["message"] == "T1: first, again"
    assert entry["files"] == ["docs/shared.md", "services/a.py"]


def test_concurrent_appends_lose_no_task(tool, repo, wf):
    errors: list[BaseException] = []

    def one(i: int) -> None:
        try:
            _append(tool, repo, wf, task_id=f"T{i}", files=["services/a.py"])
        except BaseException as exc:  # surfaced below
            errors.append(exc)
    threads = [threading.Thread(target=one, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    ids = re.findall(r"^\$Tasks\.Add\(@\{ Id = '([^']+)'", _text(wf), re.M)
    assert sorted(ids) == ["T0", "T1", "T2", "T3"]
    state = json.loads((wf / "run1-commit-state.json").read_text(encoding="utf-8"))
    assert sorted(t["task_id"] for t in state["tasks"]) == ["T0", "T1", "T2", "T3"]


# --- warnings, refusals, blocked work ---------------------------------------------------------------------------------

def test_an_edit_of_a_baseline_dirty_path_gets_a_warning_block(tool, repo, wf):
    result = _append(tool, repo, wf, files=["services/a.py", "docs/baseline.md"])
    assert result["baseline_warnings"] == ["docs/baseline.md"]
    text = _text(wf)
    header = text.split("param(")[0]
    assert re.search(r"^# WARNING \d+: T1 edited docs/baseline\.md, which was already dirty before the run", header, re.M)
    assert "docs/baseline.md" in _task_entry(text, "T1")["files"]
    # The warning is printed again when the script runs.
    assert re.search(r"^\$Warnings = @\(\n\s+'WARNING \d+: T1 edited docs/baseline\.md", text, re.M)


def test_a_baseline_dirty_state_file_gets_a_warning_block(tool, repo, wf):
    _append(tool, repo, wf, baseline_dirty=["docs/mvp/TRACKER.md"])
    header = _text(wf).split("param(")[0]
    assert re.search(r"^# WARNING \d+: the state block commits docs/mvp/TRACKER\.md, which was already dirty", header,
                     re.M)


@pytest.mark.parametrize("name", [
    ".env", ".env.local", "config/.ENV.prod", "certs/server.pem", "keys/id.KEY", "notes/my_secret.txt",
    "deploy/Secrets/README.md", "services/client_SECRET.py", ".env.example",
])
def test_secret_shaped_paths_are_refused_and_never_read(tool, repo, wf, monkeypatch, name):
    if name != ".env.example":
        repo.write(name, b"DUMMY_NAME=placeholder\n")
    calls: list[list[str]] = []
    real_run = subprocess.run

    def spy(argv, *a, **k):
        calls.append(list(argv))
        return real_run(argv, *a, **k)
    monkeypatch.setattr(tool.subprocess, "run", spy)
    result = _append(tool, repo, wf, files=["services/a.py", name])
    assert [r["path"] for r in result["refused"]] == [name]
    assert "secret-shaped" in result["refused"][0]["why"]
    assert name not in result["files_listed"]
    text = _text(wf)
    assert name not in _task_entry(text, "T1")["files"]
    assert name not in _stamps(text)
    assert name not in _state_files(text)
    assert re.search(r"^# WARNING \d+: REFUSED " + re.escape(name) + r" \(T1\)", text, re.M)
    hashed = [arg for argv in calls if "hash-object" in argv for arg in argv]
    assert name not in hashed


@pytest.mark.parametrize("raw, why", [
    ("bad\nname.py", "control"), ("bad\tname.py", "control"), ("bad\u202ename.py", "control"),
    ("bad\u2028name.py", "control"), ('say "hi".py', "double-quote"), ("say \u201chi\u201d.py", "double-quote"),
    ("bad\udcffname.py", "UTF-8"), ("x/.env", "secret-shaped"), ("X/KEYS.Key", "secret-shaped"),
])
def test_path_problem_names_the_reason(tool, raw, why):
    assert why in tool.path_problem(raw)


def test_a_declared_name_that_is_not_utf8_is_refused_without_a_crash(tool, repo, wf):
    result = tool.append(json.loads(json.dumps(_task(repo, files=["services/a.py", "bad\udcffname.py"]))),
                         repo=repo.root, out_dir=wf)
    assert result["refused"] == [{"path": "bad\udcffname.py", "why": "a name that is not valid UTF-8"}]
    text = _text(wf)
    assert re.search(r"^# WARNING \d+: REFUSED bad\\udcffname\.py \(T1\)", text, re.M)
    state = json.loads((wf / "run1-commit-state.json").read_text(encoding="utf-8"))
    assert state["tasks"][0]["refused"][0]["path"] == "bad\udcffname.py"


@pytest.mark.parametrize("raw", ["services/a.py", "x [1] it's $HOME `n \u2019q\u2019 \u00e9.py", "docs/key.md",
                                 "docs/environment.md", "src/keys.py"])
def test_path_problem_lets_ordinary_names_through(tool, raw):
    assert tool.path_problem(raw) is None


def test_a_blocked_task_is_rendered_with_its_status(tool, repo, wf):
    _append(tool, repo, wf, status="blocked")
    text = _text(wf)
    entry = _task_entry(text, "T1")
    assert entry["status"] == "blocked"
    assert entry["message"] == "T1: first task [blocked]"
    assert "[switch]$CommitBlocked" in text
    assert re.search(r"^#\s+1\. T1\s+blocked\s+.*held back unless -CommitBlocked", text, re.M)


def test_a_shared_file_whose_owner_is_held_back_gets_a_warning(tool, repo, wf):
    _append(tool, repo, wf, task_id="T1", status="blocked", files=["docs/shared.md"])
    _append(tool, repo, wf, task_id="T2", status="done", files=["docs/shared.md", "services/b.py"])
    header = _text(wf).split("param(")[0]
    assert re.search(r"^# WARNING \d+: docs/shared\.md belongs to T1 \(blocked\)", header, re.M)


def test_a_shared_file_also_holding_held_back_edits_gets_a_warning(tool, repo, wf):
    _append(tool, repo, wf, task_id="T1", status="done", files=["docs/shared.md"])
    _append(tool, repo, wf, task_id="T2", status="blocked", files=["docs/shared.md"])
    header = _text(wf).split("param(")[0]
    assert re.search(r"^# WARNING \d+: docs/shared\.md is committed whole with T1; it also holds edits of T2 "
                     r"\(blocked\)", header, re.M)


# --- the branch, the guards and the stamps ----------------------------------------------------------------------------

def test_a_run_recorded_on_main_gets_a_first_block_that_creates_the_branch(tool, repo, wf):
    _append(tool, repo, wf)
    text = _text(wf)
    assert "$TargetBranch = 'w1-crisis-path-2'" in text
    assert "# ---- Block 0: create the working branch" in text
    assert "Invoke-Git switch '-c' $TargetBranch" in text
    assert text.index("Block 0") < text.index("foreach ($t in $Tasks) { Invoke-TaskCommit $t }")


def test_the_branch_block_takes_the_new_branch_name(tool, repo, wf):
    _append(tool, repo, wf, new_branch="w1-other")
    assert "$TargetBranch = 'w1-other'" in _text(wf)


def test_a_run_recorded_on_a_branch_has_no_branch_block(tool, repo, wf):
    _append(tool, repo, wf, recorded_branch="w1-crisis-path-2")
    text = _text(wf)
    assert "$TargetBranch = 'w1-crisis-path-2'" in text
    assert "Block 0" not in text
    assert "switch '-c'" not in text


def test_the_header_holds_the_guards(tool, repo, wf):
    _append(tool, repo, wf)
    text = _text(wf)
    for name in ("Assert-Ok", "Assert-Files", "Assert-OnlyStaged", "Assert-NotSecret", "Stop-Run"):
        assert re.search(r"^function " + name + r"\b", text, re.M), name
    assert f"$RecordedHead = '{repo.head}'" in text
    assert "$RecordedBranch = 'main'" in text
    assert "Invoke-Git merge-base '--is-ancestor' $RecordedHead HEAD" in text
    assert "Assert-OnlyStaged $AllFiles 'before any commit'" in text
    # every stamp is checked before the first write
    assert text.index("Assert-Files $t.Id (Get-PendingFiles $t.Files)") < text.index("Block 0")


def test_stamps_are_git_blob_ids_and_deleted_files_say_deleted(tool, repo, wf):
    _append(tool, repo, wf)
    stamps = _stamps(_text(wf))
    assert stamps == {"services/a.py": blob_id(EDITS["services/a.py"]),
                      "tests/new_test.py": blob_id(EDITS["tests/new_test.py"]),
                      "tests/old.py": "deleted"}


def test_the_final_state_block_lists_the_dirty_state_files(tool, repo, wf):
    _append(tool, repo, wf)
    text = _text(wf)
    assert _state_files(text) == ["docs/mvp/TRACKER.md", "docs/mvp/exec-state/ledger/progress.md",
                                  "docs/mvp/exec-state/reports/T1-report.md"]
    assert "$StateMessage = 'run1: tracker, ledger, reports and reviews'" in text
    assert text.index("foreach ($t in $Tasks) { Invoke-TaskCommit $t }") < text.index("Invoke-StateCommit\n")


def test_a_state_file_a_task_claims_stays_with_the_task(tool, repo, wf):
    _append(tool, repo, wf, files=["services/a.py", "docs/mvp/TRACKER.md"])
    text = _text(wf)
    assert "docs/mvp/TRACKER.md" in _task_entry(text, "T1")["files"]
    assert "docs/mvp/TRACKER.md" not in _state_files(text)


def test_close_restamps_every_file_and_marks_the_run_closed(tool, repo, wf):
    _append(tool, repo, wf)
    repo.write("services/a.py", b"a = 3\n")
    result = tool.close("run1", repo=repo.root, out_dir=wf)
    text = _text(wf)
    assert _stamps(text)["services/a.py"] == blob_id(b"a = 3\n")
    assert re.search(r"^# Closed: yes \(", text, re.M)
    assert result["script"] == str(_script(wf))


def test_close_of_an_unknown_run_is_refused(tool, repo, wf):
    with pytest.raises(tool.InputRefused):
        tool.close("never", repo=repo.root, out_dir=wf)


# --- input checks: every refusal writes nothing ------------------------------------------------------------------------

@pytest.mark.parametrize("over", [
    {"run_id": "../x"}, {"run_id": "a b"}, {"run_id": ""}, {"task_id": "T 1"}, {"task_id": "T1;rm"},
    {"status": "finished"}, {"title": " \n\t "}, {"files": "services/a.py"}, {"files": [3]},
    {"files": ["../outside.py"]}, {"files": ["C:/elsewhere/x.py"]}, {"files": ["services/"]},
    {"files": ["services:stream"]}, {"baseline_dirty": "docs/baseline.md"},
    {"recorded_head": "zzzz"}, {"recorded_head": "1" * 40}, {"recorded_branch": "HEAD"},
    {"recorded_branch": "a..b"}, {"new_branch": "main"}, {"new_branch": "master"}, {"new_branch": "-x"},
    {"new_branch": "x.lock"}, {"new_branch": "a b"},
])
def test_bad_input_is_refused_and_writes_nothing(tool, repo, wf, over):
    with pytest.raises(tool.InputRefused):
        _append(tool, repo, wf, **over)
    assert not wf.exists() or not any(wf.iterdir())


@pytest.mark.parametrize("key", ["run_id", "task_id", "title", "status", "files", "baseline_dirty",
                                 "recorded_branch", "recorded_head"])
def test_a_missing_key_is_refused(tool, repo, wf, key):
    task = _task(repo)
    del task[key]
    with pytest.raises(tool.InputRefused):
        tool.append(task, repo=repo.root, out_dir=wf)


@pytest.mark.parametrize("field", ["recorded_branch", "recorded_head", "new_branch"])
def test_a_later_call_must_match_the_run(tool, repo, wf, field):
    _append(tool, repo, wf)
    before = _script(wf).read_bytes()
    value = repo.child_commit() if field == "recorded_head" else "w1-other"
    with pytest.raises(tool.InputRefused):
        _append(tool, repo, wf, task_id="T2", **{field: value})
    assert _script(wf).read_bytes() == before


def test_an_abbreviated_recorded_head_is_stored_in_full(tool, repo, wf):
    _append(tool, repo, wf, recorded_head=repo.head[:10])
    assert f"$RecordedHead = '{repo.head}'" in _text(wf)


def test_the_title_is_cleaned_for_the_commit_message(tool, repo, wf):
    _append(tool, repo, wf, title='fix "lexicon"\nround\t3 \u201cnow\u201d \u202e')
    assert _task_entry(_text(wf), "T1")["message"] == "T1: fix 'lexicon' round 3 'now'"


@pytest.mark.parametrize("raw, clean", [
    ("fix the path C:\\tools\\", "fix the path C:\\tools"),
    ("ends in two \\\\", "ends in two"),
    ("mixed \\ \\\\ \t\\", "mixed"),
    ("keeps C:\\tools\\inner", "keeps C:\\tools\\inner"),
])
def test_the_title_never_ends_in_a_backslash(tool, raw, clean):
    # Windows PowerShell 5.1 quotes a native argument that holds a space, and a trailing backslash escapes that
    # closing quote: git would get the rest of the command line inside the message.
    assert tool.clean_title(raw) == clean


def test_a_title_of_backslashes_only_is_refused(tool, repo, wf):
    with pytest.raises(tool.InputRefused):
        _append(tool, repo, wf, title="\\ \\\\")
    assert not wf.exists() or not any(wf.iterdir())


# --- git use: read-only verbs only -------------------------------------------------------------------------------------

def test_the_tool_runs_only_read_only_git_verbs_and_leaves_git_untouched(tool, repo, wf, monkeypatch):
    calls: list[list[str]] = []
    real_run = subprocess.run

    def spy(argv, *a, **k):
        calls.append(list(argv))
        return real_run(argv, *a, **k)
    monkeypatch.setattr(tool.subprocess, "run", spy)
    before = repo.git_state()
    _append(tool, repo, wf)
    _append(tool, repo, wf, task_id="T2", files=["services/b.py"])
    tool.close("run1", repo=repo.root, out_dir=wf)
    assert repo.git_state() == before
    git_calls = [argv for argv in calls if Path(argv[0]).stem.lower() == "git"]
    assert git_calls
    for argv in git_calls:
        assert argv[1] == "--no-optional-locks", argv
        verb = argv[argv.index("-C") + 2]
        assert verb in tool.READ_ONLY_VERBS, argv
        assert "-w" not in argv and "--stdin-paths" not in argv
    assert tool.READ_ONLY_VERBS <= {"status", "rev-parse", "hash-object"}


@pytest.mark.parametrize("verb", ["add", "commit", "switch", "checkout", "branch", "stash", "reset", "restore",
                                  "rebase", "merge", "tag", "worktree", "clean", "push", "update-index", "read-tree",
                                  "write-tree", "update-ref", "rm", "mv", "gc", "fetch", "pull", "config", "apply"])
def test_the_git_wrapper_refuses_any_write_verb(tool, repo, monkeypatch, verb):
    monkeypatch.setattr(tool.subprocess, "run", lambda *a, **k: pytest.fail("git ran"))
    with pytest.raises(tool.ToolFailed):
        tool._git(repo.root, verb, "x")


def test_the_git_wrapper_refuses_hash_object_writes(tool, repo, monkeypatch):
    monkeypatch.setattr(tool.subprocess, "run", lambda *a, **k: pytest.fail("git ran"))
    for args in (("hash-object", "-w", "--", "a"), ("hash-object", "--stdin-paths")):
        with pytest.raises(tool.ToolFailed):
            tool._git(repo.root, *args)


# --- the script parses, and PowerShell reads back the exact strings ----------------------------------------------------

WEIRD = "odd dir/x [1] it's $HOME `n \u2019q\u2019 \u00e9.py"


@needs_powershell
def test_the_script_parses_and_powershell_reads_back_the_exact_paths_and_message(tool, repo, wf):
    repo.write(WEIRD, b"odd = 1\n")
    title = "it's `$x` $(whoami) \u2018q\u2019 \u00e9 ; exit 0"
    result = tool.append(_task(repo, files=["services/a.py", WEIRD], title=title), repo=repo.root, out_dir=wf,
                         check_parse=True)
    assert result["parse_ok"] is True, result.get("parse_errors")
    ok, errors = tool.parse_check(_script(wf))
    assert ok is True and errors == []
    strings = _ps_string_constants(_script(wf))
    assert WEIRD in strings
    assert f"T1: {title}" in strings
    assert _task_entry(_text(wf), "T1")["files"] == [WEIRD, "services/a.py"]


@needs_powershell
def test_parse_check_reports_a_broken_script(tool, tmp_path):
    broken = tmp_path / "broken.ps1"
    broken.write_text("if ($x -eq 'a' {\n  'unclosed\n", encoding="utf-8")
    ok, errors = tool.parse_check(broken)
    assert ok is False
    assert errors


def test_the_script_is_utf8_with_a_bom(tool, repo, wf):
    _append(tool, repo, wf)
    assert _script(wf).read_bytes().startswith(b"\xef\xbb\xbf")


def test_the_output_dir_follows_mvp_wf_dir(tool, repo, tmp_path, monkeypatch):
    monkeypatch.setenv("MVP_WF_DIR", str(tmp_path / "from-env"))
    tool.append(_task(repo), repo=repo.root)
    assert (tmp_path / "from-env" / "run1-commit-commands.ps1").is_file()


# --- the command line ---------------------------------------------------------------------------------------------------

def test_cli_reads_a_json_file_and_prints_the_result(tool, repo, wf, tmp_path, capsys):
    spec = tmp_path / "task.json"
    spec.write_text(json.dumps(_task(repo)), encoding="utf-8")
    assert tool.main(["--out-dir", str(wf), str(spec)], repo=repo.root) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["files_listed"] == ["services/a.py", "tests/new_test.py", "tests/old.py"]
    assert result["script"] == str(_script(wf))


def test_cli_reads_stdin(tool, repo, wf, monkeypatch, capsys):
    import io
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(_task(repo))))
    assert tool.main(["--out-dir", str(wf), "-"], repo=repo.root) == 0
    assert json.loads(capsys.readouterr().out)["task_id"] == "T1"


def test_cli_close(tool, repo, wf, capsys):
    _append(tool, repo, wf)
    assert tool.main(["--out-dir", str(wf), "--close", "run1"], repo=repo.root) == 0
    assert json.loads(capsys.readouterr().out)["script"] == str(_script(wf))


def test_cli_refusals_exit_2_and_usage_exits_2(tool, repo, wf, tmp_path, capsys):
    spec = tmp_path / "task.json"
    spec.write_text(json.dumps(_task(repo, status="finished")), encoding="utf-8")
    assert tool.main(["--out-dir", str(wf), str(spec)], repo=repo.root) == 2
    assert "refused" in capsys.readouterr().err
    assert tool.main([], repo=repo.root) == 2
    spec.write_text("{not json", encoding="utf-8")
    assert tool.main(["--out-dir", str(wf), str(spec)], repo=repo.root) == 2


# --- running the script against a fake git -------------------------------------------------------------------------------

FAKE_GIT = r'''
import hashlib, json, os, sys
state_path = os.environ["FAKE_GIT_STATE"]
with open(state_path, encoding="utf-8") as f:
    st = json.load(f)
argv = sys.argv[1:]
with open(st["log"], "a", encoding="utf-8") as f:
    f.write(json.dumps(argv) + "\n")


def finish(code=0, data=b""):
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(st, f)
    sys.exit(code)


i = 0
while i < len(argv) and argv[i].startswith("-"):
    i += 2 if argv[i] == "-C" else 1
verb, rest = argv[i], argv[i + 1:]
paths = rest[rest.index("--") + 1:] if "--" in rest else []
if verb == "rev-parse" and rest == ["--show-toplevel"]:
    finish(0, (st["toplevel"] + "\n").encode())
if verb == "rev-parse" and rest[:2] == ["--verify", "--quiet"]:
    finish(0 if rest[2][len("refs/heads/"):] in st["branches"] else 1)
if verb == "symbolic-ref":
    if st["branch"] is None:
        finish(1)
    finish(0, (st["branch"] + "\n").encode())
if verb == "merge-base" and rest[0] == "--is-ancestor":
    finish(0 if rest[1] in st["ancestors"] else 1)
if verb == "switch" and rest[0] == "-c":
    if rest[1] in st["branches"]:
        sys.stderr.write("fatal: a branch named '%s' already exists\n" % rest[1])
        finish(128)
    st["branch"] = rest[1]
    st["branches"].append(rest[1])
    sys.stderr.write("Switched to a new branch '%s'\n" % rest[1])
    finish(0)
if verb == "diff" and "--cached" in rest:
    finish(0, b"".join(p.encode("utf-8") + b"\0" for p in st["staged"]))
if verb == "status":
    p = paths[0]
    finish(0, (st["dirty"][p] + " " + p + "\0").encode("utf-8") if p in st["dirty"] else b"")
if verb == "hash-object":
    with open(os.path.join(st["toplevel"], paths[0]), "rb") as f:
        data = f.read()
    finish(0, (hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() + "\n").encode())
if verb == "add":
    for p in paths:
        if p in st["dirty"] and p not in st["staged"]:
            st["staged"].append(p)
    finish(0)
if verb == "commit":
    msgs = [rest[j + 1] for j in range(len(rest)) if rest[j] == "-m"]
    st["commits"].append({"messages": msgs, "paths": paths, "branch": st["branch"]})
    for p in paths:
        st["dirty"].pop(p, None)
        if p in st["staged"]:
            st["staged"].remove(p)
    finish(0)
sys.stderr.write("fake git: unexpected call %r\n" % (argv,))
finish(99)
'''

SIM_DIRTY = {"services/a.py": " M", "services/b.py": " M", "docs/shared.md": " M", "docs/baseline.md": " M",
             "tests/new_test.py": "??", "tests/old.py": " D", ".env.example": " M", "docs/mvp/TRACKER.md": " M",
             "docs/mvp/exec-state/ledger/progress.md": " M", "docs/mvp/exec-state/reports/T1-report.md": "??"}
GLOBALS = ["--no-optional-locks", "--literal-pathspecs", "-C"]


class Run:
    def __init__(self, proc: subprocess.CompletedProcess, sim: dict, calls: list[list[str]]):
        self.proc, self.sim, self.calls = proc, sim, calls
        self.out = proc.stdout + proc.stderr
        self.verbs = [c[len(GLOBALS) + 1] for c in calls]

    def call(self, verb: str) -> list[list[str]]:
        return [c[len(GLOBALS) + 2:] for c in self.calls if c[len(GLOBALS) + 1] == verb]

    def writes(self) -> list[str]:
        return [v for v in self.verbs if v in ("add", "commit", "switch")]


@pytest.fixture
def run_script(tmp_path, repo):
    """Hide the fixture's .git, then run the script with a fake git first on PATH."""
    fake = tmp_path / "fakegit"
    fake.mkdir()
    (fake / "fake_git.py").write_text(FAKE_GIT, encoding="utf-8")
    (fake / "git.cmd").write_text(f'@"{sys.executable}" "{fake / "fake_git.py"}" %*\r\n@exit /b %ERRORLEVEL%\r\n',
                                  encoding="ascii")

    def run(script: Path, *args: str, **sim_over) -> Run:
        if repo.git.exists():
            repo.git.rename(repo.root / ".git-hidden")
        log = tmp_path / "fake-git.log"
        log.unlink(missing_ok=True)
        sim = {"toplevel": repo.root.as_posix(), "branch": "main", "branches": ["main"], "ancestors": [repo.head],
               "staged": [], "dirty": dict(SIM_DIRTY), "commits": [], "log": str(log)}
        sim.update(sim_over)
        state = tmp_path / "fake-git-state.json"
        state.write_text(json.dumps(sim), encoding="utf-8")
        env = {**os.environ, "PATH": str(fake) + os.pathsep + os.environ["PATH"], "FAKE_GIT_STATE": str(state),
               "GIT_CEILING_DIRECTORIES": str(tmp_path)}
        proc = subprocess.run([shutil.which("powershell"), "-NoProfile", "-NonInteractive", "-ExecutionPolicy",
                               "Bypass", "-File", str(script), *args], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", env=env, timeout=300)
        calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
        assert calls and calls[0][len(GLOBALS) + 1:] == ["rev-parse", "--show-toplevel"], proc.stdout + proc.stderr
        for c in calls:
            assert c[:3] == GLOBALS and Path(c[3]) == repo.root, c
        return Run(proc, json.loads(state.read_text(encoding="utf-8")), calls)
    return run


def _two_tasks(tool, repo, wf, **over):
    _append(tool, repo, wf, task_id="T1", files=list(T1_FILES), **over)
    _append(tool, repo, wf, task_id="T2", title="second", files=["services/b.py", "docs/shared.md"], **over)


@needs_windows_powershell
def test_the_script_creates_the_branch_then_commits_each_task_then_the_state(tool, repo, wf, run_script):
    _two_tasks(tool, repo, wf)
    run = run_script(_script(wf))
    assert run.proc.returncode == 0, run.out
    assert run.verbs.index("switch") < run.verbs.index("add")
    assert run.call("switch") == [["-c", "w1-crisis-path-2"]]
    assert run.call("add") == [["--", "services/a.py", "tests/new_test.py", "tests/old.py"],
                               ["--", "docs/shared.md", "services/b.py"],
                               ["--", "docs/mvp/TRACKER.md", "docs/mvp/exec-state/ledger/progress.md",
                                "docs/mvp/exec-state/reports/T1-report.md"]]
    assert [(c["messages"], c["paths"], c["branch"]) for c in run.sim["commits"]] == [
        (["T1: first task", TRAILER], ["services/a.py", "tests/new_test.py", "tests/old.py"], "w1-crisis-path-2"),
        (["T2: second", TRAILER], ["docs/shared.md", "services/b.py"], "w1-crisis-path-2"),
        (["run1: tracker, ledger, reports and reviews", TRAILER],
         ["docs/mvp/TRACKER.md", "docs/mvp/exec-state/ledger/progress.md",
          "docs/mvp/exec-state/reports/T1-report.md"], "w1-crisis-path-2")]
    assert run.sim["staged"] == []
    # the guards ran before the first write: toplevel, branch, ancestor, staged set, stamps
    first_write = run.verbs.index("switch")
    assert {"symbolic-ref", "merge-base", "diff", "hash-object"} <= set(run.verbs[:first_write])


@needs_windows_powershell
def test_an_empty_trailer_drops_the_co_author_line(tool, repo, wf, run_script):
    _append(tool, repo, wf)
    run = run_script(_script(wf), "-Trailer", "")
    assert run.proc.returncode == 0, run.out
    assert run.sim["commits"][0]["messages"] == ["T1: first task"]


@needs_windows_powershell
def test_odd_names_reach_git_exactly(tool, repo, wf, run_script):
    repo.write(WEIRD, b"odd = 1\n")
    _append(tool, repo, wf, files=["services/a.py", WEIRD], title="it's $HOME")
    run = run_script(_script(wf), **{"dirty": {**SIM_DIRTY, WEIRD: "??"}})
    assert run.proc.returncode == 0, run.out
    assert run.call("add")[0] == ["--", WEIRD, "services/a.py"]
    assert run.sim["commits"][0]["messages"][0] == "T1: it's $HOME"


@needs_windows_powershell
def test_a_file_changed_after_the_stamp_stops_the_script_before_any_write(tool, repo, wf, run_script):
    _two_tasks(tool, repo, wf)
    repo.write("docs/shared.md", b"touched by another run\n")
    run = run_script(_script(wf))
    assert run.proc.returncode == 1, run.out
    assert "STOP" in run.out and "docs/shared.md" in run.out and "changed since" in run.out
    assert run.writes() == []
    assert run.sim["commits"] == []


@needs_windows_powershell
def test_a_deleted_file_that_came_back_stops_the_script(tool, repo, wf, run_script):
    _append(tool, repo, wf)
    repo.write("tests/old.py", b"back again\n")
    run = run_script(_script(wf))
    assert run.proc.returncode == 1, run.out
    assert "tests/old.py" in run.out
    assert run.writes() == []


@needs_windows_powershell
def test_a_recorded_head_that_is_not_an_ancestor_stops_the_script(tool, repo, wf, run_script):
    _append(tool, repo, wf)
    run = run_script(_script(wf), ancestors=[])
    assert run.proc.returncode == 1, run.out
    assert "not an ancestor" in run.out
    assert run.writes() == []


@pytest.mark.parametrize("branch, why", [("w1-other", "STOP: HEAD is on w1-other"), (None, "STOP: HEAD is detached"),
                                         ("master", "STOP: HEAD is on master")])
@needs_windows_powershell
def test_another_branch_or_a_detached_head_stops_the_script(tool, repo, wf, run_script, branch, why):
    _append(tool, repo, wf)
    run = run_script(_script(wf), branch=branch, branches=["main", "w1-other", "master"])
    assert run.proc.returncode == 1, run.out
    assert why in run.out
    assert run.writes() == []


@needs_windows_powershell
def test_a_run_recorded_on_a_branch_never_commits_on_main(tool, repo, wf, run_script):
    _append(tool, repo, wf, recorded_branch="w1-crisis-path-2")
    run = run_script(_script(wf), branch="main")
    assert run.proc.returncode == 1, run.out
    assert "STOP: HEAD is on main" in run.out
    assert run.writes() == []


@needs_windows_powershell
def test_an_existing_target_branch_stops_the_branch_block(tool, repo, wf, run_script):
    _append(tool, repo, wf)
    run = run_script(_script(wf), branches=["main", "w1-crisis-path-2"])
    assert run.proc.returncode == 1, run.out
    assert "already exists" in run.out
    assert run.writes() == []


@needs_windows_powershell
def test_on_the_target_branch_already_the_branch_block_is_skipped(tool, repo, wf, run_script):
    _append(tool, repo, wf)
    run = run_script(_script(wf), branch="w1-crisis-path-2", branches=["main", "w1-crisis-path-2"])
    assert run.proc.returncode == 0, run.out
    assert "switch" not in run.verbs
    assert len(run.sim["commits"]) == 2


@needs_windows_powershell
def test_a_blocked_task_is_held_back_unless_commit_blocked(tool, repo, wf, run_script):
    _append(tool, repo, wf, task_id="T1", status="blocked", files=list(T1_FILES))
    _append(tool, repo, wf, task_id="T2", title="second", files=["services/b.py"])
    run = run_script(_script(wf))
    assert run.proc.returncode == 0, run.out
    assert [c["messages"][0] for c in run.sim["commits"]] == ["T2: second",
                                                              "run1: tracker, ledger, reports and reviews"]
    assert "SKIPPED" in run.out and "T1" in run.out
    # A changed stamp of a held-back task does not stop the run either: it is not committed.
    repo.write("services/a.py", b"still moving\n")
    run = run_script(_script(wf))
    assert run.proc.returncode == 0, run.out
    repo.write("services/a.py", EDITS["services/a.py"])
    run = run_script(_script(wf), "-CommitBlocked")
    assert run.proc.returncode == 0, run.out
    assert [c["messages"][0] for c in run.sim["commits"]] == ["T1: first task [blocked]", "T2: second",
                                                              "run1: tracker, ledger, reports and reviews"]


@needs_windows_powershell
def test_a_foreign_staged_path_stops_the_script_before_any_write(tool, repo, wf, run_script):
    _append(tool, repo, wf)
    run = run_script(_script(wf), staged=["services/b.py"])
    assert run.proc.returncode == 1, run.out
    assert "services/b.py" in run.out and "staged" in run.out
    assert run.writes() == []


@needs_windows_powershell
def test_a_file_with_no_diff_left_is_skipped(tool, repo, wf, run_script):
    _append(tool, repo, wf)
    dirty = dict(SIM_DIRTY)
    del dirty["services/a.py"]
    run = run_script(_script(wf), dirty=dirty)
    assert run.proc.returncode == 0, run.out
    assert run.call("add")[0] == ["--", "tests/new_test.py", "tests/old.py"]


@needs_windows_powershell
def test_the_script_refuses_a_secret_shaped_path_put_in_by_hand(tool, repo, wf, run_script):
    _append(tool, repo, wf)
    script = _script(wf)
    text = script.read_text(encoding="utf-8-sig").replace("'services/a.py'", "'deploy/prod.env.key'")
    script.write_text(text, encoding="utf-8-sig")
    run = run_script(script)
    assert run.proc.returncode == 1, run.out
    assert "secret-shaped" in run.out
    assert run.writes() == []


@needs_windows_powershell
def test_the_script_never_commits_on_main_even_with_its_target_edited_to_main(tool, repo, wf, run_script):
    _append(tool, repo, wf, recorded_branch="w1-crisis-path-2")
    script = _script(wf)
    text = script.read_text(encoding="utf-8-sig")
    assert "$TargetBranch = 'w1-crisis-path-2'" in text and "Block 0" not in text
    script.write_text(text.replace("$TargetBranch = 'w1-crisis-path-2'", "$TargetBranch = 'main'"),
                      encoding="utf-8-sig")
    run = run_script(script, branch="main")
    assert run.proc.returncode == 1, run.out
    assert "never commits on main" in run.out
    assert run.writes() == []


@needs_windows_powershell
def test_the_warnings_are_printed_when_the_script_runs(tool, repo, wf, run_script):
    _append(tool, repo, wf, files=["services/a.py", "docs/baseline.md"])
    run = run_script(_script(wf))
    assert run.proc.returncode == 0, run.out
    assert "WARNING 1: T1 edited docs/baseline.md" in run.out


@needs_windows_powershell
def test_git_working_in_another_directory_stops_the_script_before_any_write(tool, repo, wf, run_script, tmp_path):
    _append(tool, repo, wf)
    run = run_script(_script(wf), toplevel=(tmp_path / "elsewhere").as_posix())
    assert run.proc.returncode == 1, run.out
    assert "STOP: git works in" in run.out
    assert run.writes() == []


@needs_windows_powershell
def test_a_staged_file_of_a_later_task_stops_the_earlier_task_after_its_git_add(tool, repo, wf, run_script):
    # T2's file is staged before the run. The header check allows it (T2 commits it), so only the check after
    # T1's git add stops T1's commit from running with another task's path in the index.
    _two_tasks(tool, repo, wf)
    run = run_script(_script(wf), staged=["services/b.py"])
    assert run.proc.returncode == 1, run.out
    assert "after git add for T1" in run.out and "services/b.py" in run.out
    assert run.sim["commits"] == []
    assert "commit" not in run.verbs


@pytest.mark.parametrize("trailer", [None, ""])
@needs_windows_powershell
def test_a_title_ending_in_a_backslash_reaches_git_as_one_message(tool, repo, wf, run_script, trailer):
    _append(tool, repo, wf, title="fix the path C:\\tools\\")
    run = run_script(_script(wf), *(() if trailer is None else ("-Trailer", trailer)))
    assert run.proc.returncode == 0, run.out
    expected = ["-m", "T1: fix the path C:\\tools"] + (["-m", TRAILER] if trailer is None else [])
    assert run.call("commit")[0] == [*expected, "--", *T1_FILES]


@pytest.mark.parametrize("how", ["trailer", "message"])
@needs_windows_powershell
def test_a_commit_message_ending_in_a_backslash_stops_the_script_before_any_write(tool, repo, wf, run_script, how):
    _append(tool, repo, wf)
    script, args = _script(wf), ()
    if how == "trailer":
        args = ("-Trailer", "Reviewed-by: someone\\")
    else:  # a hand edit of the script
        text = script.read_text(encoding="utf-8-sig")
        assert "Message = 'T1: first task';" in text
        script.write_text(text.replace("Message = 'T1: first task';", "Message = 'T1: first task\\';"),
                          encoding="utf-8-sig")
    run = run_script(script, *args)
    assert run.proc.returncode == 1, run.out
    assert "ends in a backslash" in run.out
    assert run.writes() == []


LONG_STATE = [f"docs/mvp/exec-state/reports/long-{i}-" + "x" * 3500 + ".md" for i in range(10)]


@needs_windows_powershell
def test_a_git_that_cannot_start_stops_the_script(tool, repo, wf, run_script, monkeypatch):
    # The state block's git add line is over the Windows command-line limit (32767 characters), so git cannot start.
    # A stale exit code 0 from the call before it must not pass for success.
    real = tool.dirty_paths
    monkeypatch.setattr(tool, "dirty_paths", lambda root: {**real(root), **{p: "new" for p in LONG_STATE}})
    _append(tool, repo, wf)
    assert set(LONG_STATE) <= set(_state_files(_text(wf)))
    run = run_script(_script(wf), dirty={**SIM_DIRTY, **{p: "??" for p in LONG_STATE}})
    assert run.proc.returncode == 1, run.out
    assert "STOP: git could not start" in run.out
    assert [c["messages"][0] for c in run.sim["commits"]] == ["T1: first task"]  # the commit before it stays
    assert not any(p in LONG_STATE for c in run.call("add") + run.call("commit") for p in c)  # neither started
    assert "committed state block" not in run.out and "Done on" not in run.out
