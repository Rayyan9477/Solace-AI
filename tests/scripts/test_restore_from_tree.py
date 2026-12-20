"""restore_from_tree.py: the controller-only restore helper of W1 Step 0 (plan W1-next-steps 2.1, decision D3).

It writes the bytes of `git show <tree>:<path>` over each file and replaces rollback.ps1, which ran `git restore`.
The fixture repositories are built by hand (loose objects written with zlib), so this test never runs a git write
verb either. Git itself is only asked to read them.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "docs" / "mvp" / "exec-state" / "tools" / "restore_from_tree.py"

BINARY = bytes(range(256)) + b"\r\n\n\r\x00\xff\xfe"
LF_TEXT = b"line one\nline two\n"
CRLF_TEXT = b"line one\r\nline two\r\n"
EXEC_TEXT = b"#!/bin/sh\necho restored\n"
ENV_TEXT = b"DUMMY_NAME=placeholder\n"


@pytest.fixture
def tool():
    spec = importlib.util.spec_from_file_location("restore_from_tree", TOOL)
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


def _tree(git_dir: Path, entries: dict[str, tuple[str, str]]) -> str:
    """entries: name -> (mode, oid). Git orders a directory entry as if its name ended in '/'."""
    def order(item):
        name, (mode, _) = item
        return name.encode() + (b"/" if mode == "40000" else b"")
    body = b"".join(f"{mode} {name}".encode() + b"\0" + bytes.fromhex(oid)
                    for name, (mode, oid) in sorted(entries.items(), key=order))
    return _object(git_dir, "tree", body)


class Repo:
    def __init__(self, root: Path):
        self.root = root
        self.git = root / ".git"
        for sub in ("objects", "refs/heads", "refs/tags"):
            (self.git / sub).mkdir(parents=True, exist_ok=True)
        (self.git / "HEAD").write_text("ref: refs/heads/main\n", encoding="ascii")
        (self.git / "config").write_text("[core]\n\trepositoryformatversion = 0\n\tbare = false\n", encoding="ascii")

    def blob(self, data: bytes) -> str:
        return _object(self.git, "blob", data)

    def tree(self, entries: dict[str, tuple[str, str]]) -> str:
        return _tree(self.git, entries)

    def git_state(self) -> dict[str, str]:
        return {p.relative_to(self.git).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(self.git.rglob("*")) if p.is_file()}

    def show(self, tree: str, path: str) -> bytes:
        out = subprocess.run(["git", "-C", str(self.root), "show", f"{tree}:{path}"], capture_output=True)
        assert out.returncode == 0, out.stderr
        return out.stdout


@pytest.fixture
def repo(tmp_path: Path):
    """A repo whose checkpoint tree holds binary, LF, CRLF, executable, secret-named and odd entries."""
    r = Repo(tmp_path / "repo")
    b_bin, b_lf, b_crlf, b_exec, b_env = (r.blob(x) for x in (BINARY, LF_TEXT, CRLF_TEXT, EXEC_TEXT, ENV_TEXT))
    b_link = r.blob(b"docs/lf.md")
    sub_commit = "1" * 40  # a gitlink only records the id; the object need not exist
    docs = r.tree({"lf.md": ("100644", b_lf), "crlf.txt": ("100644", b_crlf)})
    deep = r.tree({"c": ("40000", r.tree({"deep.md": ("100644", b_lf)}))})
    tree = r.tree({
        "bin": ("40000", r.tree({"blob.bin": ("100644", b_bin)})),
        "docs": ("40000", docs),
        "a": ("40000", r.tree({"b": ("40000", deep)})),
        "run.sh": ("100755", b_exec),
        ".env": ("100644", b_env),
        "link.md": ("120000", b_link),
        "vendored": ("160000", sub_commit),
    })
    r.checkpoint = tree
    # The working tree has drifted from the checkpoint: edits, a deletion and a new file.
    for rel, data in {"bin/blob.bin": b"half-written", "docs/lf.md": b"edited\r\n", "docs/crlf.txt": b"edited\n",
                      "run.sh": b"echo edited\n", ".env": b"DUMMY_NAME=local-only\n",
                      "docs/new.yaml": b"half: written\n"}.items():
        p = r.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return r


def _snapshot(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file() and ".git" not in p.relative_to(root).parts}


# --- restoring --------------------------------------------------------------------------------------------------------

def test_writes_the_exact_bytes_of_git_show(tool, repo):
    paths = ["bin/blob.bin", "docs/lf.md", "docs/crlf.txt", "run.sh"]
    tool.restore(repo.checkpoint, paths, repo=repo.root)
    for rel in paths:
        assert (repo.root / rel).read_bytes() == repo.show(repo.checkpoint, rel), rel
    assert (repo.root / "bin/blob.bin").read_bytes() == BINARY
    assert (repo.root / "docs/lf.md").read_bytes() == LF_TEXT  # no LF -> CRLF translation
    assert (repo.root / "docs/crlf.txt").read_bytes() == CRLF_TEXT  # no CRLF -> LF translation
    if os.name != "nt":
        assert os.stat(repo.root / "run.sh").st_mode & 0o111


def test_recreates_a_deleted_file_and_its_directories(tool, repo):
    assert not (repo.root / "a").exists()
    tool.restore(repo.checkpoint, ["a/b/c/deep.md"], repo=repo.root)
    assert (repo.root / "a/b/c/deep.md").read_bytes() == LF_TEXT


def test_touches_only_the_named_paths_and_leaves_no_temp_files(tool, repo):
    before = _snapshot(repo.root)
    tool.restore(repo.checkpoint, ["docs/lf.md"], repo=repo.root)
    after = _snapshot(repo.root)
    assert after.pop("docs/lf.md") == LF_TEXT
    before.pop("docs/lf.md")
    assert after == before


def test_accepts_backslash_and_dot_segments(tool, repo):
    tool.restore(repo.checkpoint, ["docs\\lf.md", "./docs/./crlf.txt"], repo=repo.root)
    assert (repo.root / "docs/lf.md").read_bytes() == LF_TEXT
    assert (repo.root / "docs/crlf.txt").read_bytes() == CRLF_TEXT


def test_accepts_an_abbreviated_tree_id(tool, repo):
    tool.restore(repo.checkpoint[:12], ["docs/lf.md"], repo=repo.root)
    assert (repo.root / "docs/lf.md").read_bytes() == LF_TEXT


# --- refusals: nothing is written when any path is refused -----------------------------------------------------------

OUTSIDE = ["../outside.txt", "docs/../../outside.txt", "docs/../lf.md", "/etc/passwd", "\\\\server\\share\\x.txt",
           "//server/share/x.txt", "C:/Windows/win.ini", "C:x.txt", "D:\\x.txt", "docs/lf.md:stream", "", ".",
           "./", "docs/name.", "docs/name ", "docs/\0x"]
GIT_DIR = [".git/config", ".GIT/HEAD", ".git", "sub/.git/config", ".git./config", ".git /config", "git~1/config"]
SECRETS = [".env", ".env.local", "config/.ENV.production", "certs/server.pem", "certs/Server.PEM", "keys/id.key",
           "x/my_secret.txt", "SECRETS/a.yaml", "config/Client-Secret.json"]


@pytest.mark.parametrize("bad", OUTSIDE + GIT_DIR + SECRETS)
def test_refuses_the_whole_call_on_one_bad_path(tool, repo, bad):
    before = _snapshot(repo.root)
    with pytest.raises(tool.RestoreRefused):
        tool.restore(repo.checkpoint, ["docs/lf.md", bad], repo=repo.root)
    assert _snapshot(repo.root) == before


@pytest.mark.parametrize("bad", GIT_DIR + SECRETS)
def test_refuses_dot_git_and_secret_names_before_running_git(tool, repo, bad, monkeypatch):
    calls = []
    monkeypatch.setattr(tool.subprocess, "run", lambda *a, **k: calls.append(a) or pytest.fail("git ran"))
    with pytest.raises(tool.RestoreRefused):
        tool.restore(repo.checkpoint, [bad], repo=repo.root)
    assert calls == []


def test_never_reads_or_writes_the_secret_named_file(tool, repo):
    with pytest.raises(tool.RestoreRefused):
        tool.restore(repo.checkpoint, [".env"], repo=repo.root)
    assert (repo.root / ".env").read_bytes() == b"DUMMY_NAME=local-only\n"


@pytest.mark.parametrize("bad", ["link.md", "vendored", "docs", "bin", "a", "a/b"])  # a and a/b: trees, not on disk
def test_refuses_symlink_submodule_and_directory_entries(tool, repo, bad):
    before = _snapshot(repo.root)
    with pytest.raises(tool.RestoreRefused):
        tool.restore(repo.checkpoint, [bad], repo=repo.root)
    assert _snapshot(repo.root) == before


def test_refuses_a_path_through_a_link_that_leaves_the_repo(tool, repo, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "lf.md").write_bytes(b"outside the repo\n")
    shutil.rmtree(repo.root / "docs")
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(outside), str(repo.root / "docs"))  # no admin right needed, unlike a symlink
    else:
        os.symlink(outside, repo.root / "docs", target_is_directory=True)
    with pytest.raises(tool.RestoreRefused):
        tool.restore(repo.checkpoint, ["docs/lf.md"], repo=repo.root)
    assert (outside / "lf.md").read_bytes() == b"outside the repo\n"


def test_refuses_a_directory_in_the_way_and_a_file_as_a_parent(tool, repo):
    (repo.root / "docs/lf.md").unlink()
    (repo.root / "docs/lf.md").mkdir()
    with pytest.raises(tool.RestoreRefused):
        tool.restore(repo.checkpoint, ["docs/lf.md"], repo=repo.root)
    (repo.root / "a").write_bytes(b"a file where a directory was\n")
    with pytest.raises(tool.RestoreRefused):
        tool.restore(repo.checkpoint, ["a/b/c/deep.md"], repo=repo.root)


@pytest.mark.parametrize("bad_tree", ["", "HEAD", "main", "--output=x", "-p", "abc", "f" * 40,
                                      "deadbeef:docs", "HEAD:docs", "abc def0"])
def test_refuses_a_tree_that_is_not_a_hex_object_id_in_the_repo(tool, repo, bad_tree):
    before = _snapshot(repo.root)
    with pytest.raises(tool.RestoreRefused):
        tool.restore(bad_tree, ["docs/lf.md"], repo=repo.root)
    assert _snapshot(repo.root) == before


def test_refuses_a_blob_id_as_the_tree(tool, repo):
    with pytest.raises(tool.RestoreRefused):
        tool.restore(repo.blob(LF_TEXT), ["docs/lf.md"], repo=repo.root)


# --- paths the tree does not have -------------------------------------------------------------------------------------

def test_a_path_absent_from_the_tree_is_refused_by_default(tool, repo):
    with pytest.raises(tool.RestoreRefused):
        tool.restore(repo.checkpoint, ["docs/lf.md", "docs/new.yaml"], repo=repo.root)
    assert (repo.root / "docs/new.yaml").read_bytes() == b"half: written\n"
    assert (repo.root / "docs/lf.md").read_bytes() == b"edited\r\n"


def test_remove_absent_deletes_a_file_the_tree_does_not_have(tool, repo):
    lines = tool.restore(repo.checkpoint, ["docs/lf.md", "docs/new.yaml", "docs/never.md"], repo=repo.root,
                         remove_absent=True)
    assert not (repo.root / "docs/new.yaml").exists()
    assert (repo.root / "docs/lf.md").read_bytes() == LF_TEXT
    assert any("docs/never.md" in line for line in lines)


# --- names that reach a file under another spelling -------------------------------------------------------------------
# NTFS (core.ignorecase=true here) and APFS match names without regard to case, and Windows also answers to 8.3 short
# names. A git tree matches exactly. A name the disk spells differently must not let --remove-absent delete a file.

def _short_name(path: Path) -> str | None:
    """The 8.3 short name Windows gave `path`, or None (another OS, or 8.3 names are off on this volume)."""
    if os.name != "nt":
        return None
    import ctypes
    buf = ctypes.create_unicode_buffer(1024)
    if not ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, len(buf)):
        return None
    name = Path(buf.value).name
    return None if name == path.name else name


@pytest.mark.parametrize("variant", ["Docs/lf.md", "docs/LF.md", "DOCS/LF.MD", "Docs/never.md", "DOCS/new.yaml"])
def test_remove_absent_refuses_a_name_the_disk_spells_in_another_case(tool, repo, variant):
    before = _snapshot(repo.root)
    with pytest.raises(tool.RestoreRefused, match="spelled"):
        tool.restore(repo.checkpoint, [variant], repo=repo.root, remove_absent=True)
    assert _snapshot(repo.root) == before
    assert (repo.root / "docs/lf.md").read_bytes() == b"edited\r\n"


@pytest.mark.parametrize("pair", [["docs/lf.md", "DOCS/LF.MD"], ["DOCS/LF.MD", "docs/lf.md"],
                                  ["a/b/c/deep.md", "A/B/C/DEEP.MD"]])  # a/ is not on disk yet
def test_refuses_two_spellings_of_one_name_in_one_call(tool, repo, pair):
    before = _snapshot(repo.root)
    with pytest.raises(tool.RestoreRefused):
        tool.restore(repo.checkpoint, pair, repo=repo.root, remove_absent=True)
    assert _snapshot(repo.root) == before
    assert not (repo.root / "a").exists()


def test_refuses_to_restore_over_a_file_the_disk_spells_in_another_case(tool, repo):
    (repo.root / "docs/lf.md").rename(repo.root / "docs/LF.md")
    before = _snapshot(repo.root)
    with pytest.raises(tool.RestoreRefused, match="spelled"):
        tool.restore(repo.checkpoint, ["docs/lf.md"], repo=repo.root)
    assert _snapshot(repo.root) == before


def test_remove_absent_refuses_a_short_name_of_a_file_on_disk(tool, repo):
    long_file = repo.root / "docs" / "plan-document.yaml"
    long_file.write_bytes(b"untracked: kept\n")
    alias = _short_name(long_file)
    before = _snapshot(repo.root)
    if alias is None:  # no 8.3 name exists here, so the short form names nothing on disk
        lines = tool.restore(repo.checkpoint, ["docs/PLAN-D~1.YAM"], repo=repo.root, remove_absent=True)
        assert lines == ["absent docs/PLAN-D~1.YAM (not in tree, not on disk)"]
    else:
        with pytest.raises(tool.RestoreRefused, match="another name"):
            tool.restore(repo.checkpoint, [f"docs/{alias}"], repo=repo.root, remove_absent=True)
    assert _snapshot(repo.root) == before


def test_a_removal_never_hits_a_file_the_same_call_wrote(tool, repo):
    """A file the call creates can answer to a second name (its 8.3 short name) that no check could see beforehand."""
    content = b"restored: true\n"
    tree = repo.tree({"n": ("40000", repo.tree({"plan-document.yaml": ("100644", repo.blob(content))}))})
    lines = tool.restore(tree, ["n/plan-document.yaml", "n/PLAN-D~1.YAM"], repo=repo.root, remove_absent=True)
    assert (repo.root / "n/plan-document.yaml").read_bytes() == content
    assert "absent n/PLAN-D~1.YAM (not in tree, not on disk)" in lines


# --- git safety -------------------------------------------------------------------------------------------------------

def test_runs_only_read_only_git_verbs_and_leaves_dot_git_untouched(tool, repo, monkeypatch):
    real_run = subprocess.run
    argvs = []

    def spy(argv, *args, **kwargs):
        argvs.append(list(argv))
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr(tool.subprocess, "run", spy)
    git_before = repo.git_state()
    tool.restore(repo.checkpoint, ["bin/blob.bin", "docs/lf.md", "a/b/c/deep.md", "docs/new.yaml"],
                 repo=repo.root, remove_absent=True)
    assert repo.git_state() == git_before
    assert argvs, "expected git to be asked for the tree"
    verbs = set()
    for argv in argvs:
        assert Path(argv[0]).stem.lower() == "git"
        rest = iter(argv[1:])
        for arg in rest:
            if arg in ("-C", "-c"):
                next(rest)  # the option's value
            elif not arg.startswith("-"):
                verbs.add(arg)
                break
    assert verbs <= {"rev-parse", "ls-tree", "cat-file"}, verbs


@pytest.mark.parametrize("verb", ["add", "commit", "restore", "checkout", "reset", "stash", "update-index",
                                  "read-tree", "write-tree", "hash-object", "update-ref", "show"])
def test_the_git_wrapper_refuses_any_other_verb(tool, repo, verb, monkeypatch):
    monkeypatch.setattr(tool.subprocess, "run", lambda *a, **k: pytest.fail("git ran"))
    with pytest.raises(tool.RestoreRefused):
        tool._git(repo.root, verb, "--", "docs/lf.md")


# --- command line -----------------------------------------------------------------------------------------------------

def _install_cli(repo: Repo) -> Path:
    """Copy the tool to its repo-relative place: it resolves the repo from its own location."""
    target = repo.root / "docs" / "mvp" / "exec-state" / "tools" / "restore_from_tree.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TOOL, target)
    return target


def test_cli_restores_and_reports_each_path(repo):
    cli = _install_cli(repo)
    out = subprocess.run([sys.executable, str(cli), repo.checkpoint, "docs/lf.md", "bin/blob.bin"],
                         capture_output=True, text=True, cwd=repo.root.parent)
    assert out.returncode == 0, out.stderr
    assert "docs/lf.md" in out.stdout and "bin/blob.bin" in out.stdout
    assert (repo.root / "docs/lf.md").read_bytes() == LF_TEXT
    assert (repo.root / "bin/blob.bin").read_bytes() == BINARY


def test_cli_remove_absent_flag(repo):
    cli = _install_cli(repo)
    out = subprocess.run([sys.executable, str(cli), "--remove-absent", repo.checkpoint, "docs/new.yaml"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert not (repo.root / "docs/new.yaml").exists()


def test_cli_refusal_exits_2_and_writes_nothing(repo):
    cli = _install_cli(repo)
    before = _snapshot(repo.root)
    out = subprocess.run([sys.executable, str(cli), repo.checkpoint, "docs/lf.md", ".env"],
                         capture_output=True, text=True)
    assert out.returncode == 2
    assert ".env" in out.stderr and "DUMMY_NAME" not in out.stderr + out.stdout
    assert _snapshot(repo.root) == before


def test_cli_usage_exits_2(repo):
    cli = _install_cli(repo)
    assert subprocess.run([sys.executable, str(cli)], capture_output=True).returncode == 2
    assert subprocess.run([sys.executable, str(cli), repo.checkpoint], capture_output=True).returncode == 2
