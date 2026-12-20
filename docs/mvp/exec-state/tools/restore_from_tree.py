"""Restore files from a checkpoint tree without a git write (controller only; plan W1-next-steps 2.1, decision D3).

    python docs/mvp/exec-state/tools/restore_from_tree.py [--remove-absent] <tree> <path> [path ...]

Writes the bytes of `git show <tree>:<path>` over each path in the working tree. It replaces
D:/tmp/mvp-exec/tools/rollback.ps1, which ran `git restore`. Git is asked only to read (rev-parse, ls-tree,
cat-file), so the index, HEAD, refs and branches are never touched. The repository is the one this file sits in.

- <tree> is a hex object id, as printed by `mvp_exec.py checkpoint`. Ref names and `rev:path` forms are refused.
- Every path is checked, and every blob read, before anything is written: one refused path writes nothing.
- Refused paths: absolute or drive paths, `..`, `:`, names ending in a dot or a space, anything inside .git,
  anything that goes through a symlink or junction or resolves outside the repo, and secret-shaped names
  (.env*, *.pem, *.key, *secret*; any path component, any case). A secret-shaped file is never read.
- Refused spellings: a name the disk holds in another case or under another name (an 8.3 short name), and two
  paths in one call that differ only in case. Git's tree matches names exactly; NTFS and APFS do not.
- Refused tree entries: symlinks, submodules and directories. Only regular and executable files are restored.
- A path absent from the tree is refused, unless --remove-absent is given: the file is then deleted (what
  rollback.ps1 did for a file the task created). Removals run before writes, so they act on the disk the checks saw.
- The bytes are written exactly as stored, with no end-of-line or smudge filter, through a temporary sibling
  file and os.replace.

Exit codes: 0 done, 1 a write failed part-way (the error names the paths already restored), 2 usage or refused.
"""
from __future__ import annotations

import fnmatch
import os
import re
import stat
import subprocess
import sys
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]

READ_ONLY_VERBS = frozenset({"rev-parse", "ls-tree", "cat-file"})
SECRET_GLOBS = (".env*", "*.pem", "*.key", "*secret*")
FILE_MODES = {"100644", "100755"}
_HEX_ID = re.compile(r"[0-9a-fA-F]{7,64}")
_SHORT_DOTGIT = re.compile(r"git~\d+")


class RestoreRefused(Exception):
    """The call was refused before anything was written."""


class RestoreFailed(Exception):
    """A write failed after the checks passed."""


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    """Run a read-only git verb in `repo` (raw bytes out). Any other verb is refused before git starts."""
    if not args or args[0] not in READ_ONLY_VERBS:
        raise RestoreRefused(f"git verb not allowed: {args[0] if args else '(none)'}")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args], capture_output=True, env=env)


def check_path(raw: str) -> str:
    """The repo-relative POSIX form of `raw`, or RestoreRefused. Name rules only; no file system or git access."""
    if not raw or "\0" in raw:
        raise RestoreRefused(f"{raw!r}: empty or contains NUL")
    text = raw.replace("\\", "/")
    if ":" in text:
        raise RestoreRefused(f"{raw}: a drive, stream or rev:path form")
    if text.startswith("/"):
        raise RestoreRefused(f"{raw}: absolute path")
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if not parts:
        raise RestoreRefused(f"{raw}: names no file")
    for part in parts:
        low = part.lower()
        if part == "..":
            raise RestoreRefused(f"{raw}: '..' is not allowed")
        if part[-1] in ". ":
            raise RestoreRefused(f"{raw}: a name ends in a dot or a space")
        if low == ".git" or _SHORT_DOTGIT.fullmatch(low):
            raise RestoreRefused(f"{raw}: inside .git")
        if any(fnmatch.fnmatchcase(low, glob) for glob in SECRET_GLOBS):
            raise RestoreRefused(f"{raw}: secret-shaped name ({', '.join(SECRET_GLOBS)})")
    return "/".join(parts)


def _is_link(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    junction = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", None)
    return stat.S_ISLNK(st.st_mode) or (junction is not None and getattr(st, "st_reparse_tag", 0) == junction)


def _check_spelling(parent: Path, part: str, rel: str) -> None:
    """Refuse `part` when the disk holds it under another spelling: another case, or another name such as an 8.3
    short name. NTFS and APFS would open that entry, while git's tree matches names exactly."""
    if not parent.is_dir():
        return
    try:
        names = os.listdir(parent)
    except OSError as exc:
        raise RestoreRefused(f"{rel}: cannot list {parent}: {exc}") from exc
    if part in names:
        return
    twin = next((name for name in names if name.casefold() == part.casefold()), None)
    if twin is not None:
        raise RestoreRefused(f"{rel}: {part!r} is spelled {twin!r} on disk; names that differ only in case are refused")
    if os.path.lexists(parent / part):
        raise RestoreRefused(f"{rel}: {part!r} is another name (such as an 8.3 short name) for an entry on disk; "
                             "pass its full name")


def _check_location(root: Path, rel: str) -> Path:
    """The target file under `root` (already resolved), or RestoreRefused."""
    target = root
    parts = rel.split("/")
    for i, part in enumerate(parts):
        _check_spelling(target, part, rel)
        target = target / part
        if _is_link(target):
            raise RestoreRefused(f"{rel}: goes through a symlink or junction")
        if i < len(parts) - 1 and target.exists() and not target.is_dir():
            raise RestoreRefused(f"{rel}: a parent is a file")
    if target.is_dir():
        raise RestoreRefused(f"{rel}: a directory is in the way")
    resolved = target.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise RestoreRefused(f"{rel}: resolves outside the repo")
    if resolved.relative_to(root).parts[0].lower() == ".git":
        raise RestoreRefused(f"{rel}: inside .git")
    return target


def _resolve_tree(repo: Path, tree: str) -> str:
    if not _HEX_ID.fullmatch(tree or ""):
        raise RestoreRefused(f"{tree!r}: not a hex object id (pass the tree id from mvp_exec.py checkpoint)")
    out = _git(repo, "rev-parse", "--verify", "--quiet", f"{tree}^{{tree}}")
    if out.returncode != 0:
        raise RestoreRefused(f"{tree}: no such tree in {repo}")
    return out.stdout.decode("ascii").strip()


def _tree_entry(repo: Path, tree: str, rel: str) -> tuple[str, str, str] | None:
    """(mode, type, oid) of `rel` in `tree`, or None when the tree has no such path."""
    out = _git(repo, "ls-tree", "-z", "--full-tree", tree, "--", rel)
    if out.returncode != 0:
        raise RestoreRefused(f"{rel}: git ls-tree failed: {out.stderr.decode('utf-8', 'replace').strip()[:300]}")
    for record in out.stdout.split(b"\0"):
        if not record:
            continue
        meta, _, name = record.partition(b"\t")
        if name.decode("utf-8", "surrogateescape") == rel:
            mode, kind, oid = meta.decode("ascii").split(" ")
            return mode, kind, oid
    return None


def _write(target: Path, data: bytes, mode: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.restore-{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if os.name != "nt":
            os.chmod(tmp, 0o755 if mode == "100755" else 0o644)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def restore(tree: str, paths: list[str], *, repo: Path = REPO, remove_absent: bool = False) -> list[str]:
    """Restore `paths` from `tree`; returns one line per path. Refuses the whole call before any write."""
    if not paths:
        raise RestoreRefused("no paths given")
    root = Path(repo).resolve()
    rels = list(dict.fromkeys(check_path(p) for p in paths))  # name rules first: no git runs for a refused name
    folded: dict[str, str] = {}
    for rel in rels:
        first = folded.setdefault(rel.casefold(), rel)
        if first != rel:
            raise RestoreRefused(f"{rel}: differs from {first} only in case; both may name one file")
    targets = {rel: _check_location(root, rel) for rel in rels}
    tree_id = _resolve_tree(root, tree)
    plan: list[tuple[str, bytes | None, str]] = []
    for rel in rels:
        entry = _tree_entry(root, tree_id, rel)
        if entry is None:
            if not remove_absent:
                raise RestoreRefused(f"{rel}: not in tree {tree} (pass --remove-absent to delete it)")
            plan.append((rel, None, ""))
            continue
        mode, kind, oid = entry
        if mode not in FILE_MODES or kind != "blob":
            raise RestoreRefused(f"{rel}: tree entry is mode {mode} ({kind}); only regular files are restored")
        out = _git(root, "cat-file", "blob", oid)
        if out.returncode != 0:
            raise RestoreRefused(f"{rel}: git cat-file failed: {out.stderr.decode('utf-8', 'replace').strip()[:300]}")
        plan.append((rel, out.stdout, mode))

    done: list[str] = []
    # Removals run first, on the disk the checks saw: a file this call writes can answer to a second name (its 8.3
    # short name) that no check could see, and a later removal of that name would delete it.
    for rel, data, mode in sorted(plan, key=lambda step: step[1] is not None):
        target = targets[rel]
        try:
            if data is None:
                if target.exists():
                    target.unlink()
                    done.append(f"removed {rel} (not in tree)")
                else:
                    done.append(f"absent {rel} (not in tree, not on disk)")
            else:
                _write(target, data, mode)
                done.append(f"restored {rel} ({len(data)} bytes)")
        except OSError as exc:
            raise RestoreFailed(f"{rel}: {exc}; done before it: {done or 'nothing'}") from exc
    return done


def main(argv: list[str], repo: Path = REPO) -> int:
    remove_absent = argv[:1] == ["--remove-absent"]
    if remove_absent:
        argv = argv[1:]
    if len(argv) < 2:
        print(__doc__)
        return 2
    try:
        for line in restore(argv[0], argv[1:], repo=repo, remove_absent=remove_absent):
            print(line)
    except RestoreRefused as exc:
        print(f"refused, nothing written: {exc}", file=sys.stderr)
        return 2
    except RestoreFailed as exc:
        print(f"failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
